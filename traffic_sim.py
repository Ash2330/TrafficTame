"""Generate repeatable traffic and run one intersection in SUMO."""

from collections import Counter, deque
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import sumo
import traci
from sumolib.miscutils import getFreeSocketPort
from traci import constants as tc

ROOT = Path(__file__).resolve().parent
APPROACHES = ("north", "south", "east", "west")
OPPOSITE = dict(zip(APPROACHES, ("south", "north", "west", "east")))
SCENARIOS = {
    "light": (280, 240, 260, 230),
    "balanced_rush": (610, 630, 620, 600),
    "directional_rush": (920, 680, 450, 380),
}
POLICIES = ("fixed", "current_queue", "forecast")
MINUTES = 45
HISTORY = 5
HORIZON = 5
CYCLE = 60
BASE_GREEN = 26
MAX_SHIFT = 5
YELLOW = 3
ALL_RED = 1


def sumo_binary(name):
    suffix = ".exe" if sys.platform == "win32" else ""
    packaged = Path(sumo.SUMO_HOME) / "bin" / f"{name}{suffix}"
    if packaged.is_file():
        return str(packaged)
    binary = shutil.which(name)
    if binary:
        return binary
    raise RuntimeError(f"Could not find the SUMO executable {name}.")


def build_network(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = ROOT / "network"
    subprocess.run(
        [
            sumo_binary("netconvert"),
            "--node-files", str(source / "junction.nod.xml"),
            "--edge-files", str(source / "junction.edg.xml"),
            "--connection-files", str(source / "junction.con.xml"),
            "--output-file", str(destination),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def write_schedule(destination, scenario, seed):
    """Generate a vehicle route file once so every policy sees the same demand."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    root = ET.Element("routes")
    ET.SubElement(root, "vType", id="car", sigma="0.25")
    for approach in APPROACHES:
        ET.SubElement(
            root, "route", id=approach,
            edges=f"{approach}_in {OPPOSITE[approach]}_out",
        )
    demand_factors = [rng.uniform(0.92, 1.08) for _ in APPROACHES]
    peak_start = rng.randint(8, 14)
    peak_end = rng.randint(27, 33)
    for second in range(MINUTES * 60):
        minute = second // 60
        demand = 1.0 if peak_start <= minute < peak_end else 0.65
        for approach, rate, factor in zip(APPROACHES, SCENARIOS[scenario], demand_factors):
            if rng.random() < rate * factor * demand / 3600:
                ET.SubElement(
                    root, "vehicle", id=f"{approach}.{second}", type="car",
                    route=approach, depart=str(second), departSpeed="max",
                )
    ET.indent(root)
    ET.ElementTree(root).write(destination, encoding="utf-8", xml_declaration=True)


def green_split(scores):
    """Transfer green time toward the axis with the larger queue."""
    north_south = scores["north"] + scores["south"]
    east_west = scores["east"] + scores["west"]
    shift = round((north_south - east_west) / 2)
    shift = max(-MAX_SHIFT, min(MAX_SHIFT, shift))
    return BASE_GREEN + shift, BASE_GREEN - shift


def signal_states(network):
    links = ET.parse(network).getroot().findall("connection[@tl='junction']")
    links.sort(key=lambda link: int(link.attrib["linkIndex"]))
    order = [link.attrib["from"].removesuffix("_in") for link in links]
    if len(order) != len(APPROACHES) or set(order) != set(APPROACHES):
        raise RuntimeError(f"Unexpected traffic signal connections: {order}")
    return {
        (axis, color): "".join(color if direction in axis else "r" for direction in order)
        for axis in (("north", "south"), ("east", "west"))
        for color in ("G", "y")
    }


def cycle_phases(states, north_green, east_green):
    ns, ew = ("north", "south"), ("east", "west")
    red = "r" * len(APPROACHES)
    return (
        (north_green, states[ns, "G"]), (YELLOW, states[ns, "y"]), (ALL_RED, red),
        (east_green, states[ew, "G"]), (YELLOW, states[ew, "y"]), (ALL_RED, red),
    )


def write_replay(network, schedule, seed, observations, config):
    """Save the recorded phases as a standalone SUMO GUI configuration."""
    config.parent.mkdir(parents=True, exist_ok=True)
    signals = config.with_suffix(".add.xml")
    states = signal_states(network)
    additional = ET.Element("additional")
    logic = ET.SubElement(additional, "tlLogic", {
        "id": "junction", "type": "static", "programID": "replay", "offset": "0",
    })
    splits = [(row["green_north_south"], row["green_east_west"]) for row in observations]
    splits.extend([(BASE_GREEN, BASE_GREEN)] * 30)
    for north_green, east_green in splits:
        for duration, state in cycle_phases(states, north_green, east_green):
            ET.SubElement(logic, "phase", duration=str(duration), state=state)
    ET.indent(additional)
    ET.ElementTree(additional).write(signals, encoding="utf-8", xml_declaration=True)

    root = ET.Element("configuration")
    inputs = ET.SubElement(root, "input")
    for option, path in (("net-file", network), ("route-files", schedule), ("additional-files", signals)):
        value = Path(os.path.relpath(path.resolve(), config.parent.resolve())).as_posix()
        ET.SubElement(inputs, option, value=value)
    ET.SubElement(ET.SubElement(root, "random_number"), "seed", value=str(seed))
    ET.SubElement(ET.SubElement(root, "processing"), "time-to-teleport", value="-1")
    ET.indent(root)
    ET.ElementTree(root).write(config, encoding="utf-8", xml_declaration=True)


def open_replay(config):
    subprocess.Popen([sumo_binary("sumo-gui"), "-c", str(config), "--start", "--delay", "35"])


def run_simulation(network, schedule, seed, policy="fixed", predict=None):
    """Return minute-by-minute measurements and per-approach policy metrics."""
    if policy not in POLICIES or (policy == "forecast" and predict is None):
        raise ValueError("The forecast policy requires a predictor.")
    expected = len(ET.parse(schedule).getroot().findall("vehicle"))
    states = signal_states(network)
    with TemporaryDirectory(prefix="traffic-sumo-") as work:
        trip_file = Path(work) / "trips.xml"
        port = getFreeSocketPort()
        command = [
            sumo_binary("sumo"), "--remote-port", str(port),
            "--net-file", str(network.resolve()),
            "--route-files", str(schedule.resolve()),
            "--tripinfo-output", str(trip_file),
            "--seed", str(seed), "--no-step-log", "true",
            "--duration-log.disable", "true", "--time-to-teleport", "-1",
        ]
        process = subprocess.Popen(command)
        try:
            connection = traci.connect(port, numRetries=5, host="127.0.0.1", proc=process)
            rows, peaks = collect_observations(connection, states, policy, predict)
            connection.close()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        trips = list(ET.parse(trip_file).getroot().iter("tripinfo"))
    if len(trips) != expected:
        raise RuntimeError(f"Only {len(trips)} of {expected} scheduled vehicles finished.")
    return rows, summarize_trips(trips, peaks)


def collect_observations(connection, states, policy, predict):
    edges = {direction: f"{direction}_in" for direction in APPROACHES}
    for edge in edges.values():
        connection.edge.subscribe(edge, [tc.LAST_STEP_VEHICLE_HALTING_NUMBER])
    connection.simulation.subscribe([tc.VAR_DEPARTED_VEHICLES_IDS])
    peaks = dict.fromkeys(APPROACHES, 0)
    history = deque(maxlen=HISTORY)
    rows = []
    for minute in range(MINUTES + 30):
        measuring = minute < MINUTES
        north_green = east_green = BASE_GREEN
        if policy == "current_queue" and measuring and history:
            north_green, east_green = green_split(history[-1]["queue"])
        if policy == "forecast" and measuring and len(history) == HISTORY:
            north_green, east_green = green_split(predict(history))
        arrivals, queue_sum = Counter(), Counter()
        for duration, state in cycle_phases(states, north_green, east_green):
            connection.trafficlight.setRedYellowGreenState("junction", state)
            for _ in range(duration):
                connection.simulationStep()
                for vehicle_id in connection.simulation.getSubscriptionResults()[tc.VAR_DEPARTED_VEHICLES_IDS]:
                    arrivals[vehicle_id.split(".", 1)[0]] += 1
                edge_results = connection.edge.getAllSubscriptionResults()
                for direction, edge in edges.items():
                    stopped = edge_results[edge][tc.LAST_STEP_VEHICLE_HALTING_NUMBER]
                    queue_sum[direction] += stopped
                    peaks[direction] = max(peaks[direction], stopped)
        if measuring:
            observation = {
                "minute": minute + 1,
                "arrivals": {direction: arrivals[direction] for direction in APPROACHES},
                "queue": {direction: queue_sum[direction] / CYCLE for direction in APPROACHES},
                "green_north_south": north_green,
                "green_east_west": east_green,
            }
            history.append(observation)
            rows.append(observation)
        elif connection.simulation.getMinExpectedNumber() == 0:
            return rows, peaks
    raise RuntimeError("Traffic failed to clear within 30 minutes of the last scheduled departure.")


def summarize_trips(trips, peaks):
    total_wait, departure_delay, counts = Counter(), Counter(), Counter()
    for trip in trips:
        direction = trip.attrib["id"].split(".", 1)[0]
        counts[direction] += 1
        total_wait[direction] += float(trip.attrib["waitingTime"])
        departure_delay[direction] += float(trip.attrib["departDelay"])
    return [
        {
            "approach": direction,
            "completed_vehicles": counts[direction],
            "total_wait_seconds": total_wait[direction],
            "total_departure_delay_seconds": departure_delay[direction],
            "peak_queue": peaks[direction],
        }
        for direction in APPROACHES
    ]

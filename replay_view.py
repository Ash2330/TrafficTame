"""Prepare the vehicle positions and signal timings used by the dashboard replay."""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

from traffic_sim import (
    APPROACHES, BASE_GREEN, ROOT, cycle_phases, signal_states, sumo_binary, write_replay,
)

OUTPUT = ROOT / "outputs"
NETWORK = OUTPUT / "junction.net.xml"
TEMPLATE = Path(__file__).with_name("replay_player.html")


def route_file(scenario, seed):
    return OUTPUT / "schedules" / f"{scenario}_{seed}.rou.xml"


def prepare_replay(scenario, seed, cycles, config):
    observations = [
        {"green_north_south": north, "green_east_west": east} for north, east in cycles
    ]
    write_replay(NETWORK, route_file(scenario, seed), seed, observations, config)


def capture_vehicle_frames(config):
    export = config.parent / "positions.xml"
    subprocess.run(
        [
            sumo_binary("sumo"), "-c", str(config), "--no-step-log", "true",
            "--duration-log.disable", "true", "--fcd-output", str(export),
            "--device.fcd.period", "2", "--fcd-output.attributes", "id,x,y,angle,speed",
        ],
        check=True, capture_output=True, text=True, timeout=45,
    )
    frames, vehicle_ids = [], {}
    events = ET.iterparse(export, events=("start", "end"))
    _, root = next(events)
    for event, node in events:
        if event != "end" or node.tag != "timestep":
            continue
        vehicles = []
        for vehicle in node:
            values = vehicle.attrib
            identifier = vehicle_ids.setdefault(values["id"], len(vehicle_ids))
            vehicles.extend([
                identifier, round(float(values["x"]), 1), round(float(values["y"]), 1),
                round(float(values["angle"])), float(values["speed"]) < 0.1,
            ])
        frames.append([round(float(node.attrib["time"])), vehicles])
        root.remove(node)
    if not frames:
        raise RuntimeError("SUMO returned no frames for this replay.")
    return frames


def replay_geometry(cycles):
    root = ET.parse(NETWORK).getroot()
    lanes = {}
    for edge in root.findall("edge"):
        name = edge.attrib["id"]
        if name.startswith(":"):
            continue
        shape = edge.find("lane").attrib["shape"]
        lanes[name] = [list(map(float, point.split(",")[:2])) for point in shape.split()]
    links = {
        link.attrib["from"].removesuffix("_in"): int(link.attrib["linkIndex"])
        for link in root.findall("connection[@tl='junction']")
    }
    junction = root.find("junction[@id='junction']")
    center = [float(junction.attrib[axis]) for axis in ("x", "y")]
    states = signal_states(NETWORK)
    programs = [cycle_phases(states, north, east) for north, east in cycles]
    programs.append(cycle_phases(states, BASE_GREEN, BASE_GREEN))
    return {"lanes": lanes, "links": links, "center": center, "phases": programs}


def capture_replay(scenario, seed, cycles):
    with TemporaryDirectory(prefix="capture-", dir=OUTPUT) as directory:
        config = Path(directory) / "replay.sumocfg"
        prepare_replay(scenario, seed, cycles, config)
        frames = capture_vehicle_frames(config)
    return frames


def player_html(frames, cycles, approach, queues, comparison):
    data = {
        **replay_geometry(cycles), "frames": frames, "approach": approach,
        "approaches": APPROACHES, "queues": queues, "comparison": comparison,
    }
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace("__REPLAY_DATA__", payload, 1)

"""Train the queue forecaster and benchmark three SUMO signal policies."""

import argparse

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from traffic_sim import (
    APPROACHES, HISTORY, HORIZON, OPPOSITE, POLICIES, ROOT, SCENARIOS,
    build_network, open_replay, run_simulation, write_replay, write_schedule,
)

OUTPUT = ROOT / "outputs"
NETWORK = OUTPUT / "junction.net.xml"
MODEL = OUTPUT / "queue_model.joblib"
SEEDS = {"train": range(10, 18), "validation": range(18, 20), "test": range(20, 23)}
FEATURES = [
    f"{measurement}_lag_{lag}"
    for lag in range(HISTORY)
    for measurement in ("queue", "arrivals")
] + ["opposite_queue", "cross_traffic_queue"]


def feature_rows(history):
    recent = list(history)[-HISTORY:]
    latest = recent[-1]["queue"]
    rows = []
    for approach in APPROACHES:
        row = {}
        for lag, observation in enumerate(reversed(recent)):
            row[f"queue_lag_{lag}"] = observation["queue"][approach]
            row[f"arrivals_lag_{lag}"] = observation["arrivals"][approach]
        opposite = OPPOSITE[approach]
        row["opposite_queue"] = latest[opposite]
        row["cross_traffic_queue"] = sum(latest[other] for other in APPROACHES
                                         if other not in (approach, opposite))
        rows.append(row)
    return rows


def training_rows(observations, metadata):
    for index in range(HISTORY - 1, len(observations) - HORIZON):
        features = feature_rows(observations[index - HISTORY + 1:index + 1])
        future = observations[index + HORIZON]
        for approach, row in zip(APPROACHES, features):
            yield {
                **metadata, "approach": approach,
                "forecast_minute": observations[index]["minute"],
                "target_minute": future["minute"],
                "actual_queue": future["queue"][approach],
                **row,
            }


def make_predictor(model):
    def predict(history):
        frame = pd.DataFrame(feature_rows(history), columns=FEATURES)
        forecast = model.predict(frame).clip(min=0)
        return dict(zip(APPROACHES, forecast))

    return predict


def schedule_file(scenario, seed):
    return OUTPUT / "schedules" / f"{scenario}_{seed}.rou.xml"


def trace_rows(observations, metadata):
    for observation in observations:
        for approach in APPROACHES:
            axis = "north_south" if approach in ("north", "south") else "east_west"
            yield {
                **metadata, "minute": observation["minute"], "approach": approach,
                "queue": observation["queue"][approach],
                "green_seconds": observation[f"green_{axis}"],
            }


def run_experiment():
    build_network(NETWORK)
    dataset, metrics, traces = [], [], []
    for scenario in SCENARIOS:
        for split, seeds in SEEDS.items():
            print(f"Collecting {split} runs for {scenario}", flush=True)
            for seed in seeds:
                meta = {"run_id": f"{scenario}_{seed}", "scenario": scenario, "seed": seed}
                schedule = schedule_file(scenario, seed)
                write_schedule(schedule, scenario, seed)
                observations, trips = run_simulation(NETWORK, schedule, seed)
                dataset.extend(training_rows(observations, {**meta, "split": split}))
                if split == "test":
                    fixed = {**meta, "policy": "fixed"}
                    metrics.extend({**fixed, **trip} for trip in trips)
                    traces.extend(trace_rows(observations, fixed))

    samples = pd.DataFrame(dataset)
    train = samples[samples["split"] == "train"]
    model = HistGradientBoostingRegressor(
        max_iter=150, max_leaf_nodes=15, learning_rate=0.08, random_state=42,
        early_stopping=False,
    )
    model.fit(train[FEATURES], train["actual_queue"])
    joblib.dump(model, MODEL)
    samples.to_csv(OUTPUT / "training_data.csv", index=False)

    evaluation = samples[samples["split"] != "train"].copy()
    evaluation["model_queue"] = model.predict(evaluation[FEATURES]).clip(min=0)
    evaluation["baseline_queue"] = evaluation["queue_lag_0"]
    evaluation["model_error"] = (evaluation["actual_queue"] - evaluation["model_queue"]).abs()
    evaluation["baseline_error"] = (evaluation["actual_queue"] - evaluation["baseline_queue"]).abs()
    evaluation.to_csv(OUTPUT / "forecasts.csv", index=False)
    print("\nMean absolute queue error, in vehicles", flush=True)
    print(evaluation.groupby(["split", "scenario"])[["model_error", "baseline_error"]].mean().round(3),
          flush=True)

    predict = make_predictor(model)
    for scenario in SCENARIOS:
        print(f"Comparing signal policies for {scenario}", flush=True)
        for seed in SEEDS["test"]:
            for policy in POLICIES[1:]:
                meta = {"run_id": f"{scenario}_{seed}", "scenario": scenario, "seed": seed,
                        "policy": policy}
                observations, trips = run_simulation(
                    NETWORK, schedule_file(scenario, seed), seed, policy, predict,
                )
                metrics.extend({**meta, **trip} for trip in trips)
                traces.extend(trace_rows(observations, meta))

    pd.DataFrame(metrics).to_csv(OUTPUT / "policy_metrics.csv", index=False)
    pd.DataFrame(traces).to_csv(OUTPUT / "policy_traces.csv", index=False)
    print(f"Results saved to {OUTPUT}")


def replay(scenario, seed, policy):
    if policy == "forecast" and not MODEL.is_file():
        raise SystemExit("Run 'python pipeline.py run' to train the forecaster first.")
    if not NETWORK.is_file():
        build_network(NETWORK)
    schedule = schedule_file(scenario, seed)
    if not schedule.is_file():
        write_schedule(schedule, scenario, seed)
    predict = make_predictor(joblib.load(MODEL)) if policy == "forecast" else None
    print("Preparing the SUMO replay...", flush=True)
    observations, trips = run_simulation(NETWORK, schedule, seed, policy, predict)
    config = OUTPUT / "replays" / f"{scenario}_{seed}_{policy}.sumocfg"
    write_replay(NETWORK, schedule, seed, observations, config)
    results = pd.DataFrame(trips)
    print(results.to_string(index=False))
    print(f"Replay configuration: {config}", flush=True)
    open_replay(config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("run", help="Train the model and benchmark all policies.")
    playback = commands.add_parser("replay", help="Animate a simulation in SUMO GUI.")
    playback.add_argument("--scenario", choices=SCENARIOS, default="directional_rush")
    playback.add_argument("--seed", type=int, default=20)
    playback.add_argument("--policy", choices=POLICIES, default="forecast")
    args = parser.parse_args()
    if args.command == "replay":
        replay(args.scenario, args.seed, args.policy)
    else:
        run_experiment()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Simulation cancelled.") from None

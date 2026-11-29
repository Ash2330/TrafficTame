"""Train the queue forecaster and benchmark three SUMO signal policies."""

import argparse

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from traffic_sim import (
    APPROACHES, HISTORY, HORIZON, OPPOSITE, POLICIES, ROOT, SCENARIOS,
    build_network, open_replay, run_simulation, write_replay, write_schedule,
)

OUTPUT = ROOT / "outputs"
NETWORK = OUTPUT / "junction.net.xml"
MODEL = OUTPUT / "queue_model.joblib"
FOREST_MODEL = OUTPUT / "models" / "random_forest.joblib"
BASELINE_NAME = "Queue stays the same"
CONTROLLER_MODEL_NAME = "Histogram gradient boosting"
SEEDS = {"train": range(10, 18), "validation": range(18, 20), "test": range(20, 23)}
CONTROLLER_SEEDS = range(30, 36)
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


def fit_forecasters(samples):
    models = {
        "hist_gradient_boosting": (
            CONTROLLER_MODEL_NAME,
            HistGradientBoostingRegressor(
                max_iter=150, max_leaf_nodes=15, learning_rate=0.08,
                random_state=42, early_stopping=False,
            ),
        ),
        "ridge": ("Ridge regression", make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
        "decision_tree": (
            "Decision tree", DecisionTreeRegressor(max_depth=5, min_samples_leaf=20, random_state=42),
        ),
        "random_forest": (
            "Random forest",
            RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=2),
        ),
    }
    train = samples.loc[samples["split"] == "train"]
    for _, model in models.values():
        model.fit(train[FEATURES], train["actual_queue"])
    return models


def report_forecasters(samples, models):
    columns = [
        "run_id", "scenario", "seed", "split", "approach", "forecast_minute",
        "target_minute", "actual_queue",
    ]
    held_out = samples.loc[samples["split"].isin(["validation", "test"])]
    predictions = held_out[columns].copy()
    predictions["persistence"] = held_out["queue_lag_0"]
    labels = {"persistence": BASELINE_NAME}
    model_dir = OUTPUT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    for key, (name, model) in models.items():
        labels[key] = name
        predictions[key] = model.predict(held_out[FEATURES]).clip(min=0)
        if key != "hist_gradient_boosting":
            joblib.dump(model, model_dir / f"{key}.joblib")

    results = []
    for split, split_rows in predictions.groupby("split"):
        groups = [("overall", split_rows), *split_rows.groupby("scenario")]
        for scenario, rows in groups:
            for key, name in labels.items():
                results.append({
                    "split": split, "scenario": scenario, "model": name, "examples": len(rows),
                    "mae": mean_absolute_error(rows["actual_queue"], rows[key]),
                    "rmse": root_mean_squared_error(rows["actual_queue"], rows[key]),
                })
    results = pd.DataFrame(results).sort_values(["split", "scenario", "mae"])
    predictions.to_csv(OUTPUT / "model_predictions.csv", index=False)
    results.to_csv(OUTPUT / "model_comparison.csv", index=False)
    overall = results.loc[results["scenario"] == "overall", ["split", "model", "mae", "rmse"]]
    print("\nFive-minute forecast errors, in vehicles (lower is better)", flush=True)
    print(overall.to_string(index=False, float_format=lambda value: f"{value:.3f}"), flush=True)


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
    models = fit_forecasters(samples)
    report_forecasters(samples, models)
    _, model = models["hist_gradient_boosting"]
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


def load_forecaster(path):
    if not path.is_file():
        command = "compare" if path == FOREST_MODEL else "run"
        raise SystemExit(f"Run 'python pipeline.py {command}' to train the forecaster first.")
    return make_predictor(joblib.load(path))


def compare_controllers():
    controllers = (
        ("fixed", "fixed", None),
        ("current_queue", "current_queue", None),
        ("hist_gradient_boosting", "forecast", load_forecaster(MODEL)),
        ("random_forest", "forecast", load_forecaster(FOREST_MODEL)),
    )
    if not NETWORK.is_file():
        build_network(NETWORK)
    metrics, traces = [], []
    for scenario in SCENARIOS:
        for seed in CONTROLLER_SEEDS:
            print(f"Comparing controllers on {scenario}, seed {seed}", flush=True)
            schedule = schedule_file(scenario, seed)
            write_schedule(schedule, scenario, seed)
            for name, policy, predict in controllers:
                meta = {"run_id": f"{scenario}_{seed}", "scenario": scenario, "seed": seed,
                        "policy": name}
                observations, trips = run_simulation(NETWORK, schedule, seed, policy, predict)
                metrics.extend({**meta, **trip} for trip in trips)
                traces.extend(trace_rows(observations, meta))

    run_metrics = pd.DataFrame(metrics)
    run_metrics["total_delay_seconds"] = (
        run_metrics["total_wait_seconds"] + run_metrics["total_departure_delay_seconds"]
    )
    run_metrics.to_csv(OUTPUT / "controller_metrics.csv", index=False)
    pd.DataFrame(traces).to_csv(OUTPUT / "controller_traces.csv", index=False)
    summary = run_metrics.groupby(["scenario", "policy"], as_index=False).agg(
        vehicles=("completed_vehicles", "sum"),
        total_delay_seconds=("total_delay_seconds", "sum"),
        peak_queue=("peak_queue", "max"),
    )
    summary["average_wait_seconds"] = summary["total_delay_seconds"] / summary["vehicles"]
    summary.to_csv(OUTPUT / "controller_comparison.csv", index=False)
    print("\nAverage waiting time per vehicle (seconds)", flush=True)
    print(summary.pivot(index="scenario", columns="policy", values="average_wait_seconds").round(3))


def replay(scenario, seed, policy, model="hist_gradient_boosting"):
    model_path = FOREST_MODEL if model == "random_forest" else MODEL
    predict = load_forecaster(model_path) if policy == "forecast" else None
    if not NETWORK.is_file():
        build_network(NETWORK)
    schedule = schedule_file(scenario, seed)
    if not schedule.is_file():
        write_schedule(schedule, scenario, seed)
    print("Preparing the SUMO replay...", flush=True)
    observations, trips = run_simulation(NETWORK, schedule, seed, policy, predict)
    replay_name = "forecast_random_forest" if policy == "forecast" and model == "random_forest" else policy
    config = OUTPUT / "replays" / f"{scenario}_{seed}_{replay_name}.sumocfg"
    write_replay(NETWORK, schedule, seed, observations, config)
    results = pd.DataFrame(trips)
    print(results.to_string(index=False))
    print(f"Replay configuration: {config}", flush=True)
    open_replay(config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("run", help="Train and compare the models, then benchmark all policies.")
    commands.add_parser("compare", help="Compare forecasters using the saved training data.")
    commands.add_parser("compare-controllers", help="Compare both forecast models as signal controllers.")
    playback = commands.add_parser("replay", help="Animate a simulation in SUMO GUI.")
    playback.add_argument("--scenario", choices=SCENARIOS, default="directional_rush")
    playback.add_argument("--seed", type=int, default=20)
    playback.add_argument("--policy", choices=POLICIES, default="forecast")
    playback.add_argument("--model", choices=("hist_gradient_boosting", "random_forest"),
                          default="hist_gradient_boosting", help="Model used by the forecast policy.")
    args = parser.parse_args()
    if args.command == "replay":
        replay(args.scenario, args.seed, args.policy, args.model)
    elif args.command == "compare-controllers":
        compare_controllers()
    elif args.command == "compare":
        dataset = OUTPUT / "training_data.csv"
        if not dataset.is_file():
            raise SystemExit("Run 'python pipeline.py run' to generate the training data first.")
        samples = pd.read_csv(dataset)
        report_forecasters(samples, fit_forecasters(samples))
    else:
        run_experiment()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Simulation cancelled.") from None

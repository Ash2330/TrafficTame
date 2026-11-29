"""Explore held-out traffic forecasts and signal policy comparisons."""

from math import ceil
from pathlib import Path
import subprocess

import altair as alt
import pandas as pd
import streamlit as st

from replay_view import NETWORK, capture_replay, player_html, prepare_replay, route_file
from traffic_sim import APPROACHES, open_replay

OUTPUT = Path(__file__).resolve().parent / "outputs"
SCENARIO_NAMES = {
    "light": "Light traffic",
    "balanced_rush": "Balanced rush hour",
    "directional_rush": "Directional rush hour",
}
POLICY_NAMES = {
    "fixed": "Fixed timing",
    "current_queue": "Current queue",
    "forecast": "Forecast",
}
POLICY_COLORS = ["#65738b", "#008676", "#6d4bd2"]
FORECAST_SERIES = {
    "actual_queue": {"label": "Recorded queue", "color": "#1a2942"},
    "model_queue": {"label": "Histogram boosting forecast", "color": "#6d4bd2"},
    "baseline_queue": {"label": "Queue stays the same", "color": "#a97728"},
}
CONTROLLER_NAMES = {
    "fixed": "Fixed timing",
    "current_queue": "Current queue",
    "hist_gradient_boosting": "Histogram boosting",
    "random_forest": "Random forest",
}


def read_results():
    return tuple(pd.read_csv(OUTPUT / name) for name in (
        "forecasts.csv", "policy_metrics.csv", "policy_traces.csv",
    ))


@st.cache_data(show_spinner=False, max_entries=12)
def replay_frames(scenario, seed, cycles, input_versions):
    """Cache a capture until its network, route file, or phase timings change."""
    return capture_replay(scenario, seed, cycles)


def forecast_rows(forecasts, seed, approach):
    selected = forecasts.loc[(forecasts["seed"] == seed) & (forecasts["approach"] == approach)]
    return selected[["target_minute", *FORECAST_SERIES]].sort_values("target_minute")


def forecast_queue_limit(rows):
    return max(2, ceil(rows[list(FORECAST_SERIES)].max().max()))


def replay_queue_comparison(traces, seed, approach):
    recorded = traces.loc[(traces["seed"] == seed) & (traces["approach"] == approach)]
    queues = recorded.pivot(index="minute", columns="policy", values="queue")
    timing_lines = {
        "fixed": ("Fixed timing queue", "#1a2942"),
        "forecast": ("Forecast-based timing queue", "#008676"),
    }
    queues = queues.reindex(columns=list(timing_lines)).sort_index()
    if queues.empty or queues.isna().any().any():
        return None

    return {
        "minutes": queues.index.tolist(),
        "maximum": max(2, ceil(queues.max().max())),
        "series": [
            {"label": label, "color": color, "values": queues[key].tolist()}
            for key, (label, color) in timing_lines.items()
        ],
    }


def show_replay(traces, scenario, seed, approach, policy):
    try:
        versions = tuple(path.stat().st_mtime_ns for path in (NETWORK, route_file(scenario, seed)))
        selected = traces.loc[(traces["seed"] == seed) & (traces["policy"] == policy)]
        timings = selected.pivot(index="minute", columns="approach", values="green_seconds")
        cycles = tuple((int(north), int(east)) for north, east in zip(timings["north"], timings["east"]))
        queues = selected.loc[selected["approach"] == approach].sort_values("minute")["queue"].tolist()
        comparison = None if policy == "current_queue" else replay_queue_comparison(traces, seed, approach)
        with st.spinner("Loading vehicle positions from SUMO…"):
            frames = replay_frames(scenario, seed, cycles, versions)
        st.iframe(
            player_html(frames, cycles, approach, queues, comparison),
            alt="SUMO vehicle playback and synchronized queue chart",
        )
        if comparison is not None:
            st.caption("Both lines show recorded SUMO queues for the same vehicle schedule.")
        elif policy != "current_queue":
            st.info("The saved runs for this selection lack matching records for the timing comparison.")
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        st.error("Could not prepare the SUMO playback. Check the generated experiment files and SUMO install.")
        with st.expander("Error details"):
            st.code(getattr(error, "stderr", None) or str(error))
        return

    if st.button("Open this run in SUMO GUI"):
        config = OUTPUT / "replays" / f"{scenario}_{seed}_{policy}.sumocfg"
        try:
            prepare_replay(scenario, seed, cycles, config)
            open_replay(config)
            st.success("Opened the selected run in SUMO GUI.")
        except (OSError, RuntimeError) as error:
            st.error(f"Could not open SUMO GUI. {error}")


def line_chart(data, minute_column, value_column, label_column, labels, colors, y_title,
               x_domain=None, y_domain=None):
    x_scale = alt.Scale(zero=False) if x_domain is None else alt.Scale(domain=x_domain, nice=False)
    y_scale = alt.Scale(zero=True) if y_domain is None else alt.Scale(domain=y_domain, nice=False)
    return alt.Chart(data).mark_line(strokeWidth=2.4).encode(
        x=alt.X(f"{minute_column}:Q", title="Simulation minute", scale=x_scale),
        y=alt.Y(f"{value_column}:Q", title=y_title, scale=y_scale),
        color=alt.Color(
            f"{label_column}:N", title=None,
            scale=alt.Scale(domain=labels, range=colors),
            legend=alt.Legend(orient="top"),
        ),
        tooltip=[
            alt.Tooltip(f"{label_column}:N", title="Series"),
            alt.Tooltip(f"{minute_column}:Q", title="Minute", format=".0f"),
            alt.Tooltip(f"{value_column}:Q", title=y_title, format=".2f"),
        ],
    ).properties(height=310).interactive()


def show_forecast(forecasts, seed, approach):
    mean_error = forecasts[["model_error", "baseline_error"]].mean()
    model, baseline, difference = st.columns(3)
    model.metric("Histogram boosting error", f"{mean_error['model_error']:.2f} vehicles")
    baseline.metric("Baseline error", f"{mean_error['baseline_error']:.2f} vehicles")
    difference.metric("Difference in error",
                      f"{mean_error['model_error'] - mean_error['baseline_error']:+.2f} vehicles")
    st.caption("Mean absolute error across all approaches and held-out runs with fixed timing.")
    selected = forecast_rows(forecasts, seed, approach)
    series = {column: style["label"] for column, style in FORECAST_SERIES.items()}
    chart_data = selected.melt(
        id_vars="target_minute", value_vars=list(series), var_name="series", value_name="vehicles",
    )
    chart_data["series"] = chart_data["series"].map(series)
    st.subheader(f"{approach.title()} approach")
    st.altair_chart(line_chart(
        chart_data, "target_minute", "vehicles", "series",
        list(series.values()), [style["color"] for style in FORECAST_SERIES.values()], "Mean stopped vehicles",
        x_domain=[int(selected["target_minute"].iloc[0]), int(selected["target_minute"].iloc[-1])],
        y_domain=[0, forecast_queue_limit(selected)],
    ), width="stretch")
    st.caption("The forecast lines predict queues under fixed timing, regardless of the replay policy selected.")


def show_model_comparison(scenario):
    comparison_file = OUTPUT / "model_comparison.csv"
    if not comparison_file.is_file():
        return

    st.subheader("Forecast model comparison")
    scope = st.selectbox(
        "Comparison scope", ["overall", scenario],
        format_func=lambda value: "All traffic scenarios" if value == "overall" else SCENARIO_NAMES[value],
    )
    comparison = pd.read_csv(comparison_file)
    scoped = comparison.loc[comparison["scenario"] == scope]
    scores = scoped.pivot(index="model", columns="split", values=["mae", "rmse"])
    table = pd.DataFrame({
        "Validation MAE": scores[("mae", "validation")],
        "Test MAE": scores[("mae", "test")],
        "Test RMSE": scores[("rmse", "test")],
    }).sort_values("Test MAE").rename_axis("Model").reset_index()
    st.dataframe(
        table, width="stretch", hide_index=True,
        column_config={
            name: st.column_config.NumberColumn(name, format="%.3f")
            for name in table.columns[1:]
        },
    )
    st.caption(
        "Errors are measured in vehicles. Lower is better. RMSE gives more weight to large misses. "
        "The original signal policy experiment uses histogram gradient boosting."
    )


def show_policies(metrics, traces, seed, approach):
    aggregate = metrics.groupby("policy").sum(numeric_only=True).reindex(POLICY_NAMES)
    columns = st.columns(3)
    for column, (policy, label) in zip(columns, POLICY_NAMES.items()):
        total = aggregate.loc[policy]
        wait = (total["total_wait_seconds"] + total["total_departure_delay_seconds"]) / total["completed_vehicles"]
        column.metric(label, f"{wait:.1f} s")
    st.caption("Average waiting per vehicle across held-out runs, including time waiting to enter the network.")

    selected = traces[(traces["seed"] == seed) & (traces["approach"] == approach)].copy()
    selected["policy"] = selected["policy"].map(POLICY_NAMES)
    st.subheader(f"{approach.title()} approach")
    labels = list(POLICY_NAMES.values())
    st.altair_chart(line_chart(
        selected, "minute", "queue", "policy", labels, POLICY_COLORS, "Mean stopped vehicles",
    ), width="stretch")
    with st.expander("Green time by policy"):
        st.altair_chart(line_chart(
            selected, "minute", "green_seconds", "policy", labels, POLICY_COLORS,
            "Green seconds per cycle",
        ), width="stretch")

    summary = metrics.groupby(["approach", "policy"], as_index=False).agg(
        vehicles=("completed_vehicles", "sum"),
        stopped_time=("total_wait_seconds", "sum"),
        entry_delay=("total_departure_delay_seconds", "sum"),
        peak_queue=("peak_queue", "max"),
    )
    summary["wait"] = (summary["stopped_time"] + summary["entry_delay"]) / summary["vehicles"]
    summary["approach"] = summary["approach"].str.title()
    summary["policy"] = summary["policy"].map(POLICY_NAMES)
    st.subheader("Results by approach")
    st.dataframe(
        summary[["approach", "policy", "vehicles", "wait", "peak_queue"]],
        column_config={
            "approach": "Approach",
            "policy": "Signal policy",
            "vehicles": "Completed vehicles",
            "wait": st.column_config.NumberColumn("Average wait (s)", format="%.1f"),
            "peak_queue": "Peak stopped vehicles",
        },
        hide_index=True,
        width="stretch",
    )


def show_controller_comparison(scenario, approach):
    summary = pd.read_csv(OUTPUT / "controller_comparison.csv")
    metrics = pd.read_csv(OUTPUT / "controller_metrics.csv")
    traces = pd.read_csv(OUTPUT / "controller_traces.csv")
    scoped = summary.loc[summary["scenario"] == scenario].set_index("policy")
    road = metrics.loc[(metrics["scenario"] == scenario) & (metrics["approach"] == approach)]
    by_road = road.groupby("policy").agg(
        total_delay_seconds=("total_delay_seconds", "sum"),
        vehicles=("completed_vehicles", "sum"),
        peak_queue=("peak_queue", "max"),
    )
    scores = pd.DataFrame({
        "Controller": list(CONTROLLER_NAMES.values()),
        "overall_wait": scoped.reindex(CONTROLLER_NAMES)["average_wait_seconds"].to_list(),
        "road_wait": (by_road["total_delay_seconds"] / by_road["vehicles"]).reindex(CONTROLLER_NAMES).to_list(),
        "road_peak": by_road["peak_queue"].reindex(CONTROLLER_NAMES).to_list(),
    })
    road_name = approach.title()
    st.subheader("Forecast models as traffic-light controllers")
    st.caption("Four controllers replay the same six new vehicle schedules for the selected traffic scenario.")
    st.dataframe(
        scores, hide_index=True, width="stretch",
        column_config={
            "overall_wait": st.column_config.NumberColumn("Overall mean wait (s)", format="%.2f"),
            "road_wait": st.column_config.NumberColumn(f"{road_name} mean wait (s)", format="%.2f"),
            "road_peak": f"{road_name} peak queue (vehicles)",
        },
    )

    traces = traces.loc[(traces["scenario"] == scenario) & (traces["approach"] == approach)]
    seed = st.selectbox("Controller comparison seed", sorted(traces["seed"].unique()))
    selected = traces.loc[traces["seed"] == seed].copy()
    selected["policy"] = selected["policy"].map(CONTROLLER_NAMES)
    st.subheader(f"{approach.title()} approach")
    st.altair_chart(line_chart(
        selected, "minute", "queue", "policy", list(CONTROLLER_NAMES.values()),
        [*POLICY_COLORS, "#bc552c"], "Mean stopped vehicles",
    ), width="stretch")


st.set_page_config(page_title="Traffic Congestion Predictor and Simulator", layout="wide")
st.title("Traffic Congestion Predictor and Simulator")
st.caption("Five-minute queue forecasts and signal timing experiments for one simulated intersection.")

try:
    forecasts, metrics, traces = read_results()
except FileNotFoundError:
    st.info("Generate the experiment results from the project folder to load this dashboard.")
    st.code("python pipeline.py run", language="powershell")
    st.stop()

filters = st.columns([2, 1, 1, 2])
scenario = filters[0].selectbox("Traffic scenario", list(SCENARIO_NAMES),
                                index=2, format_func=SCENARIO_NAMES.get)
forecasts = forecasts[(forecasts["scenario"] == scenario) & (forecasts["split"] == "test")]
seed = filters[1].selectbox("Simulation seed", sorted(forecasts["seed"].unique()))
approach = filters[2].selectbox("Approach", APPROACHES, format_func=str.title)
policy = filters[3].selectbox("Replay policy", list(POLICY_NAMES), index=2, format_func=POLICY_NAMES.get)

scenario_traces = traces[traces["scenario"] == scenario]
replay_tab, forecast_tab, policy_tab = st.tabs(["Intersection replay", "Queue forecast", "Signal timing"])
with replay_tab:
    show_replay(scenario_traces, scenario, seed, approach, policy)
with forecast_tab:
    show_forecast(forecasts, seed, approach)
    show_model_comparison(scenario)
with policy_tab:
    show_policies(metrics[metrics["scenario"] == scenario], scenario_traces, seed, approach)
    controller_files = ("controller_comparison.csv", "controller_metrics.csv", "controller_traces.csv")
    if all((OUTPUT / name).is_file() for name in controller_files):
        show_controller_comparison(scenario, approach)

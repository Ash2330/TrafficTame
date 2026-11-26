"""Explore held-out traffic forecasts and signal policy comparisons."""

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


def read_results():
    return tuple(pd.read_csv(OUTPUT / name) for name in (
        "forecasts.csv", "policy_metrics.csv", "policy_traces.csv",
    ))


@st.cache_data(show_spinner=False, max_entries=12)
def replay_frames(scenario, seed, cycles, input_versions):
    """Cache a capture until its network, route file, or phase timings change."""
    return capture_replay(scenario, seed, cycles)


def show_replay(traces, forecasts, scenario, seed, approach, policy):
    try:
        versions = tuple(path.stat().st_mtime_ns for path in (NETWORK, route_file(scenario, seed)))
        selected = traces.loc[(traces["seed"] == seed) & (traces["policy"] == policy)]
        timings = selected.pivot(index="minute", columns="approach", values="green_seconds")
        cycles = tuple((int(north), int(east)) for north, east in zip(timings["north"], timings["east"]))
        queues = selected.loc[selected["approach"] == approach].sort_values("minute")["queue"].tolist()
        model = forecasts.loc[(forecasts["seed"] == seed) & (forecasts["approach"] == approach)]
        forecast_line = (
            model[["target_minute", "model_queue"]].sort_values("target_minute").values.tolist()
            if policy == "fixed" else []
        )
        with st.spinner("Loading vehicle positions from SUMO…"):
            frames = replay_frames(scenario, seed, cycles, versions)
        st.iframe(
            player_html(frames, cycles, approach, queues, forecast_line),
            alt="SUMO vehicle playback and synchronized queue chart",
        )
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


def line_chart(data, minute_column, value_column, label_column, labels, colors, y_title):
    return alt.Chart(data).mark_line(strokeWidth=2.4).encode(
        x=alt.X(f"{minute_column}:Q", title="Simulation minute", scale=alt.Scale(zero=False)),
        y=alt.Y(f"{value_column}:Q", title=y_title, scale=alt.Scale(zero=True)),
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
    model.metric("Model error", f"{mean_error['model_error']:.2f} vehicles")
    baseline.metric("Baseline error", f"{mean_error['baseline_error']:.2f} vehicles")
    difference.metric("Difference in error",
                      f"{mean_error['model_error'] - mean_error['baseline_error']:+.2f} vehicles")
    st.caption("Mean absolute error across all approaches and held-out runs with fixed timing.")
    selected = forecasts[(forecasts["seed"] == seed) & (forecasts["approach"] == approach)]
    series = {
        "actual_queue": "Actual",
        "model_queue": "Five-minute forecast",
        "baseline_queue": "Queue stays the same",
    }
    chart_data = selected.melt(
        id_vars="target_minute", value_vars=list(series), var_name="series", value_name="vehicles",
    )
    chart_data["series"] = chart_data["series"].map(series)
    st.subheader(f"{approach.title()} approach")
    st.altair_chart(line_chart(
        chart_data, "target_minute", "vehicles", "series",
        list(series.values()), ["#1a2942", "#6d4bd2", "#a97728"], "Mean stopped vehicles",
    ), width="stretch")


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
    show_replay(scenario_traces, forecasts, scenario, seed, approach, policy)
with forecast_tab:
    show_forecast(forecasts, seed, approach)
with policy_tab:
    show_policies(metrics[metrics["scenario"] == scenario], scenario_traces, seed, approach)

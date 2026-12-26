import pandas as pd
import plotly.express as px
import streamlit as st

import openf1_data as f1

COLOURS = {"SOFT": "#d62728", "MEDIUM": "#e0b000", "HARD": "#555555",
           "INTERMEDIATE": "#2ca02c", "WET": "#1f77b4"}

st.set_page_config(page_title="F1 telemetry dashboard", layout="wide")
st.title("F1 race pace and tyre wear")
st.caption("Data: OpenF1 (historical, free). Wear and fuel figures are estimates, not measurements.")


@st.cache_data(show_spinner="Looking up races...")
def races_for(year):
    return f1.list_races(year)


@st.cache_data(show_spinner="Downloading race data (first time only)...")
def race_laps(session_key):
    return f1.load_race(session_key)


# ---- sidebar controls ----
st.sidebar.header("Choose data")
year = st.sidebar.selectbox("Season", [2026, 2025, 2024, 2023], index=2)
races = races_for(year)
if races.empty:
    st.warning("No races found for that season yet.")
    st.stop()
label = st.sidebar.selectbox("Race", races["label"])
session_key = int(races.loc[races["label"] == label, "session_key"].iloc[0])

try:
    clean = race_laps(session_key)
except Exception as error:  # show a readable message instead of a crash
    st.error(f"Could not load this race: {error}")
    st.stop()
if clean.empty:
    st.warning("OpenF1 has no usable lap data for this race.")
    st.stop()

fuel = st.sidebar.slider("Fuel effect (s per lap) - assumption", 0.0, 0.08, 0.03, 0.005,
                         help="How much faster the car gets each lap as fuel burns off.")
laps = f1.add_fuel_correction(clean, fuel)

all_drivers = sorted(laps["name_acronym"].unique())
default = ["VER"] if "VER" in all_drivers else all_drivers[:1]
chosen = st.sidebar.multiselect("Drivers", all_drivers, default=default)
if not chosen:
    st.info("Pick at least one driver in the sidebar.")
    st.stop()
selected = laps[laps["name_acronym"].isin(chosen)]

# ---- main page ----
tab1, tab2, tab3 = st.tabs(["Lap times", "Tyre wear", "How to read this"])

with tab1:
    colour_by = st.radio("Colour by", ["Compound", "Driver"], horizontal=True)
    if colour_by == "Compound":
        fig = px.scatter(selected, x="lap_number", y="lap_duration", color="compound",
                         symbol="name_acronym", color_discrete_map=COLOURS)
    else:
        fig = px.line(selected.sort_values("lap_number"), x="lap_number", y="lap_duration",
                      color="name_acronym", markers=True)
    fig.update_layout(xaxis_title="Lap", yaxis_title="Lap time (s)", legend_title="")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Lap 1, pit laps and slow laps (over 107% of the driver's median) are removed.")

with tab2:
    fig2 = px.scatter(selected, x="tyre_age", y="fuel_corrected", color="compound",
                      symbol="name_acronym", color_discrete_map=COLOURS)
    fig2.update_layout(xaxis_title="Tyre age (laps)", yaxis_title="Fuel-corrected lap time (s)",
                       legend_title="")
    st.plotly_chart(fig2, use_container_width=True)
    table = f1.tyre_wear_table(selected)
    if table.empty:
        st.info("No stint has enough laps for a wear estimate.")
    else:
        st.subheader("Estimated wear per stint")
        st.dataframe(table, hide_index=True, use_container_width=True)
        st.caption("A positive number means lap times get slower as the tyres age. "
                   "Compare stints with each other: the fuel setting shifts every number "
                   "by the same amount.")

with tab3:
    st.markdown(
        """
**Measured:** lap times, tyre compound and tyre age, from OpenF1.

**Estimated:** the fuel correction (a fixed seconds-per-lap that you set) and the wear figures.
Wear is a straight-line fit through one stint, so traffic, driver pace management and track
changes are mixed in.

**Left out:** lap 1, pit in and out laps, and laps slower than 107% of the driver's median.
        """
    )

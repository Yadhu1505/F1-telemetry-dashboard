"""Download and clean race data from the OpenF1 API (free historical data, no login)."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE = "https://api.openf1.org/v1"
CACHE = Path(__file__).parent / "cache"
CACHE.mkdir(exist_ok=True)


def get(endpoint, use_cache=True, **params):
    """Download JSON from OpenF1 once, then reuse the saved copy from cache/."""
    name = endpoint + "_" + "_".join(f"{k}-{v}" for k, v in sorted(params.items())) + ".json"
    file = CACHE / name
    if use_cache and file.exists():
        return json.loads(file.read_text())
    for attempt in range(5):
        response = requests.get(f"{BASE}/{endpoint}", params=params, timeout=60)
        if response.status_code == 429:  # too many requests: wait and retry
            time.sleep(2 * (attempt + 1))
            continue
        response.raise_for_status()
        data = response.json()
        file.write_text(json.dumps(data))
        time.sleep(0.5)
        return data
    raise RuntimeError("OpenF1 is rate limiting requests. Wait a minute and try again.")


def list_races(year):
    """One row per race in a season."""
    # The current season changes every race weekend, so do not reuse a saved copy of it.
    sessions = pd.DataFrame(get("sessions", use_cache=(year < 2026), year=year, session_name="Race"))
    if sessions.empty:
        return sessions
    sessions = sessions.sort_values("date_start")
    sessions["label"] = sessions["country_name"] + " (" + sessions["location"] + ")"
    return sessions[["session_key", "label", "date_start"]].reset_index(drop=True)


def load_race_full(session_key):
    """Return (all_laps, clean_laps). all_laps keeps pit laps and slow laps, with pit flags."""
    drivers = pd.DataFrame(get("drivers", session_key=session_key)).drop_duplicates("driver_number")
    laps = pd.DataFrame(get("laps", session_key=session_key))
    stints = pd.DataFrame(get("stints", session_key=session_key))
    pits = pd.DataFrame(get("pit", session_key=session_key))

    laps["compound"] = None
    laps["tyre_age"] = np.nan
    laps["stint"] = np.nan
    for _, s in stints.iterrows():
        end = 999 if pd.isna(s["lap_end"]) else s["lap_end"]
        mask = (
            (laps["driver_number"] == s["driver_number"])
            & (laps["lap_number"] >= s["lap_start"])
            & (laps["lap_number"] <= end)
        )
        laps.loc[mask, "compound"] = s["compound"]
        laps.loc[mask, "tyre_age"] = s["tyre_age_at_start"] + (laps.loc[mask, "lap_number"] - s["lap_start"])
        laps.loc[mask, "stint"] = s["stint_number"]

    laps = laps.merge(drivers[["driver_number", "name_acronym"]], on="driver_number")
    laps["total_laps"] = laps["lap_number"].max()
    if "is_pit_out_lap" not in laps.columns:
        laps["is_pit_out_lap"] = False
    laps["is_pit_out_lap"] = laps["is_pit_out_lap"].fillna(False).astype(bool)
    pit_keys = set(zip(pits["driver_number"], pits["lap_number"])) if not pits.empty else set()
    laps["pit_in"] = [(d, n) in pit_keys for d, n in zip(laps["driver_number"], laps["lap_number"])]

    clean = laps.dropna(subset=["lap_duration", "compound"]).copy()
    clean = clean[clean["lap_number"] > 1]  # standing start
    clean = clean[~clean["is_pit_out_lap"] & ~clean["pit_in"]]
    median = clean.groupby("driver_number")["lap_duration"].transform("median")
    clean = clean[clean["lap_duration"] < 1.07 * median]  # drops safety car / slow laps
    return laps.reset_index(drop=True), clean.reset_index(drop=True)


def load_race(session_key):
    """Clean, representative laps for every driver, with compound and tyre age."""
    return load_race_full(session_key)[1]


def add_fuel_correction(clean, fuel_per_lap):
    """Remove the time gained as the car gets lighter (an ASSUMED fixed seconds-per-lap)."""
    out = clean.copy()
    out["fuel_corrected"] = out["lap_duration"] - fuel_per_lap * (out["total_laps"] - out["lap_number"])
    return out


def tyre_wear_table(laps, min_laps=5):
    """Seconds lost per lap of tyre age, for each stint (straight-line fit)."""
    rows = []
    for (driver, stint), g in laps.groupby(["name_acronym", "stint"]):
        if len(g) >= min_laps and g["tyre_age"].nunique() > 1:
            slope = np.polyfit(g["tyre_age"], g["fuel_corrected"], 1)[0]
            rows.append({
                "Driver": driver,
                "Stint": int(stint),
                "Compound": g["compound"].iloc[0],
                "Laps used": len(g),
                "Wear (s per lap)": round(float(slope), 3),
            })
    return pd.DataFrame(rows)

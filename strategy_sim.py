"""A simple race simulation, checked against what really happened.

Lap time = base pace for the compound + wear x tyre age + fuel effect (+ pit stop loss).
The numbers for base pace and wear are fitted from the driver's own clean laps.
"""
import itertools

import numpy as np
import pandas as pd


def fit_model(clean, fuel_per_lap):
    """Per compound: fuel-corrected lap time = a + w * tyre age. Needs 5+ laps of a compound."""
    params = {}
    for comp, g in clean.groupby("compound"):
        if len(g) >= 5 and g["tyre_age"].nunique() > 1:
            corrected = g["lap_duration"] - fuel_per_lap * (g["total_laps"] - g["lap_number"])
            w, a = np.polyfit(g["tyre_age"], corrected, 1)
            params[comp] = {"a": float(a), "w": float(w), "laps": int(len(g))}
    return params


def lap_time(params, compound, age, lap, total_laps, fuel_per_lap):
    p = params[compound]
    return p["a"] + p["w"] * age + fuel_per_lap * (total_laps - lap)


def actual_strategy(driver_laps):
    """The stints the driver really ran: compound, first lap, last lap, tyre age at the start."""
    out = []
    for stint_no, g in driver_laps.dropna(subset=["stint"]).groupby("stint"):
        g = g.sort_values("lap_number")
        out.append({
            "compound": g["compound"].iloc[0],
            "start": int(g["lap_number"].iloc[0]),
            "end": int(g["lap_number"].iloc[-1]),
            "age_start": float(g["tyre_age"].iloc[0]),
        })
    return sorted(out, key=lambda s: s["start"])


def estimate_pit_loss(driver_laps, params, fuel_per_lap):
    """Extra time in the in-lap plus out-lap of each stop, compared with the model's normal laps."""
    losses = []
    by_lap = driver_laps.set_index("lap_number")
    for lap in by_lap.index[by_lap["pit_in"]]:
        nxt = lap + 1
        if nxt not in by_lap.index:
            continue
        rows = [(lap, by_lap.loc[lap]), (nxt, by_lap.loc[nxt])]
        if any(pd.isna(r["lap_duration"]) or r["compound"] not in params for _, r in rows):
            continue
        actual = sum(r["lap_duration"] for _, r in rows)
        normal = sum(lap_time(params, r["compound"], r["tyre_age"], n,
                              r["total_laps"], fuel_per_lap) for n, r in rows)
        losses.append(actual - normal)
    return float(np.median(losses)) if losses else float("nan"), len(losses)


def simulate(strategy, params, total_laps, fuel_per_lap, pit_loss, lap1_time):
    """Predicted lap times for every lap, and the total race time."""
    rows = []
    for si, st in enumerate(strategy):
        for lap in range(st["start"], st["end"] + 1):
            age = st["age_start"] + (lap - st["start"])
            if lap == 1:
                t = lap1_time
            else:
                t = lap_time(params, st["compound"], age, lap, total_laps, fuel_per_lap)
                if lap == st["end"] and si < len(strategy) - 1:   # in-lap
                    t += pit_loss / 2
                if lap == st["start"] and si > 0:                 # out-lap
                    t += pit_loss / 2
            rows.append({"lap_number": lap, "compound": st["compound"], "predicted": t})
    df = pd.DataFrame(rows)
    return df, float(df["predicted"].sum())


def check_against_race(driver_laps, clean_driver, fuel_per_lap):
    """Simulate the driver's real strategy and compare with the real lap times."""
    total_laps = int(driver_laps["total_laps"].iloc[0])
    params = fit_model(clean_driver, fuel_per_lap)
    pit_loss, n_stops = estimate_pit_loss(driver_laps, params, fuel_per_lap)
    strategy = actual_strategy(driver_laps)
    lap1 = driver_laps.loc[driver_laps["lap_number"] == 1, "lap_duration"]
    lap1_time = float(lap1.iloc[0]) if len(lap1) and not pd.isna(lap1.iloc[0]) else float("nan")
    sim, total_pred = simulate(strategy, params, total_laps, fuel_per_lap, pit_loss, lap1_time)

    merged = clean_driver[["lap_number", "lap_duration"]].merge(sim, on="lap_number")
    err = merged["predicted"] - merged["lap_duration"]
    actual_total = float(driver_laps["lap_duration"].sum())
    all_laps = len(driver_laps.dropna(subset=["lap_duration"]))
    return {
        "params": params, "pit_loss": pit_loss, "stops": n_stops, "strategy": strategy,
        "laps_compared": int(len(merged)),
        "mae": float(err.abs().mean()), "bias": float(err.mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "actual_total": actual_total, "predicted_total": total_pred,
        "laps_with_time": all_laps, "total_laps": total_laps, "table": merged.assign(error=err),
    }


def leave_one_stint_out(clean_driver, fuel_per_lap):
    """Honest check: fit without one stint, then predict that stint's laps."""
    rows = []
    for stint_no, g in clean_driver.groupby("stint"):
        rest = clean_driver[clean_driver["stint"] != stint_no]
        params = fit_model(rest, fuel_per_lap)
        comp = g["compound"].iloc[0]
        if comp not in params:
            rows.append({"stint": int(stint_no), "compound": comp, "laps": len(g), "mae": np.nan})
            continue
        pred = [lap_time(params, comp, a, n, t, fuel_per_lap)
                for a, n, t in zip(g["tyre_age"], g["lap_number"], g["total_laps"])]
        rows.append({"stint": int(stint_no), "compound": comp, "laps": len(g),
                     "mae": float(np.mean(np.abs(np.array(pred) - g["lap_duration"].to_numpy())))})
    return pd.DataFrame(rows)


def what_if(strategy, params, total_laps, fuel_per_lap, pit_loss, lap1_time,
            shifts=(-6, -4, -2, 0, 2, 4, 6), min_stint=5):
    """Same compounds in the same order, with each pit stop moved earlier or later."""
    stops = [st["end"] for st in strategy[:-1]]
    results = []
    for combo in itertools.product(shifts, repeat=len(stops)):
        ends = [e + c for e, c in zip(stops, combo)]
        starts = [1] + [e + 1 for e in ends]
        finals = ends + [total_laps]
        if any(f - s + 1 < min_stint for s, f in zip(starts, finals)):
            continue
        alt = [{"compound": st["compound"], "start": s, "end": f, "age_start": st["age_start"]}
               for st, s, f in zip(strategy, starts, finals)]
        if any(a["compound"] not in params for a in alt):
            continue
        _, total = simulate(alt, params, total_laps, fuel_per_lap, pit_loss, lap1_time)
        results.append({"pit laps": ", ".join(str(e) for e in ends), "total": total})
    return pd.DataFrame(results).sort_values("total").reset_index(drop=True)

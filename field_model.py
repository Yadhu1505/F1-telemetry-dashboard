"""A race model fitted on the whole field instead of one driver.

lap time = driver pace + compound offset + wear(compound) x tyre age + trend x lap number

- driver pace: one number per driver (how fast that driver/car is on the day)
- compound offset: how much slower or faster a compound is at tyre age 0
- wear: seconds lost per lap of tyre age, separate for each compound
- trend: net change per lap as fuel burns off and the track rubbers in. Fuel and track
  evolution cannot be separated from lap times alone, so this is one combined number.
  (A negative value means laps get faster as the race goes on.)

Because 20 drivers run the same compound at different tyre ages in the same lap, the model
can tell tyre wear apart from fuel burn. That is why it needs no assumed fuel figure.
"""
import itertools

import numpy as np
import pandas as pd

MIN_COMPOUND_LAPS = 20
DRY = ["SOFT", "MEDIUM", "HARD"]   # wet-weather tyres are not modelled


def _design(df, drivers, compounds, ref):
    cols = []
    names = []
    for d in drivers:
        cols.append((df["name_acronym"] == d).to_numpy(float)); names.append(("driver", d))
    for c in compounds:
        if c != ref:
            cols.append((df["compound"] == c).to_numpy(float)); names.append(("offset", c))
    for c in compounds:
        cols.append(((df["compound"] == c) * df["tyre_age"]).to_numpy(float)); names.append(("wear", c))
    cols.append(df["lap_number"].to_numpy(float)); names.append(("trend", ""))
    return np.column_stack(cols), names


def fit_field(clean, exclude=()):
    """Fit the model on every driver except those in `exclude`."""
    df = clean.dropna(subset=["lap_duration", "compound", "tyre_age"])
    df = df[~df["name_acronym"].isin(exclude) & df["compound"].isin(DRY)]
    counts = df["compound"].value_counts()
    compounds = [c for c in counts.index if counts[c] >= MIN_COMPOUND_LAPS]
    df = df[df["compound"].isin(compounds)]
    drivers = sorted(df["name_acronym"].unique())
    ref = counts.index[0] if counts.index[0] in compounds else compounds[0]
    X, names = _design(df, drivers, compounds, ref)
    y = df["lap_duration"].to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(len(y) - np.linalg.matrix_rank(X), 1)
    sigma2 = float(resid @ resid / dof)
    se = np.sqrt(np.diag(sigma2 * np.linalg.pinv(X.T @ X)))
    m = {"driver": {}, "offset": {ref: 0.0}, "wear": {}, "wear_se": {}, "ref": ref,
         "resid_sd": float(np.sqrt(sigma2)), "n_laps": int(len(y)), "compounds": compounds}
    for (kind, key), b, s in zip(names, beta, se):
        if kind == "trend":
            m["trend"], m["trend_se"] = float(b), float(s)
        elif kind == "wear":
            m["wear"][key], m["wear_se"][key] = float(b), float(s)
        else:
            m[kind][key] = float(b)
    m["field_driver_mean"] = float(np.mean(list(m["driver"].values())))
    m["max_age"] = {c: float(df.loc[df["compound"] == c, "tyre_age"].max()) for c in compounds}
    m["laps_per_compound"] = {c: int(counts[c]) for c in compounds}
    return m


def predict_lap(m, compound, age, lap, driver_pace):
    return driver_pace + m["offset"][compound] + m["wear"][compound] * age + m["trend"] * lap


def driver_pace_from_laps(m, driver_clean):
    """One number: how much faster or slower this driver is than the model's field average,
    taken from that driver's own clean laps (everything else in the model is not from them)."""
    d = driver_clean[driver_clean["compound"].isin(m["compounds"])]
    pred = [predict_lap(m, c, a, n, 0.0) for c, a, n in zip(d["compound"], d["tyre_age"], d["lap_number"])]
    return float(np.mean(d["lap_duration"].to_numpy() - np.array(pred)))


def leave_one_driver_out(clean):
    """For each driver: fit on the other drivers, predict this one's clean laps."""
    rows = []
    for d in sorted(clean["name_acronym"].unique()):
        g = clean[(clean["name_acronym"] == d) & clean["compound"].notna() & clean["tyre_age"].notna()]
        g = g[g["lap_duration"].notna()]
        if len(g) < 20:
            continue
        m = fit_field(clean, exclude=[d])
        g = g[g["compound"].isin(m["compounds"])]
        if len(g) < 20:
            continue
        pace = driver_pace_from_laps(m, g)
        pred = np.array([predict_lap(m, c, a, n, pace) for c, a, n in
                         zip(g["compound"], g["tyre_age"], g["lap_number"])])
        err = pred - g["lap_duration"].to_numpy()
        baseline = np.abs(g["lap_duration"] - g["lap_duration"].mean()).mean()
        rows.append({"driver": d, "laps": len(g), "pace_vs_field": pace - m["field_driver_mean"],
                     "mae": float(np.abs(err).mean()), "baseline_mae": float(baseline)})
    return pd.DataFrame(rows)


def estimate_pit_loss(all_laps, m, clean):
    """Extra time of an in-lap plus out-lap compared with the model's normal laps."""
    losses = []
    for d, g in all_laps.groupby("name_acronym"):
        gc = clean[clean["name_acronym"] == d]
        gc = gc[gc["compound"].isin(m["compounds"])]
        if len(gc) < 20:
            continue
        pace = driver_pace_from_laps(m, gc)
        by_lap = g.set_index("lap_number")
        for lap in by_lap.index[by_lap["pit_in"]]:
            if lap + 1 not in by_lap.index:
                continue
            a, b = by_lap.loc[lap], by_lap.loc[lap + 1]
            if any(pd.isna(r["lap_duration"]) or r["compound"] not in m["compounds"]
                   or pd.isna(r["tyre_age"]) for r in (a, b)):
                continue
            normal = (predict_lap(m, a["compound"], a["tyre_age"], lap, pace)
                      + predict_lap(m, b["compound"], b["tyre_age"], lap + 1, pace))
            loss = a["lap_duration"] + b["lap_duration"] - normal
            if 10 < loss < 45:       # ignore stops during safety cars or with problems
                losses.append(float(loss))
    if not losses:
        return float("nan"), float("nan"), float("nan"), 0
    q = np.percentile(losses, [25, 50, 75])
    return float(q[1]), float(q[0]), float(q[2]), len(losses)


def strategy_time(m, pace, pit_loss, stints, total_laps, lap1_time):
    """stints: list of (compound, first_lap, last_lap, tyre_age_at_start). Returns total seconds."""
    total = lap1_time if np.isfinite(lap1_time) else 0.0
    for i, (c, s, e, age0) in enumerate(stints):
        first = max(s, 2)
        laps = np.arange(first, e + 1)
        ages = age0 + (laps - s)
        total += float(np.sum(pace + m["offset"][c] + m["wear"][c] * ages + m["trend"] * laps))
    return total + pit_loss * (len(stints) - 1)


def simulate_real(m, pace, pit_loss, strategy, lap1_time):
    """Lap-by-lap prediction of the real strategy (pit loss split over in-lap and out-lap)."""
    rows = []
    for i, st in enumerate(strategy):
        for lap in range(st["start"], st["end"] + 1):
            if lap == 1:
                continue
            age = st["age_start"] + (lap - st["start"])
            t = predict_lap(m, st["compound"], age, lap, pace)
            if lap == st["end"] and i < len(strategy) - 1:
                t += pit_loss / 2
            if lap == st["start"] and i > 0:
                t += pit_loss / 2
            rows.append({"lap_number": lap, "compound": st["compound"], "predicted": t})
    return pd.DataFrame(rows)


def search_strategies(m, pace, pit_loss, total_laps, lap1_time, max_stops=3,
                      step=2, min_stint=8, must_use_two_compounds=True):
    """Try every combination of compounds and pit laps (new tyres each stop).
    A stint is only allowed if it is no longer than the longest stint of that compound that
    anyone ran in this race, so the model is not asked to guess far outside its data."""
    out = []
    comps = m["compounds"]
    grid = list(range(min_stint, total_laps - min_stint + 1, step))
    for n_stops in range(1, max_stops + 1):
        for order in itertools.product(comps, repeat=n_stops + 1):
            if must_use_two_compounds and len(set(order)) < 2:
                continue
            for pits in itertools.combinations(grid, n_stops):
                starts = [1] + [p + 1 for p in pits]
                ends = list(pits) + [total_laps]
                lens = [e - s + 1 for s, e in zip(starts, ends)]
                if min(lens) < min_stint:
                    continue
                if any(L > m["max_age"][c] + 1 for L, c in zip(lens, order)):
                    continue
                stints = [(c, s, e, 0.0) for c, s, e in zip(order, starts, ends)]
                out.append({"stops": n_stops, "tyres": "-".join(c[0] for c in order),
                            "pit laps": ", ".join(map(str, pits)),
                            "total": strategy_time(m, pace, pit_loss, stints, total_laps, lap1_time),
                            "_stints": stints})
    return pd.DataFrame(out).sort_values("total").reset_index(drop=True)


def bootstrap_gap(clean, strategies, real_stints, target, total_laps, lap1_time,
                  all_laps, n=60, seed=1):
    """Resample the other drivers, refit, and recompute (strategy total - real strategy total).
    Returns, per strategy, the 5th and 95th percentile of that gap."""
    rng = np.random.default_rng(seed)
    others = [d for d in clean["name_acronym"].unique() if d != target]
    mine = clean[clean["name_acronym"] == target]
    gaps = [[] for _ in strategies]
    for _ in range(n):
        pick = rng.choice(others, size=len(others), replace=True)
        parts = []
        for i, d in enumerate(pick):
            g = clean[clean["name_acronym"] == d].copy()
            g["name_acronym"] = f"{d}_{i}"
            parts.append(g)
        boot = pd.concat(parts, ignore_index=True)
        try:
            m = fit_field(boot)
            pace = driver_pace_from_laps(m, mine[mine["compound"].isin(m["compounds"])])
            pl = estimate_pit_loss(all_laps, m, clean)[0]
            if not np.isfinite(pl):
                continue
            real_t = strategy_time(m, pace, pl, real_stints, total_laps, lap1_time)
            for k, st in enumerate(strategies):
                if any(c not in m["compounds"] for c, *_ in st):
                    continue
                gaps[k].append(strategy_time(m, pace, pl, st, total_laps, lap1_time) - real_t)
        except Exception:
            continue
    return [(np.percentile(g, 5), np.percentile(g, 95)) if len(g) >= 10 else (np.nan, np.nan)
            for g in gaps]

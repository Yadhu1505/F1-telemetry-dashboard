"""Stage 5: fit the model on the whole field, then test it on a driver it has not seen."""
import numpy as np

import field_model as fm
import openf1_data as f1
import strategy_sim as sim

YEAR = 2024
COUNTRY = "Bahrain"
DRIVER = "VER"      # the driver we simulate and check

races = f1.list_races(YEAR)
row = races[races["label"].str.startswith(COUNTRY)].iloc[0]
all_laps, clean = f1.load_race_full(int(row["session_key"]))
total_laps = int(all_laps["total_laps"].iloc[0])

print(f"\n{row['label']} {YEAR}: {clean['name_acronym'].nunique()} drivers, {len(clean)} clean laps")

# 1. the model fitted on the whole field -------------------------------------------------
m = fm.fit_field(clean)
print("\n1. Field model (all drivers). Wear is seconds lost per lap of tyre age, with its uncertainty:")
for c in m["compounds"]:
    print(f"   {c:<7} wear {m['wear'][c]:+.3f} +/- {1.96 * m['wear_se'][c]:.3f} s/lap"
          f"   offset vs {m['ref']} {m['offset'][c]:+.2f} s   ({m['laps_per_compound'][c]} laps,"
          f" longest stint {m['max_age'][c]:.0f})")
print(f"   trend {m['trend']:+.4f} +/- {1.96 * m['trend_se']:.4f} s per lap"
      "  (fuel burn + track evolution together; the earlier assumption was -0.030 for fuel alone)")
print(f"   typical lap-to-lap scatter the model cannot explain: {m['resid_sd']:.2f} s")

# 2. leave one driver out ------------------------------------------------------------------
print("\n2. Each driver predicted by a model that never saw him (only his overall pace is taken"
      "\n   from his own laps). 'baseline' = just guessing his average lap time every lap:")
lodo = fm.leave_one_driver_out(clean)
print(lodo.round(3).to_string(index=False))
print(f"   average error {lodo['mae'].mean():.3f} s  against baseline {lodo['baseline_mae'].mean():.3f} s")

# 3. the chosen driver, lap by lap ---------------------------------------------------------
mine_all = all_laps[all_laps["name_acronym"] == DRIVER].sort_values("lap_number")
mine_clean = clean[clean["name_acronym"] == DRIVER]
m_ex = fm.fit_field(clean, exclude=[DRIVER])
pace = fm.driver_pace_from_laps(m_ex, mine_clean[mine_clean["compound"].isin(m_ex["compounds"])])
pit_loss, q1, q3, n_stops = fm.estimate_pit_loss(all_laps, m, clean)
strategy = sim.actual_strategy(mine_all)
lap1 = mine_all.loc[mine_all["lap_number"] == 1, "lap_duration"].iloc[0]
pred = fm.simulate_real(m_ex, pace, pit_loss, strategy, lap1)
merged = mine_clean[["lap_number", "lap_duration"]].merge(pred, on="lap_number")
err = merged["predicted"] - merged["lap_duration"]
print(f"\n3. {DRIVER}'s real race simulated with a model that never saw {DRIVER}:")
for st in strategy:
    print(f"   {st['compound']:<7} laps {st['start']}-{st['end']}")
print(f"   pit stop loss across the field: {pit_loss:.1f} s (middle half {q1:.1f}-{q3:.1f} s, {n_stops} stops)")
print(f"   {len(merged)} clean laps: average error {err.abs().mean():.3f} s, bias {err.mean():+.3f} s, "
      f"rmse {np.sqrt((err ** 2).mean()):.3f} s")

# 4. strategy search, with uncertainty -----------------------------------------------------
print("\n4. Strategy search (new tyres at every stop; stint lengths limited to what was seen in this race)")
real = [(s["compound"], s["start"], s["end"], s["age_start"]) for s in strategy]
real_t = fm.strategy_time(m_ex, pace, pit_loss, real, total_laps, lap1)
res = fm.search_strategies(m_ex, pace, pit_loss, total_laps, lap1)
print(f"   {len(res)} strategies tried. Real strategy simulated: {real_t:.1f} s")
top = res.head(6)
print("   Gaps are (strategy - real strategy); 90% range comes from refitting on resampled drivers:")
ranges = fm.bootstrap_gap(clean, [s for s in top["_stints"]], real, DRIVER, total_laps, lap1, all_laps)
for (_, r), (lo, hi) in zip(top.iterrows(), ranges):
    print(f"   {r['stops']} stop  {r['tyres']:<8} pit laps {r['pit laps']:<10} "
          f"gap {r['total'] - real_t:+6.1f} s   90% range {lo:+.1f} to {hi:+.1f} s")
print("\nIf a 90% range includes zero, the model cannot say that strategy beats the real one."
      "\nTraffic, safety cars, weather and mistakes are not modelled.")

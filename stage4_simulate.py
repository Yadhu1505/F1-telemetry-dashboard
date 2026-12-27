"""Stage 4: simulate a driver's real race and check the simulation against what happened."""
import openf1_data as f1
import strategy_sim as sim

YEAR = 2024
COUNTRY = "Bahrain"
DRIVER = "VER"
FUEL_PER_LAP = 0.03   # ASSUMPTION: seconds gained per lap as fuel burns off

races = f1.list_races(YEAR)
row = races[races["label"].str.startswith(COUNTRY)].iloc[0]
all_laps, clean = f1.load_race_full(int(row["session_key"]))

mine_all = all_laps[all_laps["name_acronym"] == DRIVER].sort_values("lap_number")
mine_clean = clean[clean["name_acronym"] == DRIVER]

r = sim.check_against_race(mine_all, mine_clean, FUEL_PER_LAP)

print(f"\n{DRIVER} at {row['label']} {YEAR}  (fuel effect {FUEL_PER_LAP} s/lap)")
print("\nModel fitted from this driver's clean laps (a = pace at tyre age 0, w = wear s/lap):")
for comp, p in r["params"].items():
    print(f"  {comp:<7} a={p['a']:.3f}  w={p['w']:+.3f}  ({p['laps']} laps)")
print(f"\nPit stop loss: {r['pit_loss']:.1f} s (median of {r['stops']} stops)")
print("\nReal strategy:")
for st in r["strategy"]:
    print(f"  {st['compound']:<7} laps {st['start']}-{st['end']}  (tyres {st['age_start']:.0f} laps old at start)")

print(f"\nLap by lap, {r['laps_compared']} clean laps (predicted - actual):")
print(f"  average error  {r['mae']:.3f} s   bias {r['bias']:+.3f} s   rmse {r['rmse']:.3f} s")
print(f"\nTotal race time:  actual {r['actual_total']:.1f} s   simulated {r['predicted_total']:.1f} s"
      f"   difference {r['predicted_total'] - r['actual_total']:+.1f} s")
print("  The model was fitted on these same laps, so the total will be close almost by")
print("  construction. The honest checks are the lap-by-lap error and the leave-one-stint-out test.")
if r["laps_with_time"] != r["total_laps"]:
    print(f"  (note: only {r['laps_with_time']} of {r['total_laps']} laps have a time)")

print("\nCheck on laps the model did not see (leave one stint out):")
print(sim.leave_one_stint_out(mine_clean, FUEL_PER_LAP).to_string(index=False))

lap1 = mine_all.loc[mine_all["lap_number"] == 1, "lap_duration"].iloc[0]
best = sim.what_if(r["strategy"], r["params"], r["total_laps"], FUEL_PER_LAP, r["pit_loss"], lap1)
actual_sim_total = r["predicted_total"]
print("\nWhat if the pit stops were on different laps? (same tyres, same order)")
print(f"  real stops simulated: {actual_sim_total:.1f} s")
print(best.head(5).to_string(index=False))
print("\nThe simulation leaves out traffic, safety cars, weather and mistakes, so treat the")
print("what-if results as a comparison between strategies, not a forecast.")

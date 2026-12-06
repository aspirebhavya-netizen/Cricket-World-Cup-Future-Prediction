
import pandas as pd
from pathlib import Path

folder = Path("cleaned_data")

batting = pd.read_csv(folder / "batting_cleaned.csv")
bowling = pd.read_csv(folder / "bowling_cleaned.csv")
results = pd.read_csv(folder / "match_results_cleaned.csv")

def match_keys(data):
    return set(
        zip(
            data["Year"],
            data["Match Number"].astype(str).str.strip().str.lower()
        )
    )

b_keys = match_keys(batting)
w_keys = match_keys(bowling)
r_keys = match_keys(results)

print("\n========== MATCH VALIDATION ==========")

print("Batting matches:", len(b_keys))
print("Bowling matches:", len(w_keys))
print("Result matches:", len(r_keys))

print("\nMissing from bowling:", len(b_keys - w_keys))
print("Missing from batting:", len(w_keys - b_keys))
print("Missing from results:", len((b_keys | w_keys) - r_keys))
print("Extra in results:", len(r_keys - (b_keys | w_keys)))

print("\n========== TEAM NAME VALIDATION ==========")

print("\nBatting teams:")
print(sorted(batting["Batting team"].dropna().unique()))

print("\nBowling teams:")
print(sorted(bowling["Bowling Team"].dropna().unique()))

print("\nResult teams:")
teams = set(results["Team 1"].dropna())
teams.update(results["Team 2"].dropna())
print(sorted(teams))

print("\n========== WINNER VALUES ==========")
print(sorted(results["Winner"].dropna().unique()))

print("\nVALIDATION FINISHED")

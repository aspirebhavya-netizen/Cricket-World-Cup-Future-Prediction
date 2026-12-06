
import pandas as pd
from pathlib import Path

# Project folder
BASE = Path(__file__).resolve().parent
DATA = BASE / "cleaned_data"

# Load cleaned datasets
batting = pd.read_csv(DATA / "batting_cleaned.csv")
bowling = pd.read_csv(DATA / "bowling_cleaned.csv")
results = pd.read_csv(DATA / "match_results_cleaned.csv")

# Create a common match identifier
def clean_match_number(data):
    data["Match Number"] = (
        data["Match Number"]
        .astype(str)
        .str.strip()
        .str.lower()
    )
    return data

batting = clean_match_number(batting)
bowling = clean_match_number(bowling)
results = clean_match_number(results)

keys = ["Year", "Match Number"]

# ----------------------------------
# 1. PREPARE BATTING STATISTICS
# ----------------------------------

batting_stats = (
    batting.groupby(keys + ["Batting team"], as_index=False)
    .agg(
        Batting_Runs=("Total Runs", "sum"),
        Batting_Balls=("Balls Played", "sum"),
        Batting_Fours=("Fours", "sum"),
        Batting_Sixes=("Sixes", "sum")
    )
)

# ----------------------------------
# 2. PREPARE BOWLING STATISTICS
# ----------------------------------

bowling_stats = (
    bowling.groupby(keys + ["Bowling Team"], as_index=False)
    .agg(
        Bowling_Runs=("Runs", "sum"),
        Bowling_Wickets=("Wickets", "sum"),
        Bowling_Overs=("Overs", "sum")
    )
)

# ----------------------------------
# 3. CONNECT TEAM 1 STATISTICS
# ----------------------------------

team1 = results[keys + ["Team 1"]].merge(
    batting_stats,
    left_on=keys + ["Team 1"],
    right_on=keys + ["Batting team"],
    how="left"
)

team1 = team1.merge(
    bowling_stats,
    left_on=keys + ["Team 1"],
    right_on=keys + ["Bowling Team"],
    how="left"
)

team1 = team1.drop(columns=["Batting team", "Bowling Team"])

team1 = team1.rename(columns={
    "Batting_Runs": "Team1_Batting_Runs",
    "Batting_Balls": "Team1_Batting_Balls",
    "Batting_Fours": "Team1_Batting_Fours",
    "Batting_Sixes": "Team1_Batting_Sixes",
    "Bowling_Runs": "Team1_Bowling_Runs",
    "Bowling_Wickets": "Team1_Bowling_Wickets",
    "Bowling_Overs": "Team1_Bowling_Overs"
})

# ----------------------------------
# 4. CONNECT TEAM 2 STATISTICS
# ----------------------------------

team2 = results[keys + ["Team 2"]].merge(
    batting_stats,
    left_on=keys + ["Team 2"],
    right_on=keys + ["Batting team"],
    how="left"
)

team2 = team2.merge(
    bowling_stats,
    left_on=keys + ["Team 2"],
    right_on=keys + ["Bowling Team"],
    how="left"
)

team2 = team2.drop(columns=["Batting team", "Bowling Team"])

team2 = team2.rename(columns={
    "Batting_Runs": "Team2_Batting_Runs",
    "Batting_Balls": "Team2_Batting_Balls",
    "Batting_Fours": "Team2_Batting_Fours",
    "Batting_Sixes": "Team2_Batting_Sixes",
    "Bowling_Runs": "Team2_Bowling_Runs",
    "Bowling_Wickets": "Team2_Bowling_Wickets",
    "Bowling_Overs": "Team2_Bowling_Overs"
})

# ----------------------------------
# 5. COMBINE EVERYTHING
# ----------------------------------

final_data = results.merge(
    team1,
    on=keys + ["Team 1"],
    how="left"
)

final_data = final_data.merge(
    team2,
    on=keys + ["Team 2"],
    how="left"
)

# Save the prepared dataset
OUTPUT = BASE / "prepared_match_data.csv"
final_data.to_csv(OUTPUT, index=False)

print("\n========== MATCH DATA PREPARATION ==========")
print("Total matches:", len(final_data))
print("Total columns:", len(final_data.columns))
print("\nFirst 5 rows:")
print(final_data.head())

print("\nMissing values:")
print(final_data.isnull().sum())

print("\nSaved successfully:", OUTPUT)

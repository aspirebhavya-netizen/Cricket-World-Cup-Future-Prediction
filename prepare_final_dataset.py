
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent

# Load prepared match dataset
data = pd.read_csv(BASE / "prepared_match_data.csv")

print("\n========== FINAL DATASET PREPARATION ==========")

# Convert dates
data["Date"] = pd.to_datetime(
    data["Date"],
    format="mixed",
    dayfirst=True,
    errors="coerce"
)

if data["Date"].isna().any():
    print("ERROR: Some match dates could not be read.")
    print(data[data["Date"].isna()][["Year", "Match Number"]])
    raise SystemExit("Please check the date values.")

# Sort matches chronologically
data = data.sort_values(
    ["Date", "Year", "Match Number"]
).reset_index(drop=True)

# Columns that contain each team's match statistics
stat_columns = {
    "Team1": {
        "runs": "Team1_Batting_Runs",
        "conceded": "Team1_Bowling_Runs",
        "wickets": "Team1_Bowling_Wickets",
        "balls": "Team1_Batting_Balls",
        "fours": "Team1_Batting_Fours",
        "sixes": "Team1_Batting_Sixes"
    },
    "Team2": {
        "runs": "Team2_Batting_Runs",
        "conceded": "Team2_Bowling_Runs",
        "wickets": "Team2_Bowling_Wickets",
        "balls": "Team2_Batting_Balls",
        "fours": "Team2_Batting_Fours",
        "sixes": "Team2_Batting_Sixes"
    }
}

# Store historical performance for each team
history = {}

def get_team_history(team):
    if team not in history:
        history[team] = {
            "matches": 0,
            "runs": [],
            "conceded": [],
            "wickets": [],
            "balls": [],
            "fours": [],
            "sixes": []
        }
    return history[team]

def average(values):
    return sum(values) / len(values) if values else 0

prepared_rows = []
excluded_rows = []

# Process matches one by one
for _, match in data.iterrows():

    team1 = str(match["Team 1"]).strip()
    team2 = str(match["Team 2"]).strip()

    h1 = get_team_history(team1)
    h2 = get_team_history(team2)

    # Build features using previous matches only
    row = {
        "Year": match["Year"],
        "Date": match["Date"],
        "Match Number": match["Match Number"],
        "Team 1": team1,
        "Team 2": team2,

        "Team1_Previous_Matches": h1["matches"],
        "Team1_Previous_Avg_Runs": average(h1["runs"]),
        "Team1_Previous_Avg_Runs_Conceded": average(h1["conceded"]),
        "Team1_Previous_Avg_Wickets": average(h1["wickets"]),
        "Team1_Previous_Avg_Balls": average(h1["balls"]),
        "Team1_Previous_Avg_Fours": average(h1["fours"]),
        "Team1_Previous_Avg_Sixes": average(h1["sixes"]),

        "Team2_Previous_Matches": h2["matches"],
        "Team2_Previous_Avg_Runs": average(h2["runs"]),
        "Team2_Previous_Avg_Runs_Conceded": average(h2["conceded"]),
        "Team2_Previous_Avg_Wickets": average(h2["wickets"]),
        "Team2_Previous_Avg_Balls": average(h2["balls"]),
        "Team2_Previous_Avg_Fours": average(h2["fours"]),
        "Team2_Previous_Avg_Sixes": average(h2["sixes"])
    }

    winner = str(match["Winner"]).strip()

    # Keep only matches with a clearly identified winning team
    if winner == team1:
        row["Winner"] = winner
        row["Team1_Won"] = 1
        prepared_rows.append(row)

    elif winner == team2:
        row["Winner"] = winner
        row["Team1_Won"] = 0
        prepared_rows.append(row)

    else:
        excluded_rows.append({
            "Year": match["Year"],
            "Match Number": match["Match Number"],
            "Team 1": team1,
            "Team 2": team2,
            "Winner": winner
        })

    # Update history AFTER creating this match's features.
    # This prevents current-match information from leaking into prediction.
    for team, prefix in [(team1, "Team1"), (team2, "Team2")]:

        h = get_team_history(team)
        columns = stat_columns[prefix]

        for stat, column in columns.items():
            value = pd.to_numeric(
                pd.Series([match[column]]),
                errors="coerce"
            ).iloc[0]

            if pd.notna(value):
                h[stat].append(float(value))

        h["matches"] += 1

# Create output dataframes
final_data = pd.DataFrame(prepared_rows)
excluded_data = pd.DataFrame(excluded_rows)

# Save outputs
final_data.to_csv(
    BASE / "pre_match_training_data.csv",
    index=False
)

excluded_data.to_csv(
    BASE / "excluded_tied_matches.csv",
    index=False
)

# Save matches with missing batting statistics for review
missing_batting = data[
    data["Team1_Batting_Runs"].isna()
    | data["Team2_Batting_Runs"].isna()
]

missing_batting.to_csv(
    BASE / "missing_batting_records.csv",
    index=False
)

# Display results
print("\nOriginal matches:", len(data))
print("Training matches:", len(final_data))
print("Excluded tied/unclear matches:", len(excluded_data))
print("Matches with missing batting data:", len(missing_batting))

print("\nTraining dataset shape:", final_data.shape)

print("\nFirst 5 training records:")
print(final_data.head().to_string(index=False))

print("\nMissing values in training dataset:")
print(final_data.isnull().sum().to_string())

print("\n========== FILES SAVED ==========")
print("1. pre_match_training_data.csv")
print("2. excluded_tied_matches.csv")
print("3. missing_batting_records.csv")

print("\nFINAL DATASET PREPARATION COMPLETED!")

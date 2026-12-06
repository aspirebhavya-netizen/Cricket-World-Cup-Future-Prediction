
import pandas as pd
import joblib
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "random_forest.pkl"
DATA_PATH = BASE_DIR / "pre_match_training_data.csv"

# Load model and dataset
model = joblib.load(MODEL_PATH)
data = pd.read_csv(DATA_PATH)

data["Date"] = pd.to_datetime(data["Date"])
data = data.sort_values("Date")

# Get available teams
teams = sorted(
    set(data["Team 1"].dropna()) |
    set(data["Team 2"].dropna())
)

# Historical feature names
STAT_NAMES = [
    "Previous_Matches",
    "Previous_Avg_Runs",
    "Previous_Avg_Runs_Conceded",
    "Previous_Avg_Wickets",
    "Previous_Avg_Balls",
    "Previous_Avg_Fours",
    "Previous_Avg_Sixes"
]


def get_team_features(team):

    matches = data[
        (data["Team 1"] == team) |
        (data["Team 2"] == team)
    ].sort_values("Date")

    if matches.empty:
        raise ValueError(f"No historical data found for {team}")

    latest = matches.iloc[-1]

    if latest["Team 1"] == team:
        prefix = "Team1"
    else:
        prefix = "Team2"

    # Store statistics without an extra prefix
    features = {}

    for stat in STAT_NAMES:
        column = f"{prefix}_{stat}"
        features[stat] = latest[column]

    return features


print("\n========== WORLD CUP WINNER PREDICTION ==========")

print("\nAvailable Teams:")

for number, team in enumerate(teams, start=1):
    print(f"{number}. {team}")

team1 = input("\nEnter Team 1 name: ").strip()
team2 = input("Enter Team 2 name: ").strip()

if team1 not in teams or team2 not in teams:

    print("\nInvalid team name. Please enter an exact name from the list.")

elif team1 == team2:

    print("\nPlease select two different teams.")

else:

    # Get historical statistics
    stats1 = get_team_features(team1)
    stats2 = get_team_features(team2)

    # Prepare prediction input
    prediction_input = {
        "Year": 2027,
        "Team 1": team1,
        "Team 2": team2
    }

    # Add Team 1 statistics
    for key, value in stats1.items():
        prediction_input[f"Team1_{key}"] = value

    # Add Team 2 statistics
    for key, value in stats2.items():
        prediction_input[f"Team2_{key}"] = value

    input_df = pd.DataFrame([prediction_input])

    # Use exactly the features expected by the model
    input_df = input_df[model.feature_names_in_]

    # Make prediction
    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]

    if prediction == 1:
        winner = team1
    else:
        winner = team2

    print("\n========== PREDICTION RESULT ==========")

    print(f"\nTeam 1: {team1}")
    print(f"Team 2: {team2}")

    print(f"\nPredicted Winner: {winner}")

    print("\nPrediction Probabilities:")
    print(f"{team2}: {probabilities[0] * 100:.2f}%")
    print(f"{team1}: {probabilities[1] * 100:.2f}%")

    print("\nNote: This is an experimental ML prediction.")
    print("It does not guarantee the actual match result.")

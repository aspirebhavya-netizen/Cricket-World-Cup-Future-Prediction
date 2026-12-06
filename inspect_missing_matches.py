
import pandas as pd

data = pd.read_csv("prepared_match_data.csv")

print("\n========== MATCHES WITH MISSING BATTING DATA ==========")

missing = data[
    data["Team1_Batting_Runs"].isna()
    | data["Team2_Batting_Runs"].isna()
]

for _, row in missing.iterrows():
    print("\nYear:", row["Year"])
    print("Match:", row["Match Number"])
    print("Team 1:", row["Team 1"])
    print("Team 2:", row["Team 2"])
    print("Winner:", row["Winner"])
    print("Team 1 batting runs:", row["Team1_Batting_Runs"])
    print("Team 2 batting runs:", row["Team2_Batting_Runs"])

print("\nTotal matches with missing batting data:", len(missing))



import pandas as pd
from pathlib import Path

# Project folder
BASE = Path(__file__).resolve().parent

# Standard team names
TEAM_FIXES = {
    "West Indiaies": "West Indies",
    "Wist Indiaies": "West Indies",
    "Ireland land": "Ireland",
    "Australia tralia": "Australia",
    "Australiatralia": "Australia",
    "Netherland": "Netherlands",
    "Pakistanistan": "Pakistan",
    "Srilanka": "Sri Lanka",
    "Zimbabwe babwe": "Zimbabwe"
}

def clean_team(value):
    if pd.isna(value):
        return value

    value = str(value).strip()
    return TEAM_FIXES.get(value, value)


# 1. Clean batting dataset
batting = pd.read_csv(
    BASE / "Complete_Batting_Data_2007_To_2023.csv"
)

batting["Batting team"] = batting["Batting team"].apply(clean_team)

batting["Match Number"] = (
    batting["Match Number"]
    .str.replace(" (D/N)", "", regex=False)
    .str.strip()
)

# 2. Clean bowling dataset
bowling = pd.read_csv(
    BASE / "Complete_Bowling_Data_2007_To_2023.csv"
)

bowling["Bowling Team"] = bowling["Bowling Team"].apply(clean_team)

bowling["Match Number"] = bowling["Match Number"].str.strip()

# 3. Clean yearly match summaries
files = [
    "World_Cup_2007/World_Cup_Match_Summary_2007.csv",
    "World_Cup_2011/Csv files/World_Cup_Match_Summary_2011.csv",
    "World_Cup_2015/World_Cup_Match_Summary_2015.csv",
    "World_Cup_2019/world_cup_Match_Summary_2019.csv",
    "World_Cup_2023/World_Cup_Match_Summary_2023.csv"
]

summaries = []

for file in files:
    data = pd.read_csv(BASE / file)

    # Extract World Cup year from filename
    year = int(file.split("_")[-1].replace(".csv", ""))
    data["Year"] = year

    # Standardize winner column
    winner_col = next(
        col for col in data.columns
        if "winner" in col.lower() or "nner" in col.lower()
    )

    data = data.rename(columns={winner_col: "Winner"})

    # Clean team names
    for col in ["Team 1", "Team 2", "Winner"]:
        data[col] = data[col].apply(clean_team)

    # Clean match identifiers
    data["Match Number"] = (
        data["Match Number"]
        .astype(str)
        .str.replace(" (D/N)", "", regex=False)
        .str.strip()
    )

    summaries.append(data)

# Combine all five World Cup summaries
results = pd.concat(summaries, ignore_index=True)

# Create output folder
output = BASE / "cleaned_data"
output.mkdir(exist_ok=True)

# Save cleaned datasets
batting.to_csv(output / "batting_cleaned.csv", index=False)
bowling.to_csv(output / "bowling_cleaned.csv", index=False)
results.to_csv(output / "match_results_cleaned.csv", index=False)

print("CLEANING COMPLETED")
print("Batting records:", len(batting))
print("Bowling records:", len(bowling))
print("Match results:", len(results))
print("Output folder:", output)
print("Files saved successfully!")

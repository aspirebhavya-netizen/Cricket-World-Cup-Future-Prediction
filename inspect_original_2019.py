
import pandas as pd

file = "World_Cup_2019/World_Cup_Batting_2019.csv"

data = pd.read_csv(file)

print("\n========== ORIGINAL 2019 BATTING FILE ==========")

print("Total records:", len(data))
print("\nColumn names:")
print(data.columns.tolist())

# Display all batting team names
team_column = next(
    col for col in data.columns
    if col.strip().lower() == "batting team"
)

data[team_column] = data[team_column].astype(str).str.strip()

print("\nAll teams:")
print(sorted(data[team_column].unique()))

# Find South Africa records
sa = data[
    data[team_column].str.lower() == "south africa"
]

print("\nSouth Africa records:", len(sa))

print("\nSouth Africa batting data:")
print(sa.to_string(index=False))

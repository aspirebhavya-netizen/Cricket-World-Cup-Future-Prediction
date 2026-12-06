
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

# -----------------------------------------
# 1. PROJECT PATHS
# -----------------------------------------

BASE = Path(__file__).resolve().parent

DATA_FILE = BASE / "pre_match_training_data.csv"

MODEL_DIR = BASE / "models"
OUTPUT_DIR = BASE / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# -----------------------------------------
# 2. LOAD DATASET
# -----------------------------------------

data = pd.read_csv(DATA_FILE)

data["Date"] = pd.to_datetime(data["Date"])

data = data.sort_values("Date").reset_index(drop=True)

print("\n========== WORLD CUP WINNER PREDICTION ==========")

print("Total matches:", len(data))

# -----------------------------------------
# 3. SELECT INPUT FEATURES
# -----------------------------------------

numeric_features = [
    "Year",

    "Team1_Previous_Matches",
    "Team1_Previous_Avg_Runs",
    "Team1_Previous_Avg_Runs_Conceded",
    "Team1_Previous_Avg_Wickets",
    "Team1_Previous_Avg_Balls",
    "Team1_Previous_Avg_Fours",
    "Team1_Previous_Avg_Sixes",

    "Team2_Previous_Matches",
    "Team2_Previous_Avg_Runs",
    "Team2_Previous_Avg_Runs_Conceded",
    "Team2_Previous_Avg_Wickets",
    "Team2_Previous_Avg_Balls",
    "Team2_Previous_Avg_Fours",
    "Team2_Previous_Avg_Sixes"
]

categorical_features = [
    "Team 1",
    "Team 2"
]

feature_columns = numeric_features + categorical_features

X = data[feature_columns]
y = data["Team1_Won"].astype(int)

# -----------------------------------------
# 4. CHRONOLOGICAL TRAIN-TEST SPLIT
# -----------------------------------------

unique_dates = sorted(data["Date"].unique())

split_position = int(len(unique_dates) * 0.80)

if split_position <= 0 or split_position >= len(unique_dates):
    raise ValueError("Not enough dates for train-test splitting.")

split_date = unique_dates[split_position]

train_mask = data["Date"] < split_date
test_mask = data["Date"] >= split_date

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

if y_train.nunique() < 2:
    raise ValueError("Training data contains only one outcome class.")

print("\n========== DATA SPLIT ==========")

print("Training matches:", len(X_train))
print("Testing matches:", len(X_test))
print("Testing starts from:", pd.Timestamp(split_date).date())

# -----------------------------------------
# 5. PREPROCESSING
# -----------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            StandardScaler(),
            numeric_features
        ),
        (
            "teams",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

# -----------------------------------------
# 6. CREATE MACHINE LEARNING MODELS
# -----------------------------------------

models = {
    "Dummy Classifier": DummyClassifier(
        strategy="most_frequent"
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42
    )
}

trained_models = {}
results = []

# -----------------------------------------
# 7. TRAIN AND EVALUATE MODELS
# -----------------------------------------

for name, algorithm in models.items():

    print("\n====================================")
    print("TRAINING:", name)
    print("====================================")

    pipeline = Pipeline(
        steps=[
            ("preprocessing", preprocessor),
            ("model", algorithm)
        ]
    )

    # Exact model training step
    pipeline.fit(X_train, y_train)

    # Predict test match outcomes
    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    macro_f1 = f1_score(
        y_test,
        predictions,
        labels=[0, 1],
        average="macro",
        zero_division=0
    )

    balanced_acc = balanced_accuracy_score(
        y_test,
        predictions
    )

    print("Accuracy:", round(accuracy, 4))
    print("Macro F1 Score:", round(macro_f1, 4))
    print("Balanced Accuracy:", round(balanced_acc, 4))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Team 2 Wins", "Team 1 Wins"],
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    trained_models[name] = pipeline

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Macro_F1": macro_f1,
        "Balanced_Accuracy": balanced_acc
    })

    # Save each trained model
    filename = name.lower().replace(" ", "_") + ".pkl"

    joblib.dump(
        pipeline,
        MODEL_DIR / filename
    )

# -----------------------------------------
# 8. SAVE MODEL COMPARISON
# -----------------------------------------

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    "Macro_F1",
    ascending=False
)

comparison.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

print("\n========== MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

print("\n========== SAVED FILES ==========")

print("Models folder:", MODEL_DIR)
print("Comparison file:", OUTPUT_DIR / "model_comparison.csv")

print("\nMODEL TRAINING COMPLETED!")

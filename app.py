
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "random_forest.pkl"
DATA_PATH = BASE_DIR / "pre_match_training_data.csv"
COMPARISON_PATH = BASE_DIR / "outputs" / "model_comparison.csv"


# ==========================================
# 2. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="World Cup Predictor",
    page_icon="🏏",
    layout="wide"
)


# ==========================================
# 3. LOAD MODEL AND DATA
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date")


@st.cache_data
def load_comparison():
    if COMPARISON_PATH.exists():
        return pd.read_csv(COMPARISON_PATH)
    return pd.DataFrame()


model = load_model()
data = load_data()
comparison = load_comparison()


# ==========================================
# 4. GET AVAILABLE TEAMS
# ==========================================

teams = sorted(
    set(data["Team 1"].dropna()) |
    set(data["Team 2"].dropna())
)


# ==========================================
# 5. GET TEAM HISTORICAL STATISTICS
# ==========================================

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

    features = {}

    for stat in STAT_NAMES:
        column = f"{prefix}_{stat}"
        features[stat] = latest[column]

    return features


# ==========================================
# 6. DASHBOARD HEADER
# ==========================================

st.title("🏏 ICC Men's Cricket World Cup Predictor")

st.markdown(
    "### Predict match winners using Machine Learning"
)

st.caption(
    "Historical World Cup data | 2007–2023 | Random Forest Model"
)

st.divider()


# ==========================================
# 7. PROJECT OVERVIEW
# ==========================================

st.subheader("📊 Project Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Historical Matches", "236")

with col2:
    st.metric("Best Model", "Random Forest")

with col3:
    st.metric("Test Accuracy", "76.74%")


st.divider()


# ==========================================
# 8. TEAM SELECTION
# ==========================================

st.subheader("⚔️ Predict a Match Winner")

st.write("Select two teams to predict the possible match winner.")

col1, col2 = st.columns(2)

with col1:
    team1 = st.selectbox(
        "Select Team 1",
        teams,
        index=teams.index("India") if "India" in teams else 0
    )

with col2:
    default_team2 = teams.index("Australia") if "Australia" in teams else 1

    team2 = st.selectbox(
        "Select Team 2",
        teams,
        index=default_team2
    )


# ==========================================
# 9. PREDICTION BUTTON
# ==========================================

if st.button("🏆 Predict Winner", use_container_width=True):

    if team1 == team2:

        st.error("Please select two different teams.")

    else:

        try:

            # Get historical statistics
            stats1 = get_team_features(team1)
            stats2 = get_team_features(team2)

            # Prepare model input
            prediction_input = {
                "Year": 2027,
                "Team 1": team1,
                "Team 2": team2
            }

            for key, value in stats1.items():
                prediction_input[f"Team1_{key}"] = value

            for key, value in stats2.items():
                prediction_input[f"Team2_{key}"] = value

            input_df = pd.DataFrame([prediction_input])

            # Match the model's expected feature order
            input_df = input_df[model.feature_names_in_]

            # Predict
            prediction = model.predict(input_df)[0]
            probabilities = model.predict_proba(input_df)[0]

            # Get class probabilities
            probability_map = dict(
                zip(model.classes_, probabilities)
            )

            team1_probability = probability_map[1] * 100
            team2_probability = probability_map[0] * 100

            winner = team1 if prediction == 1 else team2

            # Display results
            st.divider()
            st.subheader("🏆 Match Prediction")

            st.success(f"Predicted Winner: {winner}")

            result_col1, result_col2 = st.columns(2)

            with result_col1:
                st.metric(
                    team1,
                    f"{team1_probability:.2f}%"
                )

            with result_col2:
                st.metric(
                    team2,
                    f"{team2_probability:.2f}%"
                )

            # Probability chart
            probability_chart = pd.DataFrame({
                "Team": [team1, team2],
                "Win Probability (%)": [
                    team1_probability,
                    team2_probability
                ]
            })

            st.bar_chart(
                probability_chart.set_index("Team")
            )

            st.caption(
                "These probabilities are model estimates, "
                "not guarantees of the actual match result."
            )

        except Exception as error:
            st.error(f"Prediction error: {error}")


st.divider()


# ==========================================
# 10. MODEL COMPARISON
# ==========================================

st.subheader("📈 Machine Learning Model Performance")

if not comparison.empty:

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    if "Model" in comparison.columns and "Accuracy" in comparison.columns:

        chart_data = comparison.set_index("Model")[["Accuracy"]]

        st.bar_chart(chart_data)

else:

    st.info("Model comparison file is not available yet.")


# ==========================================
# 11. PROJECT INFORMATION
# ==========================================

st.divider()

st.subheader("ℹ️ About This Project")

st.write(
    """
    This project uses historical ICC Men's Cricket World Cup data
    from 2007 to 2023 to predict the possible winner of a match.

    Machine learning algorithms used:

    - Dummy Classifier
    - Logistic Regression
    - Random Forest

    Random Forest achieved the highest test accuracy among
    the three models in our current experiment.
    """
)

st.warning(
    "This is an experimental academic project. "
    "Predictions use historical statistics and do not consider "
    "live player form, injuries, toss, venue conditions or weather."
)

st.caption("ICC Men's Cricket World Cup | Data-Driven Insights and Trends")

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

TARGET = "Delay_Minutes"
CATEGORICAL = ["Station_Code", "Train_Priority", "Weather_Condition",
               "Time_of_Day", "Day_of_Week", "Network_Congestion"]
FEATURES = CATEGORICAL + ["Active_Incident"]

st.set_page_config(page_title="Train Delay Predictor", page_icon="🚆", layout="wide")


@st.cache_data
def load_data(file):
    return pd.read_csv(file)


@st.cache_resource
def train_model(data):
    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES], data[TARGET], test_size=0.2, random_state=42)
    model = Pipeline([
        ("encode", ColumnTransformer(
            [("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
            remainder="passthrough")),
        ("forest", RandomForestRegressor(
            n_estimators=200, min_samples_leaf=5, random_state=42)),
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    baseline = [y_train.mean()] * len(y_test)
    scores = {
        "mae": mean_absolute_error(y_test, pred),
        "baseline": mean_absolute_error(y_test, baseline),
        "r2": r2_score(y_test, pred),
    }
    return model, scores


st.title("🚆 Train Delay Predictor")

uploaded = st.sidebar.file_uploader("Upload a different CSV", type="csv")
try:
    df = load_data(uploaded or "train_delays.csv")
except FileNotFoundError:
    st.info("Upload train_delays.csv in the sidebar to start.")
    st.stop()

missing = set(FEATURES + [TARGET]) - set(df.columns)
if missing:
    st.error(f"The CSV is missing these columns: {', '.join(sorted(missing))}")
    st.stop()
df = df.dropna(subset=FEATURES + [TARGET])

dashboard, predict, data_tab = st.tabs(["Dashboard", "Predict delay", "Data"])

with dashboard:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Trips", f"{len(df):,}")
    c2.metric("Average delay", f"{df[TARGET].mean():.1f} min")
    c3.metric("Median delay", f"{df[TARGET].median():.1f} min")
    c4.metric("Delayed over 30 min", f"{(df[TARGET] > 30).mean():.0%}")

    factor = st.selectbox("Compare average delay by", FEATURES)
    st.bar_chart(df.groupby(factor)[TARGET].mean(), y_label="Average delay (min)")

with predict:
    model, scores = train_model(df)
    left, right = st.columns(2)
    inputs = {}
    for i, col in enumerate(CATEGORICAL):
        box = left if i % 2 == 0 else right
        inputs[col] = box.selectbox(col.replace("_", " "), sorted(df[col].unique()))
    inputs["Active_Incident"] = int(st.toggle("Active incident"))

    estimate = model.predict(pd.DataFrame([inputs]))[0]
    st.metric("Estimated delay", f"{estimate:.1f} min")
    st.caption(
        f"Typical error on unseen trips: {scores['mae']:.1f} min "
        f"(guessing the average: {scores['baseline']:.1f} min). "
        f"R² = {scores['r2']:.2f}.")

with data_tab:
    st.dataframe(df)
    st.download_button("Download CSV", df.to_csv(index=False),
                       "train_delays.csv", "text/csv")

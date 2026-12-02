import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Crop Recommendation System", page_icon="🌾", layout="wide")

# ---------- Load model and data ----------
@st.cache_resource
def load_model():
    bundle = joblib.load("model.pkl")
    return bundle["model"], bundle["encoder"], bundle["features"]


@st.cache_data
def load_data():
    return pd.read_csv("data/Crop_recommendation.csv")


model, le, features = load_model()
df = load_data()

# Friendly labels shown on screen (the model still uses the original column names)
LABELS = {
    "N": "Nitrogen (N)",
    "P": "Phosphorus (P)",
    "K": "Potassium (K)",
    "temperature": "Temperature (°C)",
    "humidity": "Humidity (%)",
    "ph": "Soil pH",
    "rainfall": "Rainfall (mm)",
}

crop_means = df.groupby("label")[features].mean()

# ---------- Session state: allow loading an example ----------
defaults = {f: float(round(df[f].median(), 1)) for f in features}
for f in features:
    st.session_state.setdefault(f, defaults[f])


def load_example():
    crop = st.session_state["example_crop"]
    if crop != "-- none --":
        for f in features:
            st.session_state[f] = float(round(crop_means.loc[crop, f], 1))


# ---------- Header ----------
st.title("🌾 Crop Recommendation System")
st.write(
    "A decision-support tool for agriculture extension officers and farmers who have a "
    "soil test report. Enter the soil and weather values and the model suggests the "
    "most suitable crops."
)

# ---------- Sidebar: inputs ----------
with st.sidebar:
    st.header("Input values")
    st.selectbox(
        "Load an example (optional)",
        ["-- none --"] + sorted(df["label"].unique()),
        key="example_crop",
        on_change=load_example,
    )
    st.caption("Picks the average values of that crop from the dataset.")
    st.divider()

    values = {}
    for f in features:
        lo, hi = float(df[f].min()), float(df[f].max())
        values[f] = st.number_input(
            LABELS[f],
            min_value=0.0,
            max_value=max(hi * 1.5, hi + 10),
            step=0.1 if f in ("ph", "temperature", "humidity", "rainfall") else 1.0,
            key=f,
            help=f"Range in training data: {lo:.1f} to {hi:.1f}",
        )

    top_k = st.slider("Number of recommendations", 1, 5, 3)
    run = st.button("Recommend crop", type="primary", width="stretch")

# ---------- Prediction ----------
if run:
    row = pd.DataFrame([[values[f] for f in features]], columns=features)
    proba = model.predict_proba(row)[0]
    order = np.argsort(proba)[::-1][:top_k]
    top = [(le.classes_[i], proba[i] * 100) for i in order]

    # Warn if any input is outside the range the model was trained on
    outside = [
        LABELS[f]
        for f in features
        if values[f] < df[f].min() or values[f] > df[f].max()
    ]
    if outside:
        st.warning(
            "These inputs are outside the range of the training data, so the "
            "recommendation may be unreliable: " + ", ".join(outside)
        )

    best_crop, best_conf = top[0]
    st.success(f"Best match: **{best_crop.capitalize()}** ({best_conf:.1f}% confidence)")

    left, right = st.columns([1, 1])

    with left:
        st.subheader(f"Top {top_k} recommendations")
        for rank, (crop, conf) in enumerate(top, start=1):
            st.write(f"**{rank}. {crop.capitalize()}**: {conf:.1f}%")
            st.progress(min(int(round(conf)), 100))

    with right:
        st.subheader("Your input vs. typical values")
        typical = crop_means.loc[best_crop]
        compare = pd.DataFrame(
            {
                "Your input": [values[f] for f in features],
                f"Typical for {best_crop}": [round(typical[f], 1) for f in features],
            },
            index=[LABELS[f] for f in features],
        )
        st.dataframe(compare, width="stretch")

    if best_conf < 60:
        st.info(
            "The model is not very confident. The soil and weather values may sit "
            "between the conditions of several crops. Consider the other suggestions "
            "and consult an agriculture officer."
        )
else:
    st.info("Enter the values in the sidebar and press **Recommend crop**.")

# ---------- About ----------
with st.expander("About this model and its limitations"):
    st.markdown(
        """
- **Model:** Random Forest trained on 2,200 records covering 22 crops (about 99.5% test accuracy).
- **Data:** Kaggle Crop Recommendation Dataset (based on Indian agricultural data), so results are
  guidance for Sri Lankan conditions, not a final decision.
- **What it predicts:** which crop is *suitable* for the given soil and weather. It does **not**
  predict yield or profit.
- **Inputs:** soil nutrient values (N, P, K) must come from a soil test report.
"""
    )

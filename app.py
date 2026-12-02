from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

# Load the trusted, trained artifact (cache across app reruns).
st.set_page_config(page_title="Titanic Survival Predictor")
@st.cache_resource
def load_model():
    # TODO 1: Write the code here. Load the provided Joblib bundle from the same folder as app.py and return it.
    model_path = Path(__file__).parent / "model_pipeline.joblib"
    return joblib.load(model_path)
try:
    bundle = load_model()
except FileNotFoundError:
    st.error("Model file missing. Add the instructor-provided model_pipeline.joblib.")
    st.stop()


# TODO 2: Write the code here. Extract the fitted ML pipeline from the loaded bundle and assign it to pipeline.
pipeline = bundle["pipeline"]

metrics = bundle["metrics"]

# Build the web interface and collect raw input values.
st.title("Titanic Survival Predictor")
st.caption("Educational demo using historical Titanic data. Not a safety assessment.")
st.sidebar.header("Held-out validation")
st.sidebar.metric("Accuracy", f"{metrics['accuracy']:.1%}")
st.sidebar.metric("F1 score", f"{metrics['f1']:.3f}")
st.sidebar.caption(f"Validation rows: {metrics['validation_rows']}")
with st.form("passenger"):
    left, right = st.columns(2)
    with left:
        pclass = st.selectbox("Passenger class", [1, 2, 3])
        age = st.number_input("Age (years)", 0.0, 100.0, 28.0)
        fare = st.number_input("Ticket fare (£, historical)", 0.0, 600.0, 75.0)
    with right:
        sex = st.selectbox("Sex (as recorded in dataset)", ["female", "male"])
        sibsp = st.number_input("Siblings / spouses aboard", 0, 10, 1)
        port = st.selectbox("Port of embarkation", ["Southampton", "Cherbourg", "Queenstown"])
    submitted = st.form_submit_button("Predict survival")

# Convert raw values to the six-column schema expected by the pipeline.
if submitted:
    # TODO 3: Write the code here. Create a one-row DataFrame named raw
    # using the six form values and the original feature names.
    # Convert the port name to S, C or Q as appropriate.
    port_map = {"Southampton": "S", "Cherbourg": "C", "Queenstown": "Q"}
    raw = pd.DataFrame([{
        "pclass": int(pclass),
        "sex": sex,
        "age": float(age),
        "sibsp": int(sibsp),
        "fare": float(fare),
        "embarked": port_map[port],
    }])
    
    # TODO 4: Write the code here. Use the fitted pipeline to predict the class for raw
    prediction = int(pipeline.predict(raw)[0])

    # TODO 5: Write the code here. Find the probability column for class 1 and store the passenger's survival probability as a float.
    proba = pipeline.predict_proba(raw)[0]
    class_one_index = list(pipeline.classes_).index(1)
    probability = float(proba[class_one_index])
    # Return the prediction to the user's web page.
    st.subheader("Prediction result")
    st.write("Predicted outcome:", "Survived" if prediction == 1 else "Did not survive")
    st.metric("Estimated probability of survival", f"{probability:.1%}")

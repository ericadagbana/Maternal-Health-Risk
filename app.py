import streamlit as st
import pandas as pd
import joblib

# Load the saved model
model = joblib.load("models/final_tree.joblib")

# The names we show for each class number
labels = {0: "Low risk", 1: "Mid risk", 2: "High risk"}

st.title("Maternal Health Risk Predictor")
st.write("Enter the patient's vital signs from the antenatal visit.")

# Input boxes, one for each of the six measurements
age = st.number_input("Age (years)", min_value=10, max_value=70, value=25)
systolic = st.number_input("Systolic blood pressure (mmHg)", min_value=70, max_value=200, value=120)
diastolic = st.number_input("Diastolic blood pressure (mmHg)", min_value=40, max_value=140, value=80)
blood_sugar = st.number_input("Blood sugar (mmol/L)", min_value=3.0, max_value=25.0, value=7.5, step=0.1)
body_temp = st.number_input("Body temperature (°F)", min_value=95.0, max_value=106.0, value=98.0, step=0.1)
heart_rate = st.number_input("Heart rate (beats per minute)", min_value=40, max_value=150, value=76)

# Runs only when the button is clicked
if st.button("Predict risk"):
    # Put the inputs in a table with the same column names the model learned from
    new_patient = pd.DataFrame(
        [[age, systolic, diastolic, blood_sugar, body_temp, heart_rate]],
        columns=["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"],
    )

    predicted_class = model.predict(new_patient)[0]
    probabilities = model.predict_proba(new_patient)[0]

    st.subheader("Predicted risk: " + labels[predicted_class])

    st.write("Probability of each class:")
    for class_number, probability in zip(model.classes_, probabilities):
        st.write(labels[class_number] + ": " + str(round(probability * 100)) + "%")

st.caption("Student project for CS4232. Not medical advice.")
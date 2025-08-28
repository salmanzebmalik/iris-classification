import streamlit as st
import pandas as pd
from pathlib import Path
from joblib import load

st.title("Iris Flower Classifier")

model_path = Path("models/iris_logreg.joblib")
if not model_path.exists():
    st.info("No trained model found. Run `python src/models/train.py` first.")
else:
    clf = load(model_path)
    st.success("Model loaded.")

sepal_length = st.number_input("Sepal length (cm)", min_value=0.0, max_value=10.0, value=5.1)
sepal_width  = st.number_input("Sepal width (cm)",  min_value=0.0, max_value=10.0, value=3.5)
petal_length = st.number_input("Petal length (cm)", min_value=0.0, max_value=10.0, value=1.4)
petal_width  = st.number_input("Petal width (cm)",  min_value=0.0, max_value=10.0, value=0.2)

if st.button("Predict"):
    X = pd.DataFrame([{
        "sepal length (cm)": sepal_length,
        "sepal width (cm)": sepal_width,
        "petal length (cm)": petal_length,
        "petal width (cm)": petal_width,
    }])
    if model_path.exists():
        proba = clf.predict_proba(X)[0]
        pred  = clf.predict(X)[0]
        classes = ["setosa", "versicolor", "virginica"]
        st.write(f"**Prediction:** {classes[pred]}")
        st.write("**Probabilities:**", {classes[i]: f"{proba[i]:.2%}" for i in range(len(classes))})
    else:
        st.warning("Train a model first.")

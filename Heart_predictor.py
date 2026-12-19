
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from pathlib import Path

st.title("Heart Disease Prediction App ❤️")

st.write("Enter your health details below to generate a prediction.")

# User input features
def user_input_features():
    age = st.slider('Age', 20, 80, 50)

    sex = st.selectbox(
        'Sex (1=Male, 0=Female)', [0, 1]
    )

    cp = st.selectbox(
        'Chest Pain Type (0-3)', [0, 1, 2, 3]
    )

    trestbps = st.slider(
        'Resting Blood Pressure', 80, 200, 120
    )

    chol = st.slider(
        'Cholesterol', 100, 600, 200
    )

    fbs = st.selectbox(
        'Fasting Blood Sugar > 120 mg/dl (1=True, 0=False)',
        [0, 1]
    )

    restecg = st.selectbox(
        'Resting ECG Results (0-2)', [0, 1, 2]
    )

    thalach = st.slider(
        'Max Heart Rate Achieved', 70, 210, 150
    )

    exang = st.selectbox(
        'Exercise Induced Angina (1=Yes, 0=No)', [0, 1]
    )

    oldpeak = st.slider(
        'ST Depression Induced by Exercise', 0.0, 6.0, 1.0
    )

    slope = st.selectbox(
        'Slope of Peak Exercise ST Segment (0-2)', [0, 1, 2]
    )

    ca = st.selectbox(
        'Number of Major Vessels Colored by Fluoroscopy (0-4)',
        [0, 1, 2, 3, 4]
    )

    thal = st.selectbox(
        'Thalassemia (1=Normal, 2=Fixed Defect, 3=Reversible Defect)',
        [1, 2, 3]
    )

    features = {
        'age': age,
        'sex': sex,
        'cp': cp,
        'trestbps': trestbps,
        'chol': chol,
        'fbs': fbs,
        'restecg': restecg,
        'thalach': thalach,
        'exang': exang,
        'oldpeak': oldpeak,
        'slope': slope,
        'ca': ca,
        'thal': thal
    }

    return pd.DataFrame(features, index=[0])


# Load dataset and train models in the background
@st.cache_resource
def train_models():

    # Automatically load the dataset
    file_path = Path(__file__).parent / "heart.csv"
    data = pd.read_csv(file_path)

    # Separate features and target
    X = data.drop('target', axis=1)
    y = data['target']

    # Remove records with missing target values
    X = X.loc[y.notna()]
    y = y.dropna().astype(int)

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Handle missing values
    imputer = SimpleImputer(strategy='mean')

    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)

    # Feature scaling
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train_imputed)
    X_test_scaled = scaler.transform(X_test_imputed)

    # Machine learning models
    models = {
        "Random Forest": RandomForestClassifier(
            random_state=42
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(),
        "Support Vector Machine": SVC(
            probability=True, random_state=42
        ),
        "Logistic Regression": LogisticRegression(),
        "Multilayer Perceptron": MLPClassifier(
            max_iter=1000, random_state=42
        )
    }

    accuracies = {}

    # Train and evaluate all models
    for name, model in models.items():

        model.fit(X_train_scaled, y_train)

        acc = model.score(X_test_scaled, y_test)

        accuracies[name] = acc

    # Select the best-performing model
    best_model_name = max(accuracies, key=accuracies.get)
    best_model = models[best_model_name]

    return (
        best_model,
        best_model_name,
        scaler,
        imputer,
        X.columns.tolist()
    )


# Load the trained model
try:
    best_model, best_model_name, scaler, imputer, feature_columns = train_models()

except FileNotFoundError:
    st.error("Training dataset heart.csv was not found.")
    st.stop()


st.subheader(f"Using the Best Model: {best_model_name}")

# Collect user input
input_df = user_input_features()

# Prediction button
if st.button("Predict", type="primary", use_container_width=True):

    # Match the training feature order
    input_df = input_df[feature_columns]

    # Preprocess user input
    input_imputed = imputer.transform(input_df)
    input_scaled = scaler.transform(input_imputed)

    # Generate prediction
    prediction = best_model.predict(input_scaled)

    prediction_proba = (
        best_model.predict_proba(input_scaled)
        if hasattr(best_model, "predict_proba")
        else None
    )

    st.markdown('---')
    st.write('#### Prediction')

    result = ['No Heart Disease', 'Heart Disease']

    color = 'green' if prediction[0] == 0 else 'red'

    st.markdown(
        f"<h2 style='text-align: center; color:{color};'>"
        f"{result[prediction[0]]}</h2>",
        unsafe_allow_html=True
    )

    st.markdown('---')

    if prediction_proba is not None:

        st.write('#### Prediction Probability')

        st.subheader(
            f"Probability of No Heart Disease: "
            f"{prediction_proba[0][0]:.2%}"
        )

        st.subheader(
            f"Probability of Heart Disease: "
            f"{prediction_proba[0][1]:.2%}"
        )

        st.progress(float(prediction_proba[0][1]))

st.caption(
    "Disclaimer: This application is for educational purposes "
    "only and does not provide a medical diagnosis."
)

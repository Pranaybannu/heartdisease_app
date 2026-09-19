# Heart Disease Risk Prediction App

## 1. Project Overview

This project is a **Streamlit-based heart disease risk prediction application**. It collects clinical and lifestyle-related inputs from a user, preprocesses them to match the trained model’s feature format, and uses a saved **XGBoost classifier** to predict either:

* **High Risk of Heart Disease**
* **Low Risk of Heart Disease**

The repository contains the deployment application and saved model artifacts.

> **Important:** This is an educational machine-learning project. It is not a medical diagnosis tool and must not be used as a substitute for professional medical advice, testing, or treatment.

---

## 2. Project Objective

The application is designed to:
 
* Collect health-related user inputs through a Streamlit interface.
* Scale numerical input variables using a saved scaler.
* Encode categorical variables into machine-readable features.
* Select the same input features used by the trained model.
* Use a saved XGBoost model to generate a prediction.
* Display a simple high-risk or low-risk result to the user.

---

## 3. Application Workflow

```text
User enters clinical information
        │
        ▼
Numerical and categorical input preparation
        │
        ├── Numerical feature scaling
        └── Categorical feature encoding
        │
        ▼
Create model input vector
        │
        ▼
Select trained-model features
        │
        ▼
Load saved XGBoost model
        │
        ▼
Generate prediction
        │
        ├── Prediction = 1 → High Risk
        └── Prediction = 0 → Low Risk
```

---

## 4. Repository Structure

```text
heartdisease_app/
│
├── app.py
├── Xgboost_best.pkl
├── scaler.pkl
├── selected_features.txt
├── requirement.txt
└── README.md
```

### File Description

| File                    | Purpose                                              |
| ----------------------- | ---------------------------------------------------- |
| `app.py`                | Streamlit application and input-preprocessing logic  |
| `Xgboost_best.pkl`      | Saved trained XGBoost classification model           |
| `scaler.pkl`            | Saved scaler used for numerical input transformation |
| `selected_features.txt` | Ordered list of features used by the trained model   |
| `requirement.txt`       | Project dependency list                              |

---

## 5. User Inputs

The Streamlit application collects the following inputs.

### 5.1 Numerical Inputs

| Input       | Description                                           |
| ----------- | ----------------------------------------------------- |
| Age         | User age                                              |
| RestingBP   | Resting blood pressure                                |
| Cholesterol | Cholesterol level                                     |
| FastingBS   | Whether fasting blood sugar is greater than 120 mg/ml |
| MaxHR       | Maximum heart rate achieved                           |
| Oldpeak     | ST depression value                                   |

### 5.2 Categorical Inputs

| Input          | Available values in application |
| -------------- | ------------------------------- |
| Sex            | `0`, `1`                        |
| ChestPainType  | `ASY`, `ATA`, `NAP`             |
| RestingECG     | `Normal`, `LVH`, `ST`           |
| ExerciseAngina | `N`, `Y`                        |
| ST_Slope       | `Up`, `Flat`                    |

---

## 6. Data Preprocessing

### 6.1 Numerical Feature Scaling

The application loads a saved scaler from:

```python
scaler.pkl
```

The numerical values are transformed before model inference.

```python
num_scaled = scaler.transform(num_df)
```

The numerical features prepared by the application are:

```python
Age
RestingBP
Cholesterol
FastingBS
MaxHR
Oldpeak
```

### 6.2 Categorical Feature Encoding

The application manually encodes categorical values into binary features.

| Original input      | Generated encoded feature |
| ------------------- | ------------------------- |
| ChestPainType = ATA | `ChestPain_ATA`           |
| ChestPainType = NAP | `ChestPain_NAP`           |
| RestingECG = LVH    | `RestingECG_LVH`          |
| RestingECG = ST     | `RestingECG_ST`           |
| ExerciseAngina = Y  | `ExerciseAngina_Y`        |
| ST_Slope = Flat     | `ST_Slope_Flat`           |
| ST_Slope = Up       | `ST_Slope_Up`             |

The numerical and encoded categorical values are combined into one model-input vector.

---

## 7. Selected Model Features

The saved feature file contains the following features:

```text
Age
RestingBP
Cholesterol
MaxHR
Oldpeak
ExerciseAngina_Y
ST_Slope_Flat
ST_Slope_Up
```

The application uses this feature list to keep only the columns expected by the saved model.

```python
selected = input_df[selected_features].values
```

This step is important because the model must receive input variables in the same format and order used during training.

---

## 8. Model Prediction

The application loads the saved XGBoost model:

```python
model = joblib.load("Xgboost_best.pkl")
```

It then generates a classification prediction.

```python
prediction = model.predict(selected)
```

The output is displayed as:

```python
if prediction == 1:
    st.error("HIGH RISK OF HEART DISEASE")
else:
    st.success("LOW RISK OF HEART DISEASE")
```

---

## 9. Technologies Used

| Category              | Tools                                         |
| --------------------- | --------------------------------------------- |
| Programming language  | Python                                        |
| Data handling         | Pandas, NumPy                                 |
| Machine learning      | scikit-learn, XGBoost                         |
| Model persistence     | Joblib, Pickle                                |
| Application framework | Streamlit                                     |
| Supporting libraries  | Matplotlib, Seaborn, Imbalanced-learn, MLflow |

---

## 10. Installation

### 10.1 Clone the Repository

```bash
git clone https://github.com/Pranaybannu/heartdisease_app.git
cd heartdisease_app
```

### 10.2 Install Dependencies

```bash
pip install -r requirement.txt
```

### 10.3 Run the Application

```bash
streamlit run app.py
```

---

## 11. Required Path Updates

The current application uses hard-coded Windows file paths.

```python
C:\Users\prana\Downloads\ml lfc\models\scaler.pkl
C:\Users\prana\Downloads\ml lfc\models\selected_features.txt
C:\Users\prana\Downloads\ml lfc\models\Xgboost_best.pkl
C:\Users\prana\Downloads\ml lfc\heart.csv
```

Before running the project on another computer, update these paths to use local project-relative paths.

Example:

```python
scaler_path = "scaler.pkl"
selected_features_path = "selected_features.txt"
model_path = "Xgboost_best.pkl"
```

---

## 12. Current Repository Limitations

1. The repository does not include the training notebook.
2. The source dataset, `heart.csv`, is not included.
3. Model evaluation metrics such as accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrix are not available in this repository.
4. The current app reads `heart.csv` to identify numerical columns, so a compatible dataset file is required to run the application without modifying the code.
5. The current application uses hard-coded local Windows paths.
6. The app takes a sex input of `0` or `1`, while the encoding logic checks whether the value equals `M`. This should be corrected before deployment.
7. Fasting blood sugar is collected and scaled, but it is not present in the saved `selected_features.txt` file; therefore, it is not passed to the final model prediction.

---

## 13. Recommended Improvements

1. Add the original dataset and training notebook.
2. Add a reproducible preprocessing and model-training pipeline.
3. Store preprocessing logic with the trained model using a scikit-learn pipeline.
4. Replace hard-coded file paths with relative paths or environment variables.
5. Fix the sex-input encoding to match the expected model feature.
6. Add model evaluation metrics and a confusion matrix.
7. Add input validation for realistic clinical value ranges.
8. Add a probability score instead of only a binary high-risk or low-risk output.
9. Add clear user-facing medical disclaimers in the Streamlit interface.

---

## 14. Disclaimer

This application is created for educational and portfolio purposes only.

It does not diagnose heart disease, provide medical advice, or replace consultation with a qualified healthcare professional. Any health concern should be discussed with a licensed medical practitioner.

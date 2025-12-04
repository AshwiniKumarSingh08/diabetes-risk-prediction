# predict.py
import joblib
import pandas as pd
import os

# Files
MODEL_FILE = "diabetes_rf_model.joblib"
MEDIANS_FILE = "median_impute_values.joblib"

if not os.path.exists(MODEL_FILE) or not os.path.exists(MEDIANS_FILE):
    raise FileNotFoundError("Model or medians joblib not found. Make sure diabetes_rf_model.joblib and median_impute_values.joblib are in this folder.")

best_rf = joblib.load(MODEL_FILE)
medians = joblib.load(MEDIANS_FILE)

cols_with_zero_invalid = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
FEATURE_ORDER = ['Pregnancies','Glucose','BloodPressure','SkinThickness','Insulin','BMI','DiabetesPedigreeFunction','Age']

def preprocess_input(sample_dict, medians_dict):
    x = sample_dict.copy()
    for col in cols_with_zero_invalid:
        if x.get(col, None) in [0, None]:
            x[col] = medians_dict[col]
    df_in = pd.DataFrame([x], columns=FEATURE_ORDER)
    return df_in

def get_float(prompt, default=None):
    try:
        v = input(prompt)
        if v.strip() == "":
            return default
        return float(v)
    except Exception:
        return default

def main():
    print("Enter patient details (press Enter to use default shown in brackets):")
    defaults = {'Pregnancies':1,'Glucose':85,'BloodPressure':66,'SkinThickness':29,'Insulin':0,'BMI':26.6,'DiabetesPedigreeFunction':0.351,'Age':31}
    user = {}
    for feat in FEATURE_ORDER:
        default = defaults[feat]
        val = get_float(f"{feat} [{default}]: ", default)
        user[feat] = val

    df_user = preprocess_input(user, medians)
    pred = best_rf.predict(df_user)[0]
    prob = best_rf.predict_proba(df_user)[0,1]

    print("\nResult:")
    print("Prediction (1 = diabetes):", int(pred))
    print("Probability score:", round(float(prob),3)*100, "%")

if __name__ == "__main__":
    main()

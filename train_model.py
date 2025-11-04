import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

# ✅ Load dataset
DATA_PATH = r"C:\Users\hemamalini.m\Downloads\aluminium-detox-ai-main (1)\aluminium-detox-ai-main\aluminium_dross_dataset_1000.csv"
data = pd.read_csv(DATA_PATH)
print("✅ Dataset loaded successfully!")

# ✅ Encode categorical columns
le_process = LabelEncoder()
le_risk = LabelEncoder()

data["Process_Used"] = le_process.fit_transform(data["Process_Used"])
data["Risk_Level"] = le_risk.fit_transform(data["Risk_Level"])

# ✅ Split features and target
X = data[["Aluminium_%", "Toxic_Metals_mgL", "AlN_Content_%", "Chlorides_%", "Temperature_C"]]
y = data["Risk_Level"]

# ✅ Train model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X, y)

# ✅ Save model & encoders
joblib.dump(model, "risk_model.pkl")
joblib.dump(le_risk, "label_encoder_risk.pkl")

print("✅ Model trained and saved successfully!")

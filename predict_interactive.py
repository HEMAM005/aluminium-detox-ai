import joblib

# ✅ Load model & encoder
model = joblib.load("risk_model.pkl")
le_risk = joblib.load("label_encoder_risk.pkl")

print("🤖 Aluminium Dross Risk Predictor\n")

# --- Get inputs ---
aluminium = float(input("Enter Aluminium %: "))
toxic_metals = float(input("Enter Toxic Metals (mg/L): "))
aln = float(input("Enter AlN Content (%): "))
chlorides = float(input("Enter Chlorides (%): "))
temperature = float(input("Enter Temperature (°C): "))

# --- Predict risk ---
input_data = [[aluminium, toxic_metals, aln, chlorides, temperature]]
pred = model.predict(input_data)
risk = le_risk.inverse_transform(pred)[0]

# --- Output ---
if risk == "High":
    note = "⚠️ High Risk – Detoxify using full tri-process (Biosorption + Leaching + Thermal)"
elif risk == "Medium":
    note = "🟠 Moderate Risk – Follow Chemical Leaching + Thermal Stabilization"
else:
    note = "🟢 Low Risk – Safe; Biosorption sufficient"

print(f"\nPredicted Risk Level: {risk}")
print(note)

from flask import Flask, request, jsonify, render_template
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
import os

app = Flask(__name__)

# ✅ Path to your dataset
DATA_PATH = r"C:\Users\hemamalini.m\Downloads\aluminium-detox-ai-main (1)\aluminium-detox-ai-main\aluminium_dross_dataset_1000.csv"
MODEL_PATH = "model.pkl"
ENCODER_PATH = "label_encoder.pkl"

# ✅ Function to train and save model if not exists
def train_model():
    data = pd.read_csv(DATA_PATH)
    print("✅ Dataset Loaded Successfully!")

    # ✅ Match your dataset column names exactly
    X = data[["Aluminium_%", "Toxic_Metals_mgL", "AlN_Content_%", "Chlorides_%", "Temperature_C"]]
    y = data["Risk_Level"]

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y_encoded)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(label_encoder, ENCODER_PATH)
    print("✅ Model trained and saved as model.pkl and label_encoder.pkl")

# ✅ Train model automatically if not present
if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODER_PATH):
    train_model()

# ✅ Load trained model and label encoder
model = joblib.load(MODEL_PATH)
label_encoder = joblib.load(ENCODER_PATH)

# ✅ Home page route
@app.route('/')
def home():
    return render_template('index.html')

# ✅ Prediction route (manual entry)
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        features = [
            float(data["Aluminium_%"]),
            float(data["Toxic_Metals_mgL"]),
            float(data["AlN_Content_%"]),
            float(data["Chlorides_%"]),
            float(data["Temperature_C"])
        ]
        prediction = model.predict([features])[0]
        risk = label_encoder.inverse_transform([prediction])[0]

        color = {
            "High": "🔴",
            "Moderate": "🟠",
            "Low": "🟢"
        }.get(risk, "⚪")

        return jsonify({"risk": risk, "color": color})

    except Exception as e:
        return jsonify({"error": str(e)})

# ✅ CSV upload route
@app.route('/upload_csv', methods=['POST'])
def upload_csv():
    try:
        file = request.files['file']
        os.makedirs("uploads", exist_ok=True)
        path = os.path.join("uploads", file.filename)
        file.save(path)

        csv_data = pd.read_csv(path)
        X = csv_data[["Aluminium_%", "Toxic_Metals_mgL", "AlN_Content_%", "Chlorides_%", "Temperature_C"]]
        preds = model.predict(X)
        results = label_encoder.inverse_transform(preds)
        csv_data["Predicted_Risk"] = results

        output_path = os.path.join("uploads", "predicted_" + file.filename)
        csv_data.to_csv(output_path, index=False)

        return jsonify({"message": "✅ CSV processed successfully!", "file": output_path})
    except Exception as e:
        return jsonify({"error": str(e)})

# ✅ Alias route for frontend
@app.route('/analyze', methods=['POST'])
def analyze():
    return predict()

if __name__ == '__main__':
    print("🚀 TOXY is live at: http://127.0.0.1:5050")
    app.run(debug=True, port=5050)

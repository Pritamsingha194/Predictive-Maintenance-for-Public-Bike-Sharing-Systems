"""Simple Flask API to serve model predictions.

Endpoint:
POST /predict
JSON body example:
{
  "distance_km": 10.2,
  "avg_speed_kmh": 12.3,
  "vibration": 0.45,
  "battery_level": 42.0,
  "temp_c": 28.0,
  "humidity": 60.0,
  "days_since_maint": 12,
  "usage_count": 6
}
"""
import os
from flask import Flask, request, jsonify
import joblib
import traceback

app = Flask(__name__)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "model.pkl")
MODEL_PATH = os.path.normpath(MODEL_PATH)
model = None

def load_model():
    global model
    if model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Train model first by running src/2_train_model.py")
        model = joblib.load(MODEL_PATH)
    return model

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        keys = ['distance_km','avg_speed_kmh','vibration','battery_level','temp_c','humidity','days_since_maint','usage_count']
        x = [float(data.get(k, 0.0)) for k in keys]
        m = load_model()
        pred = m.predict([x])[0]
        proba = m.predict_proba([x])[0,1] if hasattr(m, "predict_proba") else None
        return jsonify({"prediction": int(pred), "probability": float(proba) if proba is not None else None})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
from flask_cors import CORS
from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)
CORS(app)

model = joblib.load("machine_failure_model.pkl")
scaler = joblib.load("scaler.pkl")

@app.route('/')
def home():
    return "✅ Machine Failure Prediction API is Running!"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(force=True)
        features = np.array(data['features']).reshape(1, -1)#change into 2D array
        scaled = scaler.transform(features)#scale the features by loaded scaler
        result = model.predict(scaled)
        return jsonify({'failure_prediction': int(result[0])})
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == "__main__":
    app.run(debug=True)

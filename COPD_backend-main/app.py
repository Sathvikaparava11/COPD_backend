from flask import Flask, request, jsonify
from flask_cors import CORS

import joblib
import numpy as np

app = Flask(__name__)
app = Flask(__name__)
CORS(app)  # Allow all origins

# Load trained model
model = joblib.load('model.pkl')

@app.route('/')
def home():
    return "COPD Risk Prediction API is Running!"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input data from JSON
        data = request.json['features']
        input_data = np.array(data).reshape(1, -1)  # Reshape for prediction

        # Make prediction
        prediction = model.predict(input_data)[0]

        # Interpret prediction
        result = "High" if prediction == 1 else "Low"

        return jsonify({'prediction': result})

    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)

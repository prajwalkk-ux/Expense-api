from flask import Flask, request, jsonify
import joblib
import numpy as np
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

model = joblib.load("expense_model.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    days = data["days"]

    prediction = model.predict(np.array([[days]]))

    return jsonify({
        "prediction": float(prediction[0])
    })

if __name__ == "__main__":
    app.run(debug=True)
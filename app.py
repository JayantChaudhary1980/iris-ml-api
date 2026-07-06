"""
Iris Flower Classification API
Flask REST API with optional HTML frontend
"""

import pickle
import numpy as np
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

CLASS_NAMES = ["setosa", "versicolor", "virginica"]

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        sepal_length = float(data["sepal_length"])
        sepal_width  = float(data["sepal_width"])
        petal_length = float(data["petal_length"])
        petal_width  = float(data["petal_width"])

        features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        pred     = model.predict(features)[0]
        proba    = model.predict_proba(features)[0]

        return jsonify({
            "prediction":  CLASS_NAMES[pred],
            "class_id":    int(pred),
            "confidence":  round(float(max(proba)) * 100, 2),
            "probabilities": {
                CLASS_NAMES[i]: round(float(p) * 100, 2)
                for i, p in enumerate(proba)
            }
        })

    except KeyError as e:
        return jsonify({"error": f"Missing field: {str(e)}"}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
import os
import pickle

import numpy as np
from flask import Flask, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = pickle.load(open(os.path.join(BASE_DIR, "model.pkl"), "rb"))
scaler = pickle.load(open(os.path.join(BASE_DIR, "scaler.pkl"), "rb"))

# Same encoding as the training notebook
ENCODING = {
    "Gender": {"male": 1, "female": 0},
    "Married": {"yes": 0, "no": 1},
    "Dependents": {"0": 0, "1": 1, "2": 2, "3": 3, "3+": 3},
    "Education": {"graduate": 0, "notgraduate": 1},
    "Self_Employed": {"yes": 0, "no": 1},
    "Credit_History": {"0": 0, "1": 1, "0.0": 0, "1.0": 1},
    "Property_Area": {"semiurban": 0, "urban": 1, "rural": 2},
}


def encode(column, value):
    key = value.lower().replace(" ", "").replace("-", "").replace("_", "")
    if key not in ENCODING[column]:
        raise ValueError(f"Invalid {column}: {value}")
    return ENCODING[column][key]


@app.route("/")
def test():
    return "API is working 🚀"


@app.route("/<Gender>/<Married>/<Dependents>/<Education>/<Self_Employed>/<ApplicantIncome>/<CoapplicantIncome>/<LoanAmount>/<Credit_History>/<Property_Area>")
def home(ApplicantIncome, CoapplicantIncome, LoanAmount, **cat):
    try:
        e = {col: encode(col, val) for col, val in cat.items()}
        scaled = scaler.transform([[float(ApplicantIncome), float(CoapplicantIncome), float(LoanAmount)]])[0]
        p = [e["Gender"], e["Married"], e["Dependents"], e["Education"], e["Self_Employed"],
             *scaled, e["Credit_History"], e["Property_Area"]]
        eligible = model.predict(np.array([p]))[0] == 0
        return jsonify({"result": "HURRAY!!! ELIGIBLE FOR LOAN" if eligible else "OOPS!!! NOT ELIGIBLE FOR LOAN"})
    except Exception as err:
        return jsonify({"error": str(err)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))

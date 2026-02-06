from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load models
decision_tree = pickle.load(open("models/decision_tree.pkl", "rb"))
regression = pickle.load(open("models/regression.pkl", "rb"))
kmeans = pickle.load(open("models/kmeans.pkl", "rb"))

@app.route("/")
def home():
    # Use the correct index.html file that requests all 8 features
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get all 8 features from the form
        pregnancies = float(request.form["pregnancies"])
        glucose = float(request.form["glucose"])
        bp = float(request.form["bp"])
        skin = float(request.form["skin"])
        insulin = float(request.form["insulin"])
        bmi = float(request.form["bmi"])
        dpf = float(request.form["dpf"])
        age = float(request.form["age"])

        # Create the feature array with all 8 features in the correct order
        features = np.array([[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]])
        
        #  Rule-based
        rule_result = "Diabetes Risk" if glucose > 110 else "Normal"

        #  Decision Tree (Classification)
        dt_prediction = decision_tree.predict(features)[0]
        dt_result = "High risk of Diabetes" if dt_prediction == 1 else "Low risk"

        #  Linear Regression (Predicts Glucose based on BMI and Age)
        # Note: This model only uses BMI and Age as features
        reg_prediction = regression.predict([[bmi, age]])[0]

        #  KMeans Cluster
        cluster = kmeans.predict(features)[0]

        return render_template(
            "result.html",
            rule_result=rule_result,
            dt_result=dt_result,
            reg_prediction=round(reg_prediction, 2),
            cluster=cluster
        )
    except (ValueError, KeyError) as e:
        return f"Error: Missing or invalid form data. Please ensure all fields are filled correctly. Details: {e}", 400
    except Exception as e:
        return f"An unexpected error occurred: {e}", 500

if __name__ == "__main__":
    app.run(debug=True)
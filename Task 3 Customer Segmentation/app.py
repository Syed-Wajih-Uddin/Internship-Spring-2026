from flask import Flask, render_template, request
import joblib
import numpy as np

# ----------------------------------------------------
# Create Flask App
# ----------------------------------------------------

app = Flask(__name__)

# ----------------------------------------------------
# Load Trained Model and Scaler
# ----------------------------------------------------

kmeans = joblib.load("models/kmeans_model.pkl")
scaler = joblib.load("models/scaler.pkl")

# ----------------------------------------------------
# Customer Segment Information
# ----------------------------------------------------

cluster_info = {

    0: {
        "name": "VIP Customers",
        "description": "These customers have high annual income and high spending behaviour. They are loyal customers who contribute significantly to business revenue.",
        "recommendation": "Offer premium memberships, exclusive discounts, loyalty rewards, and personalized services."
    },

    1: {
        "name": "Wealthy but Low Spenders",
        "description": "These customers earn a high income but spend very little. They have strong purchasing power but require motivation to buy.",
        "recommendation": "Send personalized promotions, product recommendations, and limited-time offers."
    },

    2: {
        "name": "Middle-Aged Female Customers",
        "description": "These customers are mostly middle-aged females with moderate income and average purchasing behaviour.",
        "recommendation": "Promote household products, seasonal discounts, and value-for-money packages."
    },

    3: {
        "name": "Young Active Shoppers",
        "description": "Young customers with moderate income but high spending habits. They frequently purchase trending products.",
        "recommendation": "Use social media marketing, influencer campaigns, and new product launches."
    },

    4: {
        "name": "Older Male Customers",
        "description": "Older male customers with average income and relatively lower spending behaviour.",
        "recommendation": "Provide loyalty benefits, personalized offers, and essential product promotions."
    }

}

# ----------------------------------------------------
# Home Page
# ----------------------------------------------------

@app.route("/")
def home():

    return render_template("index.html")

# ----------------------------------------------------
# Prediction
# ----------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    try:

        gender = int(request.form["gender"])
        age = float(request.form["age"])
        income = float(request.form["income"])
        spending = float(request.form["spending"])

        customer = np.array([[

            gender,
            age,
            income,
            spending

        ]])

        customer_scaled = scaler.transform(customer)

        cluster = int(kmeans.predict(customer_scaled)[0])

        result = cluster_info.get(cluster)

        return render_template(

            "index.html",

            cluster=result["name"],

            description=result["description"],

            recommendation=result["recommendation"],

            gender="Male" if gender == 0 else "Female",

            age=age,

            income=income,

            spending=spending

        )

    except Exception as e:

        return render_template(

            "index.html",

            error=str(e)

        )

# ----------------------------------------------------
# Run Flask
# ----------------------------------------------------

if __name__ == "__main__":

    app.run(debug=True)
from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load the model with error handling
try:
    model = joblib.load("models/stock_model.pkl")
    print("✅ Model loaded successfully.")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/prediction")
def prediction_page():
    return render_template("result.html")

@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return render_template("result.html", error="Model not loaded.")

    try:
        # Get form data
        open_price = float(request.form["open"])
        high_price = float(request.form["high"])
        low_price = float(request.form["low"])
        volume = float(request.form["volume"])

        features = [[open_price, high_price, low_price, volume]]
        prediction = model.predict(features)
        result = round(prediction[0], 2)

        print(f"✅ Prediction: {result}")  # Debug

        return render_template("result.html", prediction=result)

    except Exception as e:
        print(f"❌ Prediction error: {e}")
        return render_template("result.html", error=str(e))

if __name__ == "__main__":
    app.run(debug=True)
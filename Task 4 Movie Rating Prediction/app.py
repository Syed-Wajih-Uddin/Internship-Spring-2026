# ==========================================================
# MOVIE RATING PREDICTION - FLASK BACKEND
# ==========================================================

from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# ==========================================================
# Load Model and Encoders
# ==========================================================

model = joblib.load("models/movie_rating_model.pkl")
user_encoder = joblib.load("models/user_encoder.pkl")
movie_encoder = joblib.load("models/movie_encoder.pkl")

# ==========================================================
# Load Data
# ==========================================================

movies = pd.read_csv("data/movie_list.csv")
ratings = pd.read_csv("data/ratings.csv")

# ==========================================================
# Home Page
# ==========================================================

@app.route("/")
def home():
    movie_list = movies.sort_values("title").to_dict(orient="records")
    user_list = sorted(ratings["userId"].unique())

    return render_template(
        "index.html",
        movies=movie_list,
        users=user_list,
        prediction=None,
        error=None,
        movie_name=None,
        filled_stars=0,
        empty_stars=5
    )

# ==========================================================
# Prediction
# ==========================================================

@app.route("/predict", methods=["POST"])
def predict():
    try:
        user_id = int(request.form["user_id"])
        movie_id = int(request.form["movie_id"])

        # Validate user
        if user_id not in ratings["userId"].values:
            return render_template(
                "index.html",
                users=sorted(ratings["userId"].unique()),
                movies=movies.sort_values("title").to_dict(orient="records"),
                error="Invalid User ID",
                prediction=None,
                movie_name=None,
                filled_stars=0,
                empty_stars=5
            )

        # Validate movie
        if movie_id not in movies["movieId"].values:
            return render_template(
                "index.html",
                users=sorted(ratings["userId"].unique()),
                movies=movies.sort_values("title").to_dict(orient="records"),
                error="Invalid Movie ID",
                prediction=None,
                movie_name=None,
                filled_stars=0,
                empty_stars=5
            )

        # Encode IDs
        encoded_user = user_encoder.transform([user_id])[0]
        encoded_movie = movie_encoder.transform([movie_id])[0]

        # Predict
        prediction = model.predict([[encoded_user, encoded_movie]])[0]
        prediction = round(max(0.5, min(5.0, prediction)), 2)

        # Movie title
        movie_name = movies.loc[movies["movieId"] == movie_id, "title"].values[0]

        # Star counts for icons (Font Awesome)
        filled = round(prediction)
        empty = 5 - filled

        return render_template(
            "index.html",
            prediction=prediction,
            movie_name=movie_name,
            filled_stars=filled,
            empty_stars=empty,
            users=sorted(ratings["userId"].unique()),
            movies=movies.sort_values("title").to_dict(orient="records"),
            error=None
        )

    except Exception as e:
        return render_template(
            "index.html",
            users=sorted(ratings["userId"].unique()),
            movies=movies.sort_values("title").to_dict(orient="records"),
            error=str(e),
            prediction=None,
            movie_name=None,
            filled_stars=0,
            empty_stars=5
        )

if __name__ == "__main__":
    app.run(debug=True)
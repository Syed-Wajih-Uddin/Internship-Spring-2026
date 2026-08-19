# Movie Rating Prediction Using Machine Learning

## Overview

Movie Rating Prediction is a Machine Learning project that predicts how a user is likely to rate a movie they have not watched yet. The project uses the MovieLens Latest Small Dataset and a **Gradient Boosting Regressor** to estimate user ratings based on user and movie information.

The project includes a **Flask web application** that allows users to select a User ID and a Movie Title to predict the expected movie rating.

---

## Features

- Predict movie ratings using Machine Learning
- User-friendly Flask web application
- Data preprocessing and feature engineering
- Multiple regression model comparison
- Automatic best model selection
- Model persistence using Joblib
- Movie selection through dropdown lists
- Displays predicted rating with star representation
- Responsive web interface

---

## Technologies Used

### Programming Language

- Python

### Machine Learning

- Scikit-learn
- Pandas
- NumPy
- Joblib

### Web Development

- Flask
- HTML5
- CSS3
- JavaScript

---

## Dataset

**Dataset:** MovieLens Latest Small Dataset

Files used:

- movies.csv
- ratings.csv

Dataset Statistics:

| Item | Value |
|------|-------:|
| Total Ratings | 100,836 |
| Total Users | 610 |
| Total Movies | 9,724 |

---

## Machine Learning Workflow

1. Load Dataset
2. Merge Movies and Ratings
3. Data Cleaning
4. Remove Duplicate Records
5. Encode User IDs
6. Encode Movie IDs
7. Split Training and Testing Data
8. Train Multiple Models
9. Evaluate Model Performance
10. Save the Best Model
11. Deploy with Flask

---

## Models Compared

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

---

## Best Model

**Gradient Boosting Regressor**

### Performance Metrics

| Metric | Value |
|---------|-------:|
| MAE | 0.7761 |
| MSE | 0.9697 |
| RMSE | 0.9847 |
| R² Score | 0.1185 |
---
### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run the Application

```bash
python app.py
```

Open your browser and visit:

```
http://127.0.0.1:5000
```

---

## How to Use

1. Launch the Flask application.
2. Select a User ID.
3. Select a Movie.
4. Click **Predict Rating**.
5. View the predicted rating and star representation.

---

## Evaluation Metrics

The following evaluation metrics were used:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

---
## Future Improvements

- Collaborative Filtering
- Hybrid Recommendation System
- Deep Learning Models
- Movie Poster Integration
- Searchable Movie Dropdown
- User Authentication
- Personalized Recommendations
- Cloud Deployment

---

## Requirements

- Python 3.10+
- Flask
- Pandas
- NumPy
- Scikit-learn
- Joblib

Install manually if needed:

```bash
pip install flask pandas numpy scikit-learn joblib
```
---
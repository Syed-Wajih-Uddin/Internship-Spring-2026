# Customer Segmentation Using K-Means Clustering

## Overview

Customer Segmentation is a Machine Learning project that groups customers into different segments based on their purchasing behavior. The project applies the **K-Means Clustering** algorithm to identify similar customer groups using demographic and spending information. A Flask-based web application allows users to enter customer details and instantly predict the appropriate customer segment along with a business recommendation.

---

## Features

* Customer data preprocessing
* Data visualization and exploratory data analysis (EDA)
* Feature scaling using StandardScaler
* Customer segmentation using K-Means Clustering
* Elbow Method for selecting the number of clusters
* Cluster evaluation using:

  * Inertia (WCSS)
  * Silhouette Score
  * Davies-Bouldin Index
  * Calinski-Harabasz Score
* Interactive Flask web application
* Business recommendations for each customer segment

---

## Technologies Used

* Python
* Flask
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Joblib
* HTML
* CSS
* JavaScript

---

## Dataset

**Dataset Name:** Mall Customers Dataset

The dataset contains customer information including:

* Gender
* Age
* Annual Income (k$)
* Spending Score (1–100)

---

## Project Structure

```text
Customer-Segmentation/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── Mall_Customers.csv
│   └── customer_segments.csv
│
├── models/
│   ├── kmeans_model.pkl
│   └── scaler.pkl
│
├── notebooks/
│   └── customer_segmentation.ipynb
│
└── templates/
    └── index.html
```

---

## Machine Learning Workflow

1. Load the customer dataset.
2. Perform data preprocessing.
3. Encode categorical variables.
4. Scale numerical features using StandardScaler.
5. Determine the optimal number of clusters using the Elbow Method.
6. Train the K-Means clustering model.
7. Assign a cluster to each customer.
8. Visualize customer segments.
9. Save the trained model and scaler.
10. Deploy the model using Flask.

---

## Customer Segments

### VIP Customers

* High income
* High spending
* Recommendation: Offer premium memberships, loyalty rewards, and exclusive discounts.

### Wealthy but Low Spenders

* High income
* Low spending
* Recommendation: Provide personalized offers and promotional discounts.

### Middle-Aged Female Customers

* Moderate income
* Moderate spending
* Recommendation: Promote household products and seasonal offers.

### Young Active Shoppers

* Moderate income
* High spending
* Recommendation: Offer trendy products, student discounts, and attractive promotional offers.

### Older Male Customers

* Average income
* Lower spending
* Recommendation: Recommend essential products and loyalty benefits.

---

## Model Evaluation

| Metric                  |  Value |
| ----------------------- | -----: |
| Number of Clusters      |      5 |
| Inertia (WCSS)          | 331.31 |
| Silhouette Score        | 0.3041 |
| Davies-Bouldin Index    | 1.1672 |
| Calinski-Harabasz Score |  68.96 |

---

## Installation

Install the required packages:

```bash
pip install -r requirements.txt
```

Run the Flask application:

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

---

## Future Improvements

* Support additional customer attributes.
* Compare K-Means with other clustering algorithms.
* Interactive analytics dashboard.
* Cloud deployment.
* Database integration.

---

## Learning Outcomes

This project demonstrates:

* Data preprocessing
* Exploratory Data Analysis (EDA)
* Feature scaling
* Unsupervised Machine Learning
* K-Means Clustering
* Model evaluation
* Data visualization
* Flask web application development
* Machine Learning model deployment

---

## Author
**Syed Wajih Uddin**
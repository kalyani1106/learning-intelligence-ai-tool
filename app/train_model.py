import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
from preprocess import load_data, preprocess_data

# Load and preprocess data
df = load_data("../sample_data/input.csv")
df = preprocess_data(df)

# Features (you can add more if you want)
X = df[['avg_score', 'total_time']]
y = df['target']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Logistic Regression model
model = LogisticRegression()
model.fit(X_train, y_train)

# Predict on test set
y_pred = model.predict(X_test)
print("Test Accuracy:", accuracy_score(y_test, y_pred))

# Save trained model
joblib.dump(model, "../model/completion_model.pkl")
print("Model saved successfully!")

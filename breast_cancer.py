import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# Loading the dataset
cancer = load_breast_cancer()
X = cancer.data
y = cancer.target
print("Target Names:", cancer.target_names)

# train-test split method
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(X_train.shape, y_train.shape)
print(X_test.shape, y_test.shape)

# logistic regression model used
model = LogisticRegression(max_iter=5000)
model.fit(X_train, y_train)

# 4. Predict on test data
y_pred = model.predict(X_test)
print("Actual Values:", y_test)
print("Predicted Values:", y_pred)

# 5. Check accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

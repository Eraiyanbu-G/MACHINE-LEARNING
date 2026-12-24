import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

iris = load_iris()

X = iris.data
y = iris.target

# features and target values
print("Features: ", X[5])
print("Target: ", y[5])
print("Flower names:", iris.target_names)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(X_train.shape, y_train.shape)
print(X_test.shape, y_test.shape)

# training the model using Decision Tree Classifier
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# making predictions
y_pred = model.predict(X_test)
print("Actual Values:", y_test)
print("Predicted Values:", y_pred)

# calculating accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

df = pd.read_csv('credit_card_svm_80_accuracy.csv')

X = df.drop(columns=['Fraud']).values
y = df['Fraud'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

mean = np.mean(X_train, axis=0)
std = np.std(X_train, axis=0)

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

n, d = X_train.shape
eta = 0.001
C = 1.0
epochs = 1000

w = np.zeros(d)
b = 0.0

for epoch in range(epochs):
    for i in range(n):
        if y_train[i] * (np.dot(w, X_train[i]) + b) < 1:
            w = w - eta * (2 * w - C * y_train[i] * X_train[i])
            b = b + eta * C * y_train[i]
        else:
            w = w - eta * (2 * w)

pred_val = np.dot(X_test, w) + b
y_pred = np.where(pred_val < 0, -1, 1)

i = 1

for pred in y_pred:
    if pred == 1:
        print(i, " is a fraud transaction")
    else:
        print(i, " is not a fraud transaction")

    i += 1

accuracy = accuracy_score(y_test, y_pred)

print(f"Weights: {w}")
print(f"Bias: {b}")
print(f"Test Accuracy: {accuracy * 100:.2f}%")


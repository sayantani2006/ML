import math
import pandas as pd
import numpy as np

df = pd.read_csv("car_dataset.csv")

X1 = df["Age"]
X2 = df["Milage"]
X3 = df["Engine"]
Y = df["Price"]

X = [2, 3, 1]
K = 3

distances = []

for i in range(len(df)):
    d = math.sqrt((X[0] - X1[i]) ** 2 +(X[1] - X2[i]) ** 2 +(X[2] - X3[i]) ** 2)
    distances.append(d)

nearest_indexes = np.argsort(distances)[:K]

prices = []

for index in nearest_indexes:
    print("Car:", df["Car"][index],"Distance:", round(distances[index], 2),"Price:", Y[index]*100000)
    prices.append(Y[index])

predicted_price = np.mean(prices)

print("Predicted Price =", predicted_price*100000)

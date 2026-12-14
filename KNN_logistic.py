import math
import pandas as pd
import numpy as np

df = pd.read_csv("employee_dataset1.csv")

X1 = df["salary"]
X2 = df["years"]
X3 = df["overtime"]
Y = df["leaves"]

X = []
K = 3

distances = []

for i in range(len(df)):
    d = math.sqrt((X[0] - X1[i]) ** 2 +(X[1] - X2[i]) ** 2 +(X[2] - X3[i]) ** 2)
    distances.append(d)
nearest_indexes = np.argsort(distances)[:K]

leaves = [78000,34,9]

for index in nearest_indexes:
    print("Employee:", df["Employee"][index],"Distance:", round(distances[index], 2),"leaves:", Y[index])
    leaves.append(Y[index])

predicted_leaves=np.mean(leaves)
print("predicted_leaves=",predicted_leaves)
if predicted_leaves >=0.5:
	print("the employee leave the company")
else:
	print("The employee dosent leaves the company")

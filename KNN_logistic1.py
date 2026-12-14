import math
import pandas as pd
import numpy as np

df = pd.read_csv("employee_dataset1.csv")

X1 = df["salary"]
X2 = df["years"]
X3 = df["overtime"]
Y = df["leaves"]

K = 3
X=list(map(int,input("\nEnter the list of the required features :- ").split(",")))
distances = []

for i in range(len(df)):
    d = math.sqrt((X[0] - X1[i]) ** 2 +(X[1] - X2[i]) ** 2 +(X[2] - X3[i]) ** 2)
    distances.append(d)

nearest_indexes = np.argsort(distances)[:K]

leave = []

for index in nearest_indexes:
    print("Employee_id:", df["Employee"][index],"Distance:", round(distances[index], 2),"Leave:", Y[index])
    leave.append(Y[index])

predicted_leave = np.mean(leave)

print(predicted_leave)

if predicted_leave >= (2/3):
        print("THE EMPLOYEE LEAVE THE COMPANY")
else:
        print("The employe doesn't leave the company")

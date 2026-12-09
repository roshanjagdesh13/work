
# ============================================================
# IMPORT LIBRARIES
# ============================================================

import heapq
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score


# ============================================================
# TASK 05 - CAMPUS NAVIGATION SYSTEM
# BFS, DFS AND UCS
# ============================================================

# Q1 - Create Graph

campus = {
    'Gate': [('Admin', 2), ('Library', 5)],
    'Admin': [('Lab', 3), ('Cafeteria', 6)],
    'Library': [('Cafeteria', 2), ('Hostel', 4)],
    'Lab': [('Classroom', 5)],
    'Cafeteria': [('Classroom', 2)],
    'Hostel': [('Classroom', 1)],
    'Classroom': []
}


# Q2 - Implement BFS

def bfs(graph, start, goal):

    queue = [(start, [start])]
    visited = []
    order = []

    while queue:

        node, path = queue.pop(0)

        if node not in visited:

            visited.append(node)
            order.append(node)

            if node == goal:
                return path, order

            for neighbor, cost in graph[node]:

                if neighbor not in visited:
                    queue.append((neighbor, path + [neighbor]))

    return None, order


# Q3 - Implement DFS

def dfs(graph, start, goal):

    stack = [(start, [start])]
    visited = []
    order = []

    while stack:

        node, path = stack.pop()

        if node not in visited:

            visited.append(node)
            order.append(node)

            if node == goal:
                return path, order

            for neighbor, cost in reversed(graph[node]):

                if neighbor not in visited:
                    stack.append((neighbor, path + [neighbor]))

    return None, order


# Q4 - Implement UCS

def ucs(graph, start, goal):

    pq = [(0, start, [start])]
    best_cost = {start: 0}
    order = []

    while pq:

        cost, node, path = heapq.heappop(pq)

        if cost != best_cost[node]:
            continue

        order.append(node)

        if node == goal:
            return path, cost, order

        for neighbor, weight in graph[node]:

            new_cost = cost + weight

            if new_cost < best_cost.get(neighbor, float('inf')):

                best_cost[neighbor] = new_cost

                heapq.heappush(
                    pq,
                    (new_cost, neighbor, path + [neighbor])
                )

    return None, 0, order


# Q5 - Run Campus Navigation

print("\n========== TASK 05 ==========")

start = input("Enter starting location: ").strip().title()
goal = input("Enter destination: ").strip().title()

if start not in campus or goal not in campus:

    print("Invalid location")

else:

    path, order = bfs(campus, start, goal)

    print("\nBFS Path:")
    print(" -> ".join(path) if path else "No path found")

    print("BFS Traversal:", order)

    path, order = dfs(campus, start, goal)

    print("\nDFS Path:")
    print(" -> ".join(path) if path else "No path found")

    print("DFS Traversal:", order)

    path, cost, order = ucs(campus, start, goal)

    print("\nUCS Path:")
    print(" -> ".join(path) if path else "No path found")

    if path:
        print("Total Cost:", cost)

    print("UCS Traversal:", order)


# ============================================================
# TASK 06 - GREEDY BEST FIRST SEARCH AND A*
# ============================================================


# Q1 - Emergency Ambulance Routing (GBFS)

ambulance_graph = {
    'S': [('A', 4), ('B', 3)],
    'A': [('C', 5), ('D', 2)],
    'B': [('D', 4), ('E', 3)],
    'C': [('G', 3)],
    'D': [('G', 6), ('E', 2)],
    'E': [('G', 2)],
    'G': []
}

ambulance_h = {
    'S': 8,
    'A': 6,
    'B': 5,
    'C': 3,
    'D': 4,
    'E': 2,
    'G': 0
}


# Q2 - Implement Greedy Best First Search

def greedy(graph, h, start, goal):

    pq = [(h[start], 0, start, [start], 0)]
    visited = []
    counter = 1

    while pq:

        heuristic, order_no, node, path, cost = heapq.heappop(pq)

        if node not in visited:

            visited.append(node)

            if node == goal:
                return path, cost

            for neighbor, weight in graph[node]:

                if neighbor not in visited:

                    new_cost = cost + weight

                    heapq.heappush(
                        pq,
                        (h[neighbor], counter, neighbor,
                         path + [neighbor], new_cost)
                    )

                    counter += 1

    return None, 0


# Q3 - Run GBFS

print("\n========== TASK 06 - GBFS ==========")

path, cost = greedy(ambulance_graph, ambulance_h, 'S', 'G')

print("GBFS Path:")
print(" -> ".join(path) if path else "No path found")

print("Total Cost:", cost)


# Q4 - Delivery Robot Warehouse (A*)

warehouse_graph = {
    'S': [('A', 2), ('B', 5)],
    'A': [('C', 2), ('D', 4)],
    'B': [('D', 1), ('E', 3)],
    'C': [('D', 1), ('G', 7)],
    'D': [('G', 3)],
    'E': [('G', 2)],
    'G': []
}

warehouse_h = {
    'S': 7,
    'A': 6,
    'B': 4,
    'C': 5,
    'D': 3,
    'E': 2,
    'G': 0
}


# Q5 - Implement A* Search

def astar(graph, h, start, goal):

    pq = [(h[start], 0, 0, start, [start])]

    best_cost = {start: 0}
    counter = 1

    while pq:

        f, order_no, cost, node, path = heapq.heappop(pq)

        if cost != best_cost[node]:
            continue

        if node == goal:
            return path, cost

        for neighbor, weight in graph[node]:

            new_cost = cost + weight

            if new_cost < best_cost.get(neighbor, float('inf')):

                best_cost[neighbor] = new_cost

                new_f = new_cost + h[neighbor]

                heapq.heappush(
                    pq,
                    (new_f, counter, new_cost,
                     neighbor, path + [neighbor])
                )

                counter += 1

    return None, 0


# Q6 - Run A*

print("\n========== TASK 06 - A* ==========")

path, cost = astar(warehouse_graph, warehouse_h, 'S', 'G')

print("A* Path:")
print(" -> ".join(path) if path else "No path found")

print("Total Cost:", cost)


# ============================================================
# TASK 07 - EMPLOYEE PROMOTION PREDICTION
# ============================================================


# Q1 - Create Dataset

print("\n========== TASK 07 ==========")

data = {

    "Age": [25, 32, 41, 29, 38, 45, 27, 35, 50, 31,
            43, 26, 39, 34, 48, 30, 37, 28, 44, 33,
            40, 24, 36, 47, 29, 42, 31, 52, 27, 38],

    "Salary": [35000, 52000, 78000, 41000, 66000, 85000,
               38000, 60000, 95000, 47000, 72000, 33000,
               70000, 55000, 90000, 45000, 64000, 40000,
               80000, 50000, 75000, 30000, 58000, 88000,
               43000, 76000, 49000, 98000, 36000, 62000],

    "Department": ["HR", "IT", "Finance", "Sales", "IT",
                   "Finance", "HR", "Sales", "IT", "HR",
                   "Sales", "IT", "Finance", "HR", "Sales",
                   "IT", "HR", "Finance", "IT", "Sales",
                   "HR", "Sales", "Finance", "HR", "IT",
                   "Sales", "Finance", "Finance", "Sales", "IT"],

    "Experience": [2, 7, 15, 4, 11, 20, 3, 9, 25, 6,
                   16, 1, 13, 8, 22, 5, 12, 3, 18, 7,
                   14, 1, 10, 21, 4, 15, 6, 27, 2, 12],

    "Promoted": ["No", "Yes", "Yes", "No", "Yes", "Yes",
                 "No", "No", "Yes", "No", "Yes", "No",
                 "Yes", "Yes", "Yes", "No", "Yes", "No",
                 "Yes", "No", "Yes", "No", "Yes", "Yes",
                 "No", "Yes", "No", "Yes", "No", "Yes"]
}

df = pd.DataFrame(data)

print(df)


# Q2 - Separate Features and Target

X = df[["Age", "Salary", "Department", "Experience"]]

y = df["Promoted"]

print("\nX Shape:", X.shape)


# Q3 - Convert Target

y = y.map({"No": 0, "Yes": 1})

print("\nConverted Target:")
print(y)


# Q4 - Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

print("\nTraining Rows:", len(X_train))
print("Testing Rows:", len(X_test))


# Q5 - Manual One Hot Encoding

def one_hot(dept):

    departments = ["Finance", "HR", "IT", "Sales"]

    result = []

    for d in departments:

        if dept == d:
            result.append(1)
        else:
            result.append(0)

    return result


train_dept = np.array([
    one_hot(d) for d in X_train["Department"]
])

test_dept = np.array([
    one_hot(d) for d in X_test["Department"]
])

print("\nTraining Department Shape:", train_dept.shape)
print("Testing Department Shape:", test_dept.shape)


# Q6 - Manual Z Score Normalization

num_cols = ["Age", "Salary", "Experience"]

mean = X_train[num_cols].mean()

std = X_train[num_cols].std(ddof=0)

print("\nMean:")
print(mean)

print("\nStandard Deviation:")
print(std)

X_train_scaled = (X_train[num_cols] - mean) / std

X_test_scaled = (X_test[num_cols] - mean) / std

print("\nScaled Training Data:")
print(X_train_scaled)

print("\nScaled Testing Data:")
print(X_test_scaled)


# Q7 - Convert to NumPy and Reshape

train_age = X_train_scaled["Age"].to_numpy().reshape(-1, 1)

train_salary = X_train_scaled["Salary"].to_numpy().reshape(-1, 1)

train_exp = X_train_scaled["Experience"].to_numpy().reshape(-1, 1)

test_age = X_test_scaled["Age"].to_numpy().reshape(-1, 1)

test_salary = X_test_scaled["Salary"].to_numpy().reshape(-1, 1)

test_exp = X_test_scaled["Experience"].to_numpy().reshape(-1, 1)


# Combine Numerical and One Hot Columns

X_train_final = np.hstack((
    train_age,
    train_salary,
    train_exp,
    train_dept
))

X_test_final = np.hstack((
    test_age,
    test_salary,
    test_exp,
    test_dept
))

print("\nFinal Training Shape:", X_train_final.shape)
print("Final Testing Shape:", X_test_final.shape)


# Q8 - Train Three Models and Compare

model1 = LogisticRegression()

model2 = KNeighborsClassifier(n_neighbors=3)

model3 = DecisionTreeClassifier(random_state=42)

models = [
    model1,
    model2,
    model3
]

names = [
    "Logistic Regression",
    "KNN",
    "Decision Tree"
]

results = []

print("\n========== MODEL COMPARISON ==========")

for model, name in zip(models, names):

    model.fit(X_train_final, y_train)

    prediction = model.predict(X_test_final)

    accuracy = accuracy_score(y_test, prediction)

    f1 = f1_score(y_test, prediction, zero_division=0)

    results.append((name, model, accuracy, f1))

    print("\nModel:", name)

    print("Accuracy:", accuracy)

    print("F1 Score:", f1)


# Select Best Model
# Highest Accuracy, then Highest F1 Score

best_result = max(
    results,
    key=lambda x: (x[2], x[3])
)

best_name = best_result[0]
best_model = best_result[1]

print("\nBest Model:", best_name)

print("Best Accuracy:", best_result[2])

print("Best F1 Score:", best_result[3])


# Q9 - Predict New Employees

new_employees = pd.DataFrame({

    "Age": [30, 46, 35],

    "Salary": [42000, 87000, 63000],

    "Department": ["Sales", "IT", "HR"],

    "Experience": [3, 19, 11]
})


# Apply Same Z Score Normalization

new_scaled = (new_employees[num_cols] - mean) / std


# Apply Same One Hot Encoding

new_dept = np.array([
    one_hot(d) for d in new_employees["Department"]
])


# Convert and Reshape

new_age = new_scaled["Age"].to_numpy().reshape(-1, 1)

new_salary = new_scaled["Salary"].to_numpy().reshape(-1, 1)

new_exp = new_scaled["Experience"].to_numpy().reshape(-1, 1)


# Combine All Features

new_final = np.hstack((
    new_age,
    new_salary,
    new_exp,
    new_dept
))


# Predict Using Best Model

predictions = best_model.predict(new_final)


# Display Final Results

print("\n========== NEW EMPLOYEE PREDICTIONS ==========")

for i in range(len(predictions)):

    if predictions[i] == 1:
        result = "Yes"
    else:
        result = "No"

    print("Employee", chr(65+i), ":", result)


print("\n========== ALL THREE LAB TASKS COMPLETED ==========")



# next tasks

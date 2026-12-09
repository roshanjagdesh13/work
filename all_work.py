# ==================== TASK 05 START ====================
import heapq

# Concepts: Graph Representation, Breadth-First Search (BFS), Depth-First Search (DFS), Uniform Cost Search (UCS)
campus = {
    'Gate': [('Admin', 2), ('Library', 5)],
    'Admin': [('Lab', 3), ('Cafeteria', 6)],
    'Library': [('Cafeteria', 2), ('Hostel', 4)],
    'Lab': [('Classroom', 5)],
    'Cafeteria': [('Classroom', 2)],
    'Hostel': [('Classroom', 1)],
    'Classroom': []
}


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


# Task 05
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

# ==================== TASK 05 END ====================


# ==================== TASK 06 START ====================
import heapq

# Concepts: Greedy Best-First Search (GBFS), Heuristic Search, A* Search, Path Cost and Heuristic Function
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


# Task 06
print("\n========== TASK 06 - GBFS ==========")

path, cost = greedy(ambulance_graph, ambulance_h, 'S', 'G')

print("GBFS Path:")
print(" -> ".join(path) if path else "No path found")

print("Total Cost:", cost)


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


print("\n========== TASK 06 - A* ==========")

path, cost = astar(warehouse_graph, warehouse_h, 'S', 'G')

print("A* Path:")
print(" -> ".join(path) if path else "No path found")

print("Total Cost:", cost)

# ==================== TASK 06 END ====================


# Task 07
# ==================== TASK 07 START ====================
import pandas as pd
import numpy as np
import tkinter as tk
from tkinter import filedialog

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score

def load_csv(message):
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    file_path = filedialog.askopenfilename(
        title=message,
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
    )
    root.destroy()

    if not file_path:
        raise SystemExit("No CSV file selected. Program stopped.")

    try:
        return pd.read_csv(file_path)
    except Exception as error:
        raise SystemExit(f"Could not read the selected CSV file: {error}")


# Concepts: Supervised Learning, Data Preprocessing, Train-Test Split, One-Hot Encoding, Z-Score Normalization, Logistic Regression, KNN Classification, Decision Tree, Accuracy and F1 Score
print("\n========== TASK 07 ==========")

df = load_csv("Select the Employee Promotion CSV file")

print(df)


X = df[["Age", "Salary", "Department", "Experience"]]

y = df["Promoted"]

print("\nX Shape:", X.shape)


y = y.map({"No": 0, "Yes": 1})

print("\nConverted Target:")
print(y)


X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

print("\nTraining Rows:", len(X_train))
print("Testing Rows:", len(X_test))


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


train_age = X_train_scaled["Age"].to_numpy().reshape(-1, 1)

train_salary = X_train_scaled["Salary"].to_numpy().reshape(-1, 1)

train_exp = X_train_scaled["Experience"].to_numpy().reshape(-1, 1)

test_age = X_test_scaled["Age"].to_numpy().reshape(-1, 1)

test_salary = X_test_scaled["Salary"].to_numpy().reshape(-1, 1)

test_exp = X_test_scaled["Experience"].to_numpy().reshape(-1, 1)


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


best_result = max(
    results,
    key=lambda x: (x[2], x[3])
)

best_name = best_result[0]
best_model = best_result[1]

print("\nBest Model:", best_name)

print("Best Accuracy:", best_result[2])

print("Best F1 Score:", best_result[3])


new_employees = pd.DataFrame({

    "Age": [30, 46, 35],

    "Salary": [42000, 87000, 63000],

    "Department": ["Sales", "IT", "HR"],

    "Experience": [3, 19, 11]
})


new_scaled = (new_employees[num_cols] - mean) / std


new_dept = np.array([
    one_hot(d) for d in new_employees["Department"]
])


new_age = new_scaled["Age"].to_numpy().reshape(-1, 1)

new_salary = new_scaled["Salary"].to_numpy().reshape(-1, 1)

new_exp = new_scaled["Experience"].to_numpy().reshape(-1, 1)


new_final = np.hstack((
    new_age,
    new_salary,
    new_exp,
    new_dept
))


predictions = best_model.predict(new_final)


print("\n========== NEW EMPLOYEE PREDICTIONS ==========")

for i in range(len(predictions)):

    if predictions[i] == 1:
        result = "Yes"
    else:
        result = "No"

    print("Employee", chr(65+i), ":", result)


print("\n========== ALL THREE LAB TASKS COMPLETED ==========")

# ==================== TASK 07 END ====================


# Task 1
# ==================== OUTLIER DETECTION TASK START ====================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog

def load_csv(message):
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    file_path = filedialog.askopenfilename(
        title=message,
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
    )
    root.destroy()

    if not file_path:
        raise SystemExit("No CSV file selected. Program stopped.")

    try:
        return pd.read_csv(file_path)
    except Exception as error:
        raise SystemExit(f"Could not read the selected CSV file: {error}")


# Concepts: Exploratory Data Analysis, IQR Method, Z-Score Method, Outlier Removal and Boxplots
df = load_csv("Select the Student Performance Outliers CSV file")


print("\nFirst 10 Rows:")
print(df.head(10))


print("\nDataset Shape:")
print(df.shape)


print("\nDataset Description:")
print(df.describe())


numeric_columns = df.select_dtypes(include=np.number).columns


print("\n========== IQR METHOD ==========")

iqr_outliers = []

for column in numeric_columns:

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    print("\nColumn:", column)
    print("Q1:", Q1)
    print("Q3:", Q3)
    print("IQR:", IQR)
    print("Lower Bound:", lower_bound)
    print("Upper Bound:", upper_bound)

    outliers = df[
        (df[column] < lower_bound) |
        (df[column] > upper_bound)
    ]

    print("Outliers:")
    print(outliers)

    iqr_outliers.append(
        (df[column] < lower_bound) |
        (df[column] > upper_bound)
    )


iqr_mask = pd.concat(iqr_outliers, axis=1).any(axis=1)


df_iqr = df[~iqr_mask]

print("\nDataset After IQR Removal:")
print(df_iqr.shape)


print("\n========== Z-SCORE METHOD ==========")

zscore_outliers = []

for column in numeric_columns:

    mean = df[column].mean()
    std = df[column].std(ddof=0)

    if std == 0:
        z_score = pd.Series(0, index=df.index)
    else:
        z_score = (df[column] - mean) / std

    outliers = df[abs(z_score) > 3]

    print("\nColumn:", column)
    print("Z-Score Outliers:")
    print(outliers)

    zscore_outliers.append(abs(z_score) > 3)


zscore_mask = pd.concat(zscore_outliers, axis=1).any(axis=1)


df_zscore = df[~zscore_mask]

print("\nDataset After Z-Score Removal:")
print(df_zscore.shape)


for column in numeric_columns:

    plt.figure(figsize=(10, 5))

    plt.subplot(1, 3, 1)
    plt.boxplot(df[column])
    plt.title("Before Removal")

    plt.subplot(1, 3, 2)
    plt.boxplot(df_iqr[column])
    plt.title("After IQR")

    plt.subplot(1, 3, 3)
    plt.boxplot(df_zscore[column])
    plt.title("After Z-Score")

    plt.suptitle(column)
    plt.tight_layout()
    plt.show()

# ==================== OUTLIER DETECTION TASK END ====================


# Task 2
# ==================== KNN REGRESSION TASK START ====================
import pandas as pd
import tkinter as tk
from tkinter import filedialog

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def load_csv(message):
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    file_path = filedialog.askopenfilename(
        title=message,
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
    )
    root.destroy()

    if not file_path:
        raise SystemExit("No CSV file selected. Program stopped.")

    try:
        return pd.read_csv(file_path)
    except Exception as error:
        raise SystemExit(f"Could not read the selected CSV file: {error}")


# Concepts: Train-Test Split, Standard Scaling, K-Nearest Neighbors Regression and Prediction
reg_df = load_csv("Select the KNN Regression CSV file")


X = reg_df[["Study Hours per Day", "Assignments Submitted"]]


y = reg_df["Marks"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


reg_model = make_pipeline(
    StandardScaler(),
    KNeighborsRegressor(n_neighbors=3)
)


reg_model.fit(X_train, y_train)


y_pred = reg_model.predict(X_test)


print("\n========== KNN REGRESSION ==========")

results = pd.DataFrame({
    "Actual Marks": y_test.values,
    "Predicted Marks": y_pred
})

print(results)


new_student = pd.DataFrame(
    [[4, 8]],
    columns=["Study Hours per Day", "Assignments Submitted"]
)

new_prediction = reg_model.predict(new_student)

print("\nPredicted Marks for New Student:")
print(new_prediction[0])

# ==================== KNN REGRESSION TASK END ====================


# Task 3
# ==================== KNN CLASSIFICATION TASK START ====================
import pandas as pd
import tkinter as tk
from tkinter import filedialog

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

def load_csv(message):
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    file_path = filedialog.askopenfilename(
        title=message,
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
    )
    root.destroy()

    if not file_path:
        raise SystemExit("No CSV file selected. Program stopped.")

    try:
        return pd.read_csv(file_path)
    except Exception as error:
        raise SystemExit(f"Could not read the selected CSV file: {error}")


# Concepts: Train-Test Split, Standard Scaling, K-Nearest Neighbors Classification, Accuracy and Prediction
class_df = load_csv("Select the KNN Classification CSV file")


X = class_df[["Study Hours per Day", "Assignments Submitted"]]


y = class_df["Result"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


class_model = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=3)
)


class_model.fit(X_train, y_train)


class_pred = class_model.predict(X_test)


print("\n========== KNN CLASSIFICATION ==========")

results = pd.DataFrame({
    "Actual Result": y_test.values,
    "Predicted Result": class_pred
})

print(results)


accuracy = accuracy_score(y_test, class_pred)

print("\nModel Accuracy:", accuracy * 100, "%")


new_student = pd.DataFrame(
    [[4, 8]],
    columns=["Study Hours per Day", "Assignments Submitted"]
)

new_result = class_model.predict(new_student)

print("\nPredicted Result for New Student:")
print(new_result[0])

# ==================== KNN CLASSIFICATION TASK END ====================


# Task 1
# ==================== LAB 1 - TASK 1 START ====================
import pandas as pd
import tkinter as tk
from tkinter import filedialog

def load_csv(message):
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    file_path = filedialog.askopenfilename(
        title=message,
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
    )
    root.destroy()

    if not file_path:
        raise SystemExit("No CSV file selected. Program stopped.")

    try:
        return pd.read_csv(file_path)
    except Exception as error:
        raise SystemExit(f"Could not read the selected CSV file: {error}")


# Concepts: Feature Engineering, Feature Categorization and Derived Features
df = load_csv("Select the Student Performance Analysis CSV file")

df["Study_Category"] = df["Study_Hours"].apply(
    lambda x: "High" if x >= 5 else "Low"
)

df["Attendance_Category"] = df["Attendance"].apply(
    lambda x: "Good" if x >= 75 else "Poor"
)

df["Total_Performance"] = df["Previous_Marks"] + df["Attendance"]

print("\nTask 1: Updated Dataset")
print(df)

# ==================== LAB 1 - TASK 1 END ====================


# ==================== LAB 1 - TASK 2 START ====================
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# Concepts: Label Encoding, Train-Test Split and Decision Tree Classification
le = LabelEncoder()
df["Result"] = le.fit_transform(df["Result"])

X = df[["Study_Hours", "Attendance"]]
y = df["Result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nTask 2: Decision Tree Classification")
print("Actual Results:", le.inverse_transform(y_test))
print("Predicted Results:", le.inverse_transform(y_pred))

# ==================== LAB 1 - TASK 2 END ====================


# ==================== LAB 1 - TASK 3 START ====================
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score

# Concepts: Confusion Matrix, True Positive, True Negative, False Positive, False Negative and Accuracy
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=le.classes_,
    yticklabels=le.classes_
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

TN, FP, FN, TP = cm.ravel()

print("\nTask 3: Confusion Matrix")
print(cm)

print("True Positive (TP):", TP)
print("True Negative (TN):", TN)
print("False Positive (FP):", FP)
print("False Negative (FN):", FN)

correct = TP + TN
incorrect = FP + FN

print("Correctly Classified:", correct)
print("Incorrectly Classified:", incorrect)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy * 100, "%")

# ==================== LAB 1 - TASK 3 END ====================


# Task 1
# ==================== LAB 2 - TASK 1 START ====================
import pandas as pd
import numpy as np
import tkinter as tk
from tkinter import filedialog

def load_csv(message):
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    file_path = filedialog.askopenfilename(
        title=message,
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
    )
    root.destroy()

    if not file_path:
        raise SystemExit("No CSV file selected. Program stopped.")

    try:
        return pd.read_csv(file_path)
    except Exception as error:
        raise SystemExit(f"Could not read the selected CSV file: {error}")


# Concepts: K-Means Clustering, Random Centroid Initialization, Euclidean Distance, Cluster Assignment, Centroid Update, Convergence, WCSS and Cluster Interpretation
gym_df = load_csv("Select the Gym Customer Segmentation CSV file")

X = gym_df[["Exercise_Hours", "Calories_Burned"]].values

K = 3

np.random.seed(42)

indices = np.random.choice(len(X), K, replace=False)

centroids = X[indices].astype(float)

print("\nTask 1: Initial Centroids")
print(centroids)


previous_labels = None

for iteration in range(100):

    distances = np.linalg.norm(
        X[:, np.newaxis, :] - centroids[np.newaxis, :, :],
        axis=2
    )

    print("\nIteration:", iteration + 1)
    print("Euclidean Distances:")
    print(np.round(distances, 2))

    labels = np.argmin(distances, axis=1)

    print("Cluster Assignments:")
    print(labels)

    if previous_labels is not None and np.array_equal(labels, previous_labels):
        break

    previous_labels = labels.copy()


    for i in range(K):

        cluster_points = X[labels == i]

        if len(cluster_points) > 0:
            centroids[i] = cluster_points.mean(axis=0)


distances = np.linalg.norm(
    X[:, np.newaxis, :] - centroids[np.newaxis, :, :],
    axis=2
)

labels = np.argmin(distances, axis=1)

gym_df["Cluster"] = labels

print("\nFinal Centroids:")
print(centroids)

print("\nFinal Cluster Assignments:")
print(gym_df)


wcss = 0

for i in range(K):

    cluster_points = X[labels == i]

    if len(cluster_points) > 0:

        wcss += np.sum(
            (cluster_points - centroids[i]) ** 2
        )

print("\nWCSS:", wcss)


cluster_means = gym_df.groupby("Cluster")[
    ["Exercise_Hours", "Calories_Burned"]
].mean()

sorted_clusters = cluster_means["Exercise_Hours"].sort_values().index

activity_names = [
    "Low Activity",
    "Moderate Activity",
    "High Activity"
]

cluster_map = {
    cluster: activity_names[i]
    for i, cluster in enumerate(sorted_clusters)
}

gym_df["Activity_Category"] = gym_df["Cluster"].map(cluster_map)

print("\nCluster Interpretation:")
print(cluster_means)

print("\nFinal Gym Segmentation:")
print(gym_df)

# ==================== LAB 2 - TASK 1 END ====================

# ============================================================
# LAB 1: STUDENT PERFORMANCE ANALYSIS
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, accuracy_score


# ---------------- TASK 1: Feature Engineering ----------------

data = {
    "Study_Hours": [2, 5, 1, 7, 3, 8, 4, 6, 2, 9, 5, 1],
    "Attendance": [50, 85, 40, 95, 65, 90, 70, 80, 55, 98, 75, 30],
    "Previous_Marks": [40, 70, 30, 85, 50, 90, 60, 75, 45, 95, 65, 25],
    "Result": ["Fail", "Pass", "Fail", "Pass", "Fail", "Pass",
               "Pass", "Pass", "Fail", "Pass", "Pass", "Fail"]
}

df = pd.DataFrame(data)

df["Study_Category"] = df["Study_Hours"].apply(
    lambda x: "High" if x >= 5 else "Low"
)

df["Attendance_Category"] = df["Attendance"].apply(
    lambda x: "Good" if x >= 75 else "Poor"
)

df["Total_Performance"] = df["Previous_Marks"] + df["Attendance"]

print("\nTask 1: Updated Dataset")
print(df)


# ---------------- TASK 2: Decision Tree Classification ----------------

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


# ---------------- TASK 3: Confusion Matrix and Accuracy ----------------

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


# ============================================================
# LAB 2: GYM CUSTOMER FITNESS SEGMENTATION
# ============================================================

import numpy as np


# ---------------- TASK 1: K-Means Clustering ----------------

gym_data = {
    "Member": ["M1", "M2", "M3", "M4", "M5", "M6",
               "M7", "M8", "M9", "M10", "M11", "M12"],

    "Exercise_Hours": [2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 8, 9],

    "Calories_Burned": [10, 12, 15, 14, 18, 20, 35, 38, 40, 42, 25, 28]
}

gym_df = pd.DataFrame(gym_data)

X = gym_df[["Exercise_Hours", "Calories_Burned"]].values

K = 3

np.random.seed(42)

indices = np.random.choice(len(X), K, replace=False)

centroids = X[indices].astype(float)

print("\nTask 1: Initial Centroids")
print(centroids)


# ---------------- TASK 2: Euclidean Distance ----------------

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


# ---------------- TASK 3: Centroid Update and Convergence ----------------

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


# ---------------- TASK 4: WCSS Calculation ----------------

wcss = 0

for i in range(K):

    cluster_points = X[labels == i]

    if len(cluster_points) > 0:

        wcss += np.sum(
            (cluster_points - centroids[i]) ** 2
        )

print("\nWCSS:", wcss)


# ---------------- TASK 5: Cluster Interpretation ----------------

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
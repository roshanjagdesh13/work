
# ============================================================
# IMPORT LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score


# ============================================================
# TASK 1: OUTLIER DETECTION AND REMOVAL
# IQR METHOD AND Z-SCORE METHOD
# ============================================================

# Load dataset
df = pd.read_csv("student_performance_outliers.csv")

# Display first 10 rows
print("\nFirst 10 Rows:")
print(df.head(10))

# Display shape
print("\nDataset Shape:")
print(df.shape)

# Display description
print("\nDataset Description:")
print(df.describe())

# Select numeric columns
numeric_columns = df.select_dtypes(include=np.number).columns


# ============================================================
# TASK 1A: IQR METHOD
# ============================================================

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


# Combine all IQR outliers
iqr_mask = pd.concat(iqr_outliers, axis=1).any(axis=1)

# Remove IQR outliers
df_iqr = df[~iqr_mask]

print("\nDataset After IQR Removal:")
print(df_iqr.shape)


# ============================================================
# TASK 1B: Z-SCORE METHOD
# ============================================================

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


# Combine all Z-score outliers
zscore_mask = pd.concat(zscore_outliers, axis=1).any(axis=1)

# Remove Z-score outliers
df_zscore = df[~zscore_mask]

print("\nDataset After Z-Score Removal:")
print(df_zscore.shape)


# ============================================================
# TASK 1C: BOXPLOTS BEFORE AND AFTER REMOVAL
# ============================================================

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


# ============================================================
# TASK 1D: COMPARISON OF IQR AND Z-SCORE
# ============================================================

# IQR detects outliers using the lower and upper quartile bounds.
# Z-Score detects values that are more than 3 standard deviations
# away from the mean.
# IQR is less affected by extreme values and skewed data.
# Z-Score works better when data follows a normal distribution.
# Both methods can detect different outliers in the same dataset.


# ============================================================
# TASK 2: KNN REGRESSION
# STUDENT MARKS PREDICTION
# ============================================================

# Load regression dataset
reg_df = pd.read_csv("knn_regression.csv")

# Select input features
X = reg_df[["Study Hours per Day", "Assignments Submitted"]]

# Select target
y = reg_df["Marks"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create KNN Regression model with K = 3
reg_model = make_pipeline(
    StandardScaler(),
    KNeighborsRegressor(n_neighbors=3)
)

# Train model
reg_model.fit(X_train, y_train)

# Predict test data
y_pred = reg_model.predict(X_test)

# Display actual and predicted marks
print("\n========== KNN REGRESSION ==========")

results = pd.DataFrame({
    "Actual Marks": y_test.values,
    "Predicted Marks": y_pred
})

print(results)

# Predict new student marks
new_student = pd.DataFrame(
    [[4, 8]],
    columns=["Study Hours per Day", "Assignments Submitted"]
)

new_prediction = reg_model.predict(new_student)

print("\nPredicted Marks for New Student:")
print(new_prediction[0])


# ============================================================
# TASK 3: KNN CLASSIFICATION
# STUDENT RESULT PREDICTION
# ============================================================

# Load classification dataset
class_df = pd.read_csv("knn_classification.csv")

# Select input features
X = class_df[["Study Hours per Day", "Assignments Submitted"]]

# Select target
y = class_df["Result"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create KNN Classification model with K = 3
class_model = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=3)
)

# Train model
class_model.fit(X_train, y_train)

# Predict test data
class_pred = class_model.predict(X_test)

# Display actual and predicted results
print("\n========== KNN CLASSIFICATION ==========")

results = pd.DataFrame({
    "Actual Result": y_test.values,
    "Predicted Result": class_pred
})

print(results)

# Calculate accuracy
accuracy = accuracy_score(y_test, class_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

# Predict new student's result
new_student = pd.DataFrame(
    [[4, 8]],
    columns=["Study Hours per Day", "Assignments Submitted"]
)

new_result = class_model.predict(new_student)

print("\nPredicted Result for New Student:")
print(new_result[0])


# ============================================================
# END OF ALL TASKS
# ============================================================

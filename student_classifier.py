import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load dataset
data = pd.read_csv("student_performance.csv")

print("Dataset:")
print(data)
print("\nDataset information:")
print(data.info())
print("\nResult counts:")
print(data["Result"].value_counts())

# 2. Separate features (X) and target (y)
X = data[["Study_Hours", "Attendance", "Previous_Score", "Assignments_Completed"]]
y = data["Result"]

# 3. Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 4. Train a simple classification model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# 5. Predict test data
y_pred = model.predict(X_test)

# 6. Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy:.2%}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 7. Test with a new student
new_student = pd.DataFrame([{
    "Study_Hours": 6,
    "Attendance": 85,
    "Previous_Score": 70,
    "Assignments_Completed": 8
}])

prediction = model.predict(new_student)[0]
print(f"New Student Prediction: {prediction}")

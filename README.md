# Student Performance Classification Using AI

## Project 2 - Data Classification Using AI

### Objective
Build a basic classification model using a small dataset to predict whether a student will Pass or Fail.

### Dataset
The dataset contains 20 student records.

Features:
- Study_Hours: number of study hours
- Attendance: attendance percentage
- Previous_Score: previous exam score
- Assignments_Completed: number of completed assignments

Target:
- Result: Pass or Fail

### Machine Learning Algorithm
Decision Tree Classifier.

### Workflow
1. Load and understand the dataset.
2. Separate features and target.
3. Split the data into training and testing sets.
4. Train the Decision Tree classification model.
5. Predict test results.
6. Evaluate model accuracy.
7. Test the model using a new student's data.

### How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run:

```bash
python student_classifier.py
```

### Example New Student
- Study Hours: 6
- Attendance: 85%
- Previous Score: 70
- Assignments Completed: 8

The model predicts whether the student is likely to Pass or Fail.

### Technologies
- Python
- Pandas
- Scikit-learn

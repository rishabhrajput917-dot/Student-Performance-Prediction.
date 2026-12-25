import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load dataset
data = pd.read_csv("student_data.csv")

# Input features
X = data[
    [
        "attendance",
        "study_hours",
        "internal_marks",
        "assignment_marks",
        "previous_marks"
    ]
]

# Target
y = data["performance"]

# Create machine learning model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model
model.fit(X, y)

# Save model
joblib.dump(model, "model.pkl")

print("Model trained successfully!")
print("Model saved as model.pkl")
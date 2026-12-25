from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load the trained machine learning model
model = joblib.load("model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    attendance = float(request.form["attendance"])
    study_hours = float(request.form["study_hours"])
    internal_marks = float(request.form["internal_marks"])
    assignment_marks = float(request.form["assignment_marks"])
    previous_marks = float(request.form["previous_marks"])

    student_data = [[
        attendance,
        study_hours,
        internal_marks,
        assignment_marks,
        previous_marks
    ]]

    prediction = model.predict(student_data)[0]

    probabilities = model.predict_proba(student_data)[0]
    confidence = round(max(probabilities) * 100, 2)

    return render_template(
        "result.html",
        prediction=prediction,
        confidence=confidence
    )


if __name__ == "__main__":
    app.run(debug=True)
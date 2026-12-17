import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# 1. Page settings
st.set_page_config(
    page_title="Student Performance Lab",
    layout="wide"
)

# 2. Load our saved model
@st.cache_resource
def load_model():
    return joblib.load(
        Path(__file__).parent / "model.joblib"
    )

model = load_model()


# 3. Readable labels
# The model still uses the original dataset codes (Mjob, GT3, ...).
# These dictionaries only change what the user sees on the screen.

YES_NO = {"yes": "Yes", "no": "No"}

CATEGORY_FIELDS = {
    "school": ("School", {
        "GP": "Gabriel Pereira",
        "MS": "Mousinho da Silveira"}),
    "sex": ("Sex", {
        "F": "Female",
        "M": "Male"}),
    "address": ("Home address", {
        "U": "Urban",
        "R": "Rural"}),
    "famsize": ("Family size", {
        "GT3": "More than 3 people",
        "LE3": "3 people or fewer"}),
    "Pstatus": ("Parents' living status", {
        "T": "Living together",
        "A": "Living apart"}),
    "Mjob": ("Mother's job", {
        "other": "Other",
        "teacher": "Teacher",
        "health": "Health care",
        "services": "Civil services",
        "at_home": "At home"}),
    "Fjob": ("Father's job", {
        "other": "Other",
        "teacher": "Teacher",
        "health": "Health care",
        "services": "Civil services",
        "at_home": "At home"}),
    "reason": ("Reason for choosing this school", {
        "course": "Course preference",
        "home": "Close to home",
        "reputation": "School reputation",
        "other": "Other"}),
    "guardian": ("Student's guardian", {
        "mother": "Mother",
        "father": "Father",
        "other": "Other"}),
}

# (column, label, default answer)
YES_NO_FIELDS = [
    ("schoolsup", "Extra educational support from school", "no"),
    ("famsup", "Educational support from family", "yes"),
    ("paid", "Extra paid classes", "no"),
    ("activities", "Extra-curricular activities", "no"),
    ("nursery", "Attended nursery school", "yes"),
    ("internet", "Internet access at home", "yes"),
    ("romantic", "In a romantic relationship", "no"),
]

EDUCATION = {
    0: "0 - None",
    1: "1 - Primary (up to 4th grade)",
    2: "2 - 5th to 9th grade",
    3: "3 - Secondary",
    4: "4 - Higher education",
}

LOW_HIGH = {
    1: "1 - Very low",
    2: "2 - Low",
    3: "3 - Medium",
    4: "4 - High",
    5: "5 - Very high",
}

BAD_GOOD = {
    1: "1 - Very bad",
    2: "2 - Bad",
    3: "3 - Average",
    4: "4 - Good",
    5: "5 - Very good",
}

FAMREL = {
    1: "1 - Very bad",
    2: "2 - Bad",
    3: "3 - Average",
    4: "4 - Good",
    5: "5 - Excellent",
}

TRAVEL = {
    1: "Less than 15 min",
    2: "15-30 min",
    3: "30 min - 1 hour",
    4: "More than 1 hour",
}

# (column, label, scale, default)
SCALE_FIELDS = [
    ("Medu", "Mother's education", EDUCATION, 2),
    ("Fedu", "Father's education", EDUCATION, 2),
    ("traveltime", "Home to school travel time", TRAVEL, 1),
    ("famrel", "Quality of family relationships", FAMREL, 4),
    ("freetime", "Free time after school", LOW_HIGH, 3),
    ("goout", "Going out with friends", LOW_HIGH, 3),
    ("Dalc", "Weekday alcohol use", LOW_HIGH, 1),
    ("Walc", "Weekend alcohol use", LOW_HIGH, 1),
    ("health", "Current health status", BAD_GOOD, 5),
]


def choice(label, options, default, key):
    # Drop-down that shows a readable text but returns the original code
    codes = list(options.keys())
    return st.selectbox(
        label,
        codes,
        index=codes.index(default),
        format_func=lambda code: options[code],
        key=key
    )


# 4. Student information form
def student_inputs(name, example_a):

    st.markdown(f"""
    <div style="background-color: #193E35;
                color: white;
                padding: 12px 18px;
                border-radius: 6px;
                font-size: 20px;
                font-weight: bold;
                margin-bottom: 12px;">
        {name}
    </div>
    """, unsafe_allow_html=True)

    raw = {}

    raw["age"] = st.number_input(
        "Age (years)", 15, 22, 17,
        key=name + "_age"
    )

    raw["studytime"] = choice(
        "Weekly study time",
        {1: "Less than 2 hours",
         2: "2-5 hours",
         3: "5-10 hours",
         4: "More than 10 hours"},
        3 if example_a else 1,
        key=name + "_studytime"
    )

    raw["failures"] = st.number_input(
        "Number of past class failures (0-3)", 0, 3,
        0 if example_a else 2,
        key=name + "_failures"
    )

    raw["absences"] = st.number_input(
        "Number of school absences (0-32)", 0, 32,
        2 if example_a else 10,
        key=name + "_absences"
    )

    raw["higher"] = choice(
        "Wants to take higher education",
        YES_NO,
        "yes" if example_a else "no",
        key=name + "_higher"
    )

    with st.expander("Additional information"):

        for col, (label, options) in CATEGORY_FIELDS.items():
            raw[col] = choice(
                label, options,
                list(options.keys())[0],
                key=name + "_" + col
            )

        for col, label, default in YES_NO_FIELDS:
            raw[col] = choice(
                label, YES_NO, default,
                key=name + "_" + col
            )

        for col, label, scale, default in SCALE_FIELDS:
            raw[col] = choice(
                label, scale, default,
                key=name + "_" + col
            )

    return raw


# 5. Feature engineering and prediction
def predict_grade(raw):

    X = pd.DataFrame([raw])

    binary_cols = [
        "schoolsup", "famsup", "paid",
        "activities", "nursery", "higher",
        "internet", "romantic"
    ]

    for col in binary_cols:
        X[col] = X[col].map({"yes": 1, "no": 0})

    X["parent_edu"] = X["Medu"] + X["Fedu"]
    X["alc_avg"] = (X["Dalc"] + X["Walc"]) / 2
    X["absences_log"] = np.log1p(X["absences"])

    X = X.drop(columns=[
        "Medu", "Fedu", "Dalc",
        "Walc", "absences"
    ])

    X = X[list(model.feature_names_in_)]

    return float(model.predict(X)[0])


# 6. Risk zone for a predicted grade
# 10/20 is the pass mark. The model's average error is about 2 points,
# so predictions close to 10 are shown as a borderline zone.
def show_risk(grade):
    if grade < 9:
        st.error("Potential academic risk (below 9/20)")
    elif grade <= 11:
        st.warning("Borderline zone (9-11/20)")
    else:
        st.success("On track (above 11/20)")


# 7. Website layout

st.markdown("""
<div style="
    background-color: #193E35;
    padding: 28px;
    border-radius: 10px;
    margin-bottom: 20px;
">
    <p style="color: #B6D3C6; font-size: 13px;">
        TEAM 30 / INTRODUCTION TO MACHINE LEARNING
    </p>
    <h1 style="color: white; margin: 0;">
        Student Performance Lab
    </h1>
    <p style="color: #D6E5DC; font-size: 16px;">
        Predicts a student's final grade (G3, scale 0-20) in the
        Portuguese language course from family background and study
        habits. Previous exam scores (G1, G2) are not used.
    </p>
</div>
""", unsafe_allow_html=True)


st.divider()

st.header("01 - Student profiles")

st.caption(
    "Change any values below. The example profiles "
    "use editable default values for other features."
)

with st.form("compare_students"):

    left, right = st.columns(2, gap="large")

    with left:
        student_a = student_inputs("Student A", True)

    with right:
        student_b = student_inputs("Student B", False)

    submitted = st.form_submit_button(
        "Predict and Compare",
        type="primary"
    )


# 8. Prediction results
if submitted:

    grade_a = predict_grade(student_a)
    grade_b = predict_grade(student_b)

    difference = abs(round(grade_a, 2) - round(grade_b, 2))

    st.divider()
    st.header("02 - Prediction results")

    left, right = st.columns(2)

    with left:
        st.metric(
            "Student A - predicted final grade",
            f"{grade_a:.2f} / 20"
        )

        if 0 <= grade_a <= 20:
            st.progress(grade_a / 20)

        show_risk(grade_a)

    with right:
        st.metric(
            "Student B - predicted final grade",
            f"{grade_b:.2f} / 20"
        )

        if 0 <= grade_b <= 20:
            st.progress(grade_b / 20)

        show_risk(grade_b)

    st.metric(
        "Difference between predictions",
        f"{difference:.2f} points"
    )

    if grade_a > grade_b:
        st.write("Student A has a higher predicted grade.")
    elif grade_b > grade_a:
        st.write("Student B has a higher predicted grade.")
    else:
        st.write("Both students have the same predicted grade.")

    if not (0 <= grade_a <= 20 and 0 <= grade_b <= 20):
        st.warning(
            "The model can produce predictions "
            "outside the expected grade range."
        )

    st.caption(
        "Risk zones: 10/20 is the pass mark. Because the model is "
        "off by about 2 points on average, grades from 9 to 11 are "
        "shown as a borderline zone. These are model estimates, not "
        "actual grades. Differences do not prove cause and effect."
    )


# 9. Model information
st.divider()
st.header("03 - Model information")

c1, c2, c3 = st.columns(3)

c1.metric("Best model", "SVR")
c2.metric("Test MAE", "1.98")
c3.metric("Test RMSE", "2.76")

st.write(
    "**What MAE means:** on average, the predicted grade differs "
    "from the real grade by about **1.98 points out of 20**."
)

with st.expander("Dataset and model details"):

    st.write(
        "Dataset: UCI Student Performance, file student-por.csv "
        "(Portuguese Language Course)"
    )
    st.write("Total students: 649")
    st.write("Training set: 519")
    st.write("Test set: 130")
    st.write("Kernel: RBF")
    st.write("C = 3")
    st.write("Test R²: 0.218")
    st.write(
        "RMSE (2.76) is a bit higher than MAE because it "
        "punishes large errors more."
    )

    st.write(
        "Limitation: The model struggles with "
        "zero grades and very high grades."
    )

st.divider()
st.caption("Team 30 | Nuray - Almat - Nurtilek")

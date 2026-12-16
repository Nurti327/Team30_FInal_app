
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

# 3. Student information form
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
        "Age", 15, 22, 17,
        key=name + "_age"
    )

    raw["studytime"] = st.selectbox(
        "Weekly study time",
        [1, 2, 3, 4],
        index=2 if example_a else 0,
        format_func=lambda x: {
            1: "Less than 2 hours",
            2: "2-5 hours",
            3: "5-10 hours",
            4: "More than 10 hours"
        }[x],
        key=name + "_studytime"
    )

    raw["failures"] = st.number_input(
        "Past failures", 0, 3,
        0 if example_a else 2,
        key=name + "_failures"
    )

    raw["absences"] = st.number_input(
        "Absences", 0, 32,
        2 if example_a else 10,
        key=name + "_absences"
    )

    raw["higher"] = st.selectbox(
        "Higher education plans",
        ["yes", "no"],
        index=0 if example_a else 1,
        key=name + "_higher"
    )

    with st.expander("Additional information"):

        categories = {
            "school": ["GP", "MS"],
            "sex": ["F", "M"],
            "address": ["U", "R"],
            "famsize": ["GT3", "LE3"],
            "Pstatus": ["T", "A"],
            "Mjob": ["other", "teacher", "health",
                     "services", "at_home"],
            "Fjob": ["other", "teacher", "health",
                     "services", "at_home"],
            "reason": ["course", "home",
                       "reputation", "other"],
            "guardian": ["mother", "father", "other"]
        }

        for col, options in categories.items():
            raw[col] = st.selectbox(
                col, options,
                key=name + "_" + col
            )

        defaults = {
            "schoolsup": "no",
            "famsup": "yes",
            "paid": "no",
            "activities": "no",
            "nursery": "yes",
            "internet": "yes",
            "romantic": "no"
        }

        for col, default in defaults.items():
            raw[col] = st.selectbox(
                col, ["yes", "no"],
                index=0 if default == "yes" else 1,
                key=name + "_" + col
            )

        numeric = [
            ("Medu", "Mother's education", 0, 4, 2),
            ("Fedu", "Father's education", 0, 4, 2),
            ("traveltime", "Travel time", 1, 4, 1),
            ("famrel", "Family relationship", 1, 5, 4),
            ("freetime", "Free time", 1, 5, 3),
            ("goout", "Going out", 1, 5, 3),
            ("Dalc", "Weekday alcohol use", 1, 5, 1),
            ("Walc", "Weekend alcohol use", 1, 5, 1),
            ("health", "Health", 1, 5, 5)
        ]

        for col, label, low, high, default in numeric:
            raw[col] = st.number_input(
                label, low, high, default,
                key=name + "_" + col
            )

    return raw


# 4. Feature engineering and prediction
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


# 5. Website layout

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
        Predict and compare final student grades
        without using previous exam scores.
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


# 6. Prediction results
if submitted:

    grade_a = predict_grade(student_a)
    grade_b = predict_grade(student_b)

    difference = abs(round(grade_a, 2) - round(grade_b, 2))

    st.divider()
    st.header("02 - Prediction results")

    left, right = st.columns(2)

    with left:
        st.metric(
            "Student A",
            f"{grade_a:.2f} / 20"
        )

        if 0 <= grade_a <= 20:
            st.progress(grade_a / 20)

    with right:
        st.metric(
            "Student B",
            f"{grade_b:.2f} / 20"
        )

        if 0 <= grade_b <= 20:
            st.progress(grade_b / 20)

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
        "These are model estimates, not actual grades. "
        "Differences do not prove cause and effect."
    )


# 7. Model information
st.divider()
st.header("03 - Model information")

c1, c2, c3 = st.columns(3)

c1.metric("Best model", "SVR")
c2.metric("Test MAE", "1.98")
c3.metric("Test RMSE", "2.76")

with st.expander("Dataset and model details"):

    st.write("Dataset: UCI Student Performance")
    st.write("Total students: 649")
    st.write("Training set: 519")
    st.write("Test set: 130")
    st.write("Kernel: RBF")
    st.write("C = 3")
    st.write("Test R²: 0.218")

    st.write(
        "Limitation: The model struggles with "
        "zero grades and very high grades."
    )

st.divider()
st.caption("Team 30 | Nuray - Almat - Nurtilek")

# Student Performance Lab

This is our final project for the **Introduction to Machine Learning** course (Team 30).

We made a small Streamlit web app that predicts a student's final grade (G3, from 0 to 20) in the Portuguese language course. The prediction is based on things like study time, past failures, absences, family background and free time. We did **not** use the previous exam grades (G1 and G2) on purpose, because with them the task becomes too easy and the model just copies the earlier grades.

## What the app does

- You fill in the profiles of two students (Student A and Student B) side by side.
- The main fields are age, weekly study time, past failures, absences and whether the student wants higher education. All the other features are in the "Additional information" section.
- After you press **Predict and Compare**, the app shows:
  - the predicted grade for each student
  - a risk zone: below 9 is "potential risk", 9–11 is "borderline", above 11 is "on track"
  - the difference between the two predictions
- At the bottom there is a short section about the model and its metrics.

The form shows normal text (for example "Teacher" or "Urban"), but in the background the app still sends the original dataset codes to the model.

## Dataset

We used the [UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student+performance), file `student-por.csv`.

- 649 students in total
- 519 in the training set, 130 in the test set

## Feature engineering

Before prediction the app makes the same changes we made during training:

- yes/no columns are turned into 1/0
- `parent_edu` = `Medu` + `Fedu` (mother's + father's education)
- `alc_avg` = average of weekday and weekend alcohol use (`Dalc`, `Walc`)
- `absences_log` = `log(1 + absences)`, because absences have a long tail

The original `Medu`, `Fedu`, `Dalc`, `Walc` and `absences` columns are dropped after this.

## Model

We tried several regression models, and the best one was **SVR** (support vector regression) with an RBF kernel and `C = 3`. The trained pipeline is saved in `model.joblib`.

Results on the test set:

| Metric | Value |
|--------|-------|
| MAE    | 1.98  |
| RMSE   | 2.76  |
| R²     | 0.218 |

So on average the prediction is off by about 2 points out of 20. The R² is not very high, which makes sense because we don't use G1/G2 and a student's grade depends on many things that are not in the dataset.

**Limitations:** the model doesn't do well on students with a grade of 0 or with very high grades. The predictions are only estimates, and the differences between students don't prove cause and effect.

## Project structure

```
.
├── app.py                 # Streamlit app (form, feature engineering, prediction)
├── model.joblib           # trained SVR model
├── requirements.txt       # Python packages
└── .streamlit/config.toml # theme colors
```

## How to run it

1. Clone the repo:

   ```bash
   git clone https://github.com/Nurti327/Team30_FInal_app.git
   cd Team30_FInal_app
   ```

2. (Optional) create a virtual environment:

   ```bash
   python -m venv venv
   source venv/bin/activate   # on Windows: venv\Scripts\activate
   ```

3. Install the packages:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the app:

   ```bash
   streamlit run app.py
   ```

Then open the link that Streamlit shows in the terminal (usually http://localhost:8501).

The versions in `requirements.txt` are pinned. It's best to keep the same `scikit-learn` version, because otherwise `model.joblib` may not load properly.

## Team

Team 30: Nuray, Almat, Nurtilek

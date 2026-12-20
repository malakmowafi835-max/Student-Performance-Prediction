from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="wide")

DATA_PATH = Path(__file__).parent / "StudentPerformanceFactors.csv"
TARGET = "Exam_Score"
NUMERIC = ["Hours_Studied", "Attendance", "Sleep_Hours", "Previous_Scores",
           "Tutoring_Sessions", "Physical_Activity"]
CATEGORICAL = ["Parental_Involvement", "Access_to_Resources", "Extracurricular_Activities",
               "Motivation_Level", "Internet_Access", "Family_Income", "Teacher_Quality",
               "School_Type", "Peer_Influence", "Learning_Disabilities",
               "Parental_Education_Level", "Distance_from_Home", "Gender"]
ENGINEERED = ["Study_Attendance", "Study_Hours_Category"]
INPUTS = NUMERIC + CATEGORICAL


def nice(name):
    return name.replace("_", " ")


def add_features(frame):
    """Same cleaning rules and engineered features as the project notebook."""
    out = frame.copy()
    for col in NUMERIC:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        out.loc[out[col] < 0, col] = np.nan
    out.loc[out["Attendance"] > 100, "Attendance"] = np.nan
    out.loc[out["Sleep_Hours"] > 24, "Sleep_Hours"] = np.nan
    out["Study_Attendance"] = out["Hours_Studied"] * out["Attendance"] / 100
    hours = out["Hours_Studied"]
    out["Study_Hours_Category"] = np.select(
        [hours < 15, hours < 25, hours >= 25],
        ["Low Study", "Medium Study", "High Study"], default=None)
    return out


def make_pipeline(model):
    numeric = NUMERIC + ["Study_Attendance"]
    categorical = CATEGORICAL + ["Study_Hours_Category"]
    prep = ColumnTransformer([
        ("numerical", Pipeline([("imputer", SimpleImputer(strategy="median")),
                                ("scaler", StandardScaler())]), numeric),
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("encoder", OneHotEncoder(handle_unknown="ignore",
                                                            sparse_output=False))]), categorical),
    ])
    return Pipeline([("preprocessor", prep), ("model", model)])


@st.cache_data
def load_data(source):
    df = pd.read_csv(source)
    missing = [c for c in INPUTS + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    return df.drop_duplicates()


@st.cache_resource(show_spinner="Training the model...")
def train(df):
    data = add_features(df).dropna(subset=[TARGET])
    X, y = data[INPUTS + ENGINEERED], data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = make_pipeline(LinearRegression()).fit(X_train, y_train)
    pred = model.predict(X_test)
    baseline = DummyRegressor().fit(X_train, y_train).predict(X_test)
    metrics = {
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        "R2": r2_score(y_test, pred),
        "Baseline RMSE": np.sqrt(mean_squared_error(y_test, baseline)),
    }
    background = model.named_steps["preprocessor"].transform(
        X_train.sample(min(100, len(X_train)), random_state=42))
    explainer = shap.LinearExplainer(model.named_steps["model"], background)
    return model, explainer, metrics, y_test, pred, X_train, y_train


@st.cache_data(show_spinner="Comparing models with 5-fold cross validation...")
def compare_models(X, y):
    models = {
        "Mean Baseline": DummyRegressor(),
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(random_state=42, n_jobs=-1),
    }
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    for name, estimator in models.items():
        s = cross_validate(make_pipeline(estimator), X, y, cv=folds,
                           scoring=("neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"))
        rows.append({"Model": name,
                     "MAE": -s["test_neg_mean_absolute_error"].mean(),
                     "RMSE": -s["test_neg_root_mean_squared_error"].mean(),
                     "RMSE std": s["test_neg_root_mean_squared_error"].std(),
                     "R2": s["test_r2"].mean()})
    return pd.DataFrame(rows).sort_values("RMSE")


def explain(model, explainer, row):
    """SHAP values, with one-hot columns summed back to their original feature."""
    prep = model.named_steps["preprocessor"]
    values = explainer(prep.transform(row)).values[0]
    totals = {}
    for encoded, value in zip(prep.get_feature_names_out(), values):
        name = encoded.split("__", 1)[1]
        original = next(f for f in sorted(INPUTS + ENGINEERED, key=len, reverse=True)
                        if name == f or name.startswith(f + "_"))
        totals[original] = totals.get(original, 0.0) + value
    out = pd.DataFrame({"Feature": [nice(k) for k in totals], "Effect": list(totals.values())})
    return out.reindex(out["Effect"].abs().sort_values(ascending=False).index)


# ---------- Header ----------
st.markdown("""
<style>
.hero {background: linear-gradient(120deg,#4F46E5,#7C3AED); color:white;
       padding:28px 32px; border-radius:18px; margin-bottom:18px;}
.hero h1 {color:white; margin:0; padding:0; font-size:2.1rem;}
.hero p {margin:6px 0 0; opacity:.9;}
div[data-testid="stMetric"] {background:white; border:1px solid #E2E8F0;
       border-radius:14px; padding:14px 18px;}
</style>
<div class="hero"><h1>🎓 Student Performance Predictor</h1>
<p>Predict exam scores and see which factors drive each prediction.</p></div>
""", unsafe_allow_html=True)

source = DATA_PATH
if not DATA_PATH.exists():
    st.info("StudentPerformanceFactors.csv was not found next to app.py. Upload it here.")
    source = st.file_uploader("Dataset (CSV)", type="csv")
    if source is None:
        st.stop()

try:
    df = load_data(source)
except Exception as error:
    st.error(f"Could not read the dataset. {error}")
    st.stop()

model, explainer, metrics, y_test, test_pred, X_train, y_train = train(df)

tab_predict, tab_batch, tab_data, tab_model, tab_about = st.tabs(
    ["🔮 Predict", "📂 Batch Prediction", "📊 Data Explorer", "🧠 Model Performance", "ℹ️ About"])

# ---------- Predict ----------
with tab_predict:
    values = {}
    with st.form("student"):
        st.subheader("Study habits")
        cols = st.columns(3)
        for i, col in enumerate(NUMERIC):
            series = df[col].dropna()
            low, high = 0, int(series.max())
            if col in ("Attendance", "Previous_Scores"):
                high = 100
            values[col] = cols[i % 3].slider(nice(col), low, high, int(series.median()))
        st.subheader("Background and environment")
        cols = st.columns(3)
        for i, col in enumerate(CATEGORICAL):
            options = sorted(df[col].dropna().unique())
            common = df[col].mode()[0]
            values[col] = cols[i % 3].selectbox(nice(col), options, index=options.index(common))
        submitted = st.form_submit_button("Predict score", type="primary", width="stretch")

    if submitted:
        st.session_state["student_values"] = values

    if "student_values" in st.session_state:
        student = st.session_state["student_values"]
        row = add_features(pd.DataFrame([student]))[INPUTS + ENGINEERED]
        raw = float(model.predict(row)[0])
        score = float(np.clip(raw, 0, 100))
        average = float(y_train.mean())

        left, right = st.columns([1, 1.4])
        with left:
            st.metric("Predicted exam score", f"{score:.1f}",
                      f"{score - average:+.1f} vs average student")
            gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=score,
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#4F46E5"}}))
            gauge.update_layout(height=260, margin=dict(l=30, r=30, t=30, b=10))
            st.plotly_chart(gauge, width="stretch")
            st.caption(f"Typical error on unseen students: about {metrics['MAE']:.2f} points (MAE).")
        with right:
            st.markdown("**Why this score? (SHAP, top 10 factors)**")
            top = explain(model, explainer, row).head(10).iloc[::-1]
            fig = px.bar(top, x="Effect", y="Feature", orientation="h",
                         color=np.where(top["Effect"] >= 0, "Raises score", "Lowers score"),
                         color_discrete_map={"Raises score": "#16A34A", "Lowers score": "#DC2626"})
            fig.update_layout(height=400, legend_title_text="", yaxis_title="",
                              yaxis={"categoryorder": "array", "categoryarray": top["Feature"]},
                              margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, width="stretch")
            st.caption("Effects explain the model's behaviour. They do not prove causation.")

        st.subheader("What if?")
        feature = st.selectbox("Change one factor and keep the rest fixed",
                               NUMERIC, format_func=nice)
        top_value = 100 if feature in ("Attendance", "Previous_Scores") else int(df[feature].max())
        grid = np.arange(int(df[feature].min()), top_value + 1)
        scenarios = pd.DataFrame([student] * len(grid))
        scenarios[feature] = grid
        preds = model.predict(add_features(scenarios)[INPUTS + ENGINEERED])
        fig = px.line(x=grid, y=np.clip(preds, 0, 100), markers=True,
                      labels={"x": nice(feature), "y": "Predicted score"})
        fig.add_vline(x=student[feature], line_dash="dash")
        st.plotly_chart(fig, width="stretch")

# ---------- Batch ----------
with tab_batch:
    st.write("Upload a CSV of students to predict all their scores at once.")
    st.download_button("Download a template", df[INPUTS].head(5).to_csv(index=False),
                       "students_template.csv", "text/csv")
    upload = st.file_uploader("Students file", type="csv", key="batch")
    if upload is not None:
        try:
            students = pd.read_csv(upload)
            missing = [c for c in INPUTS if c not in students.columns]
            if missing:
                st.error("Missing columns: " + ", ".join(missing))
            else:
                preds = model.predict(add_features(students[INPUTS])[INPUTS + ENGINEERED])
                students.insert(0, "Predicted_Score", np.clip(preds, 0, 100).round(2))
                st.dataframe(students, width="stretch")
                st.download_button("Download results", students.to_csv(index=False),
                                   "predictions.csv", "text/csv", type="primary")
        except Exception as error:
            st.error(f"Could not process the file. {error}")

# ---------- Data ----------
with tab_data:
    c1, c2, c3 = st.columns(3)
    c1.metric("Students", f"{len(df):,}")
    c2.metric("Input features", len(INPUTS))
    c3.metric("Average score", f"{df[TARGET].mean():.2f}")

    left, right = st.columns(2)
    left.plotly_chart(px.histogram(df, x=TARGET, nbins=40, title="Exam score distribution"),
                      width="stretch")
    corr = df[NUMERIC + [TARGET]].corr()[TARGET].drop(TARGET).sort_values()
    right.plotly_chart(px.bar(x=corr.values, y=[nice(i) for i in corr.index], orientation="h",
                              title="Correlation with exam score",
                              labels={"x": "Correlation", "y": ""}), width="stretch")

    feature = st.selectbox("Explore a feature", INPUTS, format_func=nice)
    if feature in NUMERIC:
        fig = px.scatter(df, x=feature, y=TARGET, opacity=0.35)
    else:
        fig = px.box(df.dropna(subset=[feature]), x=feature, y=TARGET, color=feature)
    st.plotly_chart(fig, width="stretch")

    with st.expander("Raw data and missing values"):
        st.dataframe(df.head(100), width="stretch")
        st.dataframe(df.isnull().sum().rename("Missing values"))

# ---------- Model ----------
with tab_model:
    st.subheader("Linear Regression on the test set (20%)")
    cols = st.columns(4)
    for col, (name, value) in zip(cols, metrics.items()):
        col.metric(name, f"{value:.3f}")

    left, right = st.columns(2)
    fig = px.scatter(x=y_test, y=test_pred, opacity=0.4, title="Actual vs predicted",
                     labels={"x": "Actual", "y": "Predicted"})
    ends = [y_test.min(), y_test.max()]
    fig.add_scatter(x=ends, y=ends, mode="lines", line_dash="dash", name="Perfect")
    left.plotly_chart(fig, width="stretch")
    right.plotly_chart(px.histogram(x=y_test - test_pred, nbins=50, title="Residuals",
                                    labels={"x": "Actual - predicted"}), width="stretch")

    st.subheader("Model comparison (5-fold CV, default settings, training data)")
    if st.button("Run comparison"):
        st.session_state["compare"] = True
    if st.session_state.get("compare"):
        st.dataframe(compare_models(X_train, y_train).round(4), hide_index=True, width="stretch")

# ---------- About ----------
with tab_about:
    st.markdown("""
**Problem:** supervised regression that predicts `Exam_Score`.

**Pipeline:** remove duplicates → mark invalid values as missing → engineer
`Study_Attendance` and `Study_Hours_Category` → 80/20 split → median / most frequent
imputation, scaling and one-hot encoding → Linear Regression → SHAP.

**Limitations:** predictions are estimates, the data may not represent every student
population, and associations are not causes. Do not use a prediction as the only
basis for a decision about a student.
""")

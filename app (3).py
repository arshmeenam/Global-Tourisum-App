import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import streamlit as st

# --- Page Configuration ---
st.set_page_config(
    page_title="Global Tourism Prediction & Recommendation App",
    page_icon="🌍",
    layout="wide",
)

# --- Title & Homepage Banner ---
st.title("🌍 Global Tourism Prediction & Recommendation Web App")
st.markdown("""
Welcome! This application uses the **K-Nearest Neighbors (KNN)** machine learning algorithm 
to analyze global tourism data, visualize travel trends, and generate custom predictions 
and recommendations based on your dataset.
""")

# --- Sidebar: Dataset Loading & Settings ---
st.sidebar.header("1. Upload Your Dataset")
uploaded_file = st.sidebar.file_uploader(
    "Upload Global Tourism CSV", type=["csv", "txt"]
)

# Fallback to local file in GitHub repo if user hasn't uploaded via browser
default_filename = "global_tourism_travel_trends.csv"

df = None
if uploaded_file is not None:
  try:
    df = pd.read_csv(uploaded_file)
  except Exception:
    uploaded_file.seek(0)
    df = pd.read_csv(uploaded_file, sep="\t")
else:
  try:
    df = pd.read_csv(default_filename)
    st.sidebar.success(f"Loaded default dataset: {default_filename}")
  except FileNotFoundError:
    st.info(
        "👈 **To get started:** Upload your **Global Tourism CSV** file using"
        " the sidebar on the left (or add `global_tourism_travel_trends.csv` to"
        " your GitHub repository)."
    )
    st.stop()

# --- Main App Tabs ---
tab1, tab2, tab3 = st.tabs(
    ["📊 Dataset Overview & Graphs", "⚙️ KNN Model & Accuracy", "🔮 Predict & Recommend"]
)

# ==========================================
# TAB 1: DATASET OVERVIEW & VISUALIZATION
# ==========================================
with tab1:
  st.subheader("Dataset Preview")
  st.dataframe(df.head(10), use_container_width=True)

  col1, col2, col3 = st.columns(3)
  col1.metric("Total Rows (Trips)", df.shape[0])
  col2.metric("Total Columns", df.shape[1])
  col3.metric("Missing Values", int(df.isnull().sum().sum()))

  st.subheader("Column Types & Summary")
  col_info = pd.DataFrame({
      "Column Name": df.columns,
      "Data Type": df.dtypes.astype(str),
      "Unique Values": df.nunique().values,
      "Missing Values": df.isnull().sum().values,
  })
  st.dataframe(col_info, use_container_width=True)

  st.subheader("Data Visualization")
  num_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
  cat_cols = df.select_dtypes(
      include=["object", "bool", "category"]
  ).columns.tolist()

  viz_col1, viz_col2 = st.columns(2)

  with viz_col1:
    if cat_cols:
      selected_cat = st.selectbox(
          "Select a Categorical Column to Chart:", cat_cols
      )
      fig, ax = plt.subplots(figsize=(6, 4))
      df[selected_cat].value_counts().head(10).plot(
          kind="bar", ax=ax, color="#2E86C1"
      )
      ax.set_title(f"Top Categories in {selected_cat}")
      ax.set_ylabel("Count")
      plt.xticks(rotation=45, ha="right")
      plt.tight_layout()
      st.pyplot(fig)

  with viz_col2:
    if num_cols:
      selected_num = st.selectbox(
          "Select a Numerical Column to Chart:", num_cols
      )
      fig, ax = plt.subplots(figsize=(6, 4))
      df[selected_num].dropna().plot(
          kind="hist", bins=20, ax=ax, color="#28B463", edgecolor="black"
      )
      ax.set_title(f"Distribution of {selected_num}")
      ax.set_xlabel(selected_num)
      plt.tight_layout()
      st.pyplot(fig)

# ==========================================
# TAB 2: PREPROCESSING & KNN MODEL TRAINING
# ==========================================
with tab2:
  st.subheader("Automatic Target Detection & KNN Configuration")

  # Automatically pick 'overall_satisfaction' if present, else the last column
  default_target_idx = (
      df.columns.tolist().index("overall_satisfaction")
      if "overall_satisfaction" in df.columns
      else len(df.columns) - 1
  )
  target_col = st.selectbox(
      "Select Target Column to Predict:", df.columns, index=default_target_idx
  )

  # Automatically detect ID-like columns to drop
  id_candidates = [
      c
      for c in df.columns
      if "id" in c.lower() and c != target_col and df[c].nunique() == len(df)
  ]
  cols_to_ignore = st.multiselect(
      "Columns to Ignore (e.g., Trip IDs):",
      [c for c in df.columns if c != target_col],
      default=id_candidates,
  )

  k_neighbors = st.slider(
      "Choose Number of Neighbors (K):", min_value=1, max_value=25, value=5
  )

  # Clean missing values
  df_clean = df.dropna(subset=[target_col]).copy()
  drop_list = [target_col] + cols_to_ignore
  X = df_clean.drop(columns=drop_list).dropna()
  y = df_clean.loc[X.index, target_col]

  if len(X) < 10:
    st.error("Not enough clean rows left after dropping missing values.")
    st.stop()

  # Identify categorical and numerical features
  categorical_cols = X.select_dtypes(
      include=["object", "bool", "category"]
  ).columns.tolist()
  numerical_cols = X.select_dtypes(
      include=["int64", "float64"]
  ).columns.tolist()

  # Preprocessing pipeline (StandardScaler + OneHotEncoder)
  preprocessor = ColumnTransformer(
      transformers=[
          ("num", StandardScaler(), numerical_cols),
          ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
      ]
  )

  # Decide automatically whether to use KNN Classifier or KNN Regressor
  is_classification = (
      y.dtype == "object" or y.dtype == "bool" or y.nunique() <= 15
  )

  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, random_state=42
  )

  if is_classification:
    st.info(
        f"Detected **Classification** target (`{target_col}` has"
        f" {y.nunique()} distinct categories/levels). Using"
        " `KNeighborsClassifier`."
    )
    model = KNeighborsClassifier(n_neighbors=k_neighbors)
  else:
    st.warning(
        f"Detected **Continuous Decimal** target (`{target_col}` has"
        f" {y.nunique()} unique numeric values). Because `KNeighborsClassifier`"
        " only works on categories/whole classes, the app automatically"
        " switched to `KNeighborsRegressor`."
    )
    model = KNeighborsRegressor(n_neighbors=k_neighbors)

  knn_pipeline = Pipeline(
      steps=[("preprocessor", preprocessor), ("model", model)]
  )

  knn_pipeline.fit(X_train, y_train)
  y_pred = knn_pipeline.predict(X_test)

  # Show Evaluation Results
  st.subheader("Model Evaluation Results")
  if is_classification:
    acc = accuracy_score(y_test, y_pred)
    st.metric("KNN Model Accuracy", f"{acc * 100:.2f}%")
    st.text("Classification Report:")
    st.code(classification_report(y_test, y_pred))
  else:
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    m1, m2 = st.columns(2)
    m1.metric("Mean Absolute Error (MAE)", f"{mae:.2f}")
    m2.metric("R² Score", f"{r2:.2f}")

# ==========================================
# TAB 3: USER INPUT FORM & PREDICTION
# ==========================================
with tab3:
  st.subheader(f"Predict `{target_col}` & Find Similar Trips")
  st.write("Enter trip details below to get a KNN prediction:")

  with st.form("prediction_form"):
    user_input = {}
    form_cols = st.columns(2)

    for idx, col in enumerate(X.columns):
      with form_cols[idx % 2]:
        if col in categorical_cols:
          options = sorted(X[col].astype(str).unique().tolist())
          user_input[col] = st.selectbox(f"{col}", options)
        else:
          min_val = float(X[col].min())
          max_val = float(X[col].max())
          mean_val = float(X[col].mean())
          user_input[col] = st.number_input(
              f"{col}", min_value=min_val, max_value=max_val, value=mean_val
          )

    submitted = st.form_submit_button("Predict & Recommend")

  if submitted:
    input_df = pd.DataFrame([user_input])
    prediction = knn_pipeline.predict(input_df)[0]

    st.success(f"### 🎯 Predicted {target_col}: **{prediction}**")

    # Recommendation Feature: Show the K nearest matching rows from the dataset
    st.subheader(
        f"Top {k_neighbors} Most Similar Historical Trips (Recommendations)"
    )
    transformed_input = knn_pipeline.named_steps["preprocessor"].transform(
        input_df
    )
    distances, indices = knn_pipeline.named_steps["model"].kneighbors(
        transformed_input
    )

    similar_trips = df_clean.loc[X_train.index[indices[0]]]
    st.dataframe(similar_trips, use_container_width=True)

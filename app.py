import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.assigner import current_load, suggest_assignee  
print(current_load())
print(suggest_assignee())
from sklearn.dummy import DummyClassifier
import pandas as pd
import streamlit as st
from joblib import load
from pathlib import Path
from src.assigner import current_load, suggest_assignee 
import json

st.set_page_config(layout="wide", page_title="AI Task Manager")

MODELS = Path("models")
DATA = Path("data/tasks.csv")

@st.cache_resource
def load_models():
    task = load(MODELS/"task_type_model.joblib")
    prio = load(MODELS/"priority_model.joblib")
    return task, prio

st.title("AI-Powered Task Management System")

if not DATA.exists():
    st.error("data/tasks.csv not found. Run src/synth_data.py first.")
else:
    df = pd.read_csv(DATA)
    task_model, prio_model = load_models()

    with st.sidebar:
        st.header("Quick actions")
        if st.button("Show data sample"):
            st.write(df.head(10))

    st.subheader("Single Task prediction")
    title = st.text_input("Title", "Fix login bug")
    desc = st.text_area("Description", "User gets 500 error on login after recent deploy.")
    status = st.selectbox("Status", df["status"].unique())
    if st.button("Predict"):
        text = f"{title}. {desc}"
        pred_type = task_model.predict([text])[0]
        # prepare features for priority model
        import pandas as pd
        now = pd.Timestamp.now()
        tmp = pd.DataFrame([{
            "text": text, "status": status,
            "days_to_due": 7, "task_age_days": 0, "text_len": len(text.split())
        }])
        pred_prio = prio_model.predict(tmp)[0]
        st.success(f"Predicted Type: {pred_type}  |  Predicted Priority: {pred_prio}")

    st.subheader("Team load")
    loads = current_load(df)
    st.write(loads)

# src/train_priority_model.py
import json
from pathlib import Path
import pandas as pd
import numpy as np
from dateutil import parser
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from joblib import dump

Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

df = pd.read_csv("data/tasks.csv").dropna(subset=["text","priority"])
now = pd.Timestamp.now()
df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
df["due_date"] = pd.to_datetime(df["due_date"], errors="coerce")
df["days_to_due"] = (df["due_date"] - now).dt.days.fillna(7)
df["task_age_days"] = (now - df["created_at"]).dt.days.fillna(0)
df["text_len"] = df["text"].str.split().str.len().fillna(0)

X = df[["text","status","days_to_due","task_age_days","text_len"]]
y = df["priority"].astype(str)

from xgboost import XGBClassifier
use_xgb = True
try:
    XGBClassifier()
except Exception:
    use_xgb = False

def build_pipeline(clf):
    pre = ColumnTransformer([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1,2), min_df=2), "text"),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["status"]),
        ("num", "passthrough", ["days_to_due","task_age_days","text_len"])
    ], remainder="drop", sparse_threshold=0.3)
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    return pipe

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

# RandomForest
rf = RandomForestClassifier(class_weight="balanced", n_estimators=200, random_state=42)
rf_pipe = build_pipeline(rf)
rf_pipe.fit(X_train, y_train)
rf_pred = rf_pipe.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)
rf_report = classification_report(y_test, rf_pred, output_dict=True)

best_model, best_name, best_acc, best_report = rf_pipe, "RandomForest", rf_acc, rf_report

# Try XGBoost if available
if use_xgb:
    xgb = XGBClassifier(use_label_encoder=False, eval_metric="mlogloss", random_state=42, n_estimators=200)
    xgb_pipe = build_pipeline(xgb)
    xgb_pipe.fit(X_train, y_train)
    xgb_pred = xgb_pipe.predict(X_test)
    xgb_acc = accuracy_score(y_test, xgb_pred)
    xgb_report = classification_report(y_test, xgb_pred, output_dict=True)
    if xgb_acc > best_acc:
        best_model, best_name, best_acc, best_report = xgb_pipe, "XGBoost", xgb_acc, xgb_report

dump(best_model, "models/priority_model.joblib")
with open("reports/priority_metrics.json","w") as f:
    json.dump({"model":best_name,"accuracy":best_acc,"report":best_report}, f, indent=2)

print(f"Saved models/priority_model.joblib | best={best_name} acc={best_acc:.3f}")


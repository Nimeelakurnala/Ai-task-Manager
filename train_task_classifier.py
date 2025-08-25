# src/train_task_classifier.py
import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score
from joblib import dump

Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

df = pd.read_csv("data/tasks.csv").dropna(subset=["text","task_type"])
X = df["text"].astype(str)
y = df["task_type"].astype(str)
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

# NB pipeline
nb_pipe = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1,2), min_df=2)),
    ("clf", MultinomialNB())
])
nb_pipe.fit(X_train, y_train)
nb_pred = nb_pipe.predict(X_test)
nb_acc = accuracy_score(y_test, nb_pred)
nb_report = classification_report(y_test, nb_pred, output_dict=True)

# SVM pipeline with small grid
svm_pipe = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1,2), min_df=2)),
    ("clf", LinearSVC())
])
params = {"clf__C":[0.5,1.0,2.0]}
grid = GridSearchCV(svm_pipe, params, cv=3, n_jobs=-1)
grid.fit(X_train, y_train)
svm_pred = grid.predict(X_test)
svm_acc = accuracy_score(y_test, svm_pred)
svm_report = classification_report(y_test, svm_pred, output_dict=True)

# choose best
if svm_acc >= nb_acc:
    best = grid.best_estimator_
    best_name = "LinearSVC"
    best_acc = svm_acc
    best_report = svm_report
else:
    best = nb_pipe
    best_name = "MultinomialNB"
    best_acc = nb_acc
    best_report = nb_report

dump(best, "models/task_type_model.joblib")
with open("reports/task_type_metrics.json","w") as f:
    json.dump({"model":best_name,"accuracy":best_acc,"report":best_report}, f, indent=2)

print(f"Saved models/task_type_model.joblib | best={best_name} acc={best_acc:.3f}")

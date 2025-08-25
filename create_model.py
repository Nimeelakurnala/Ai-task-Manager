from sklearn.dummy import DummyClassifier  # Placeholder model
import joblib
from pathlib import Path

MODELS = Path("models")
MODELS.mkdir(exist_ok=True)  # Create models folder if missing

model = DummyClassifier()  # Replace with your real model
joblib.dump(model, MODELS / "priority_model.joblib")
print("Model created!")
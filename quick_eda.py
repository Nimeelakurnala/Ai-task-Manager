# src/quick_eda.py
import pandas as pd
df = pd.read_csv("data/tasks.csv")
print("rows, cols:", df.shape)
print("\nTask types distribution:\n", df["task_type"].value_counts())
print("\nPriority distribution:\n", df["priority"].value_counts())
print("\nStatus distribution:\n", df["status"].value_counts())
print("\nSample rows:\n", df.head(5).to_string(index=False))
df.describe(include='all').to_csv("reports/eda_summary.csv")
print("\nSaved reports/eda_summary.csv")

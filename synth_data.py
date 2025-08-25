# src/synth_data.py
from pathlib import Path
import random, pandas as pd
from datetime import datetime, timedelta

random.seed(42)

TITLES = [
  "Fix login bug", "Design landing page", "Write unit tests", "Prepare sprint report",
  "Update database schema", "Refactor API", "Set up CI/CD", "Customer follow-up",
  "Add forgot password", "Optimize SQL query", "Create onboarding docs", "Resolve payment failure"
]
DESCS = [
  "User gets 500 on login after recent deploy.",
  "Create hero section with CTA and responsive layout.",
  "Increase coverage to 85% across services.",
  "Summarize progress for sprint review.",
  "Add nullable columns and migrate existing rows.",
  "Improve readability and modularity.",
  "Run lint, tests, and build on every push.",
  "Email customer about feature request and timeline.",
  "Implement OTP and email flow for reset.",
  "Slow query on orders needs index.",
  "Write docs for new devs onboarding.",
  "Investigate failing Stripe webhook retries."
]
ASSIGNEES = ["Alex", "Sam", "Priya", "Lee", "Nisha", "Arun"]

def infer_type(text: str) -> str:
    t = text.lower()
    if any(k in t for k in ["bug", "error", "fail", "exception", "500", "crash"]): return "Bug"
    if any(k in t for k in ["design", "page", "ui", "ux", "landing"]): return "Feature"
    if any(k in t for k in ["test", "docs", "document", "coverage", "onboarding"]): return "Chore"
    if any(k in t for k in ["optimize", "refactor", "performance", "index"]): return "Improvement"
    return random.choice(["Bug","Feature","Chore","Improvement"])

PRIORITIES = ["Low","Medium","High","Critical"]
STATUSES   = ["Backlog","To Do","In Progress","In Review","Done"]

def rand_date(start_days=120):
    start = datetime.now() - timedelta(days=start_days)
    return start + timedelta(days=random.randint(0, start_days))

def main(n=600):
    rows=[]
    for i in range(n):
        title = random.choice(TITLES)
        desc  = random.choice(DESCS)
        text  = f"{title}. {desc}"
        task_type = infer_type(text)
        pr = random.choices(PRIORITIES, weights=[2,4,3,1])[0]
        st = random.choices(STATUSES,   weights=[3,3,2,1,1])[0]
        created = rand_date().date().isoformat()
        due = (datetime.now() + timedelta(days=random.randint(-3, 30))).date().isoformat()
        rows.append({
            "source": "synthetic",
            "task_id": f"SYN-{i+1}",
            "title": title,
            "description": desc,
            "text": text,
            "task_type": task_type,
            "priority": pr,
            "status": st,
            "assignee": random.choice(ASSIGNEES),
            "created_at": created,
            "due_date": due
        })
    Path("data").mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv("data/tasks.csv", index=False)
    print("Saved data/tasks.csv")

if __name__ == "__main__":
    main()
    


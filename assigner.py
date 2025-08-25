# src/assigner.py
from collections import defaultdict

WEIGHTS = {"Critical":5, "High":3, "Medium":2, "Low":1}

def current_load(df):
    loads = defaultdict(int)
    open_mask = ~df["status"].isin(["Done"])
    for _, r in df[open_mask].iterrows():
        assignee = r.get("assignee") or "Unassigned"
        loads[assignee] += WEIGHTS.get(r.get("priority","Medium"),2)
    return dict(loads)

def suggest_assignee(loads, candidate_pool=None):
    items = [(k,v) for k,v in loads.items() if (candidate_pool is None or k in candidate_pool)]
    if not items:
        return "Unassigned"
    return sorted(items, key=lambda kv: kv[1])[0][0]

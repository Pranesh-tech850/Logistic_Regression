"""Trains model 1 (same person in two trees) and tests it.   python3 train_same_person.py
data/same_person_train.csv: every row is two records, is_same_person = 1 or 0"""
import csv
import json
from pathlib import Path

from sklearn.linear_model import LogisticRegression

from matcher import MODEL_FILE, SUGGEST_AT

DATA = Path(__file__).parent / "data"


def read(name):
    with open(DATA / name, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    columns = [c for c in rows[0] if c not in ("name_a", "name_b", "is_same_person")]
    return columns, [[float(r[c]) for c in columns] for r in rows], [int(r["is_same_person"]) for r in rows]


columns, X, y = read("same_person_train.csv")
_, X_test, y_test = read("same_person_test.csv")
print(f"Training pairs: {len(y)}, same person: {sum(y)}")
model = LogisticRegression(max_iter=5000).fit(X, y)

sure = model.predict_proba(X_test)[:, 1] >= SUGGEST_AT
right = sum(1 for s, answer in zip(sure, y_test) if s and answer)
print(f"\nTEST ON NEW FAMILIES ({len(y_test)} pairs)")
print(f"  Right when {SUGGEST_AT:.0%} sure:  {right / sure.sum():.2%}")
print(f"  Same people found:     {right / sum(y_test):.2%}")

weights = dict(zip(columns, map(float, model.coef_[0])))
print("\nWHAT IT LEARNED (+ means more likely the same person)")
for name, weight in sorted(weights.items(), key=lambda x: -x[1]):
    print(f"  {name:18s} {weight:+.2f}")
MODEL_FILE.write_text(json.dumps({"intercept": float(model.intercept_[0]), "weights": weights}, indent=2), encoding="utf-8")
print(f"\nSaved {MODEL_FILE.name}")

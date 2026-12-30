"""Trains model 2 (possible relatives) and tests it on families it has never seen.   python3 train_relatives.py"""
import csv
import json
from collections import defaultdict
from itertools import combinations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from make_relatives_data import DATA
from relatives import MODEL_FILE, SHOW_AT, SHOW_BEST, Users


def read(name):
    with open(DATA / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


train, test = read("relatives_train.csv"), read("relatives_test.csv")
names = [k for k in train[0] if k not in ("group", "user_a", "user_b", "is_related")]
numbers = lambda rows: [[float(r[k]) for k in names] for r in rows]
labels = lambda rows: [int(r["is_related"]) for r in rows]
print(f"Training pairs: {len(train)}, relatives: {sum(labels(train))}")
print(f"Testing pairs:  {len(test)}, relatives: {sum(labels(test))}")

lr = LogisticRegression(max_iter=5000).fit(numbers(train), labels(train))
rf = RandomForestClassifier(300, min_samples_leaf=10, random_state=42, n_jobs=-1).fit(numbers(train), labels(train))

# Everyone in the test groups, to count who SHOULD get a suggestion
groups = defaultdict(list)
for u in read("relatives_users_test.csv"):
    groups[u["group"]].append(u)
has_relative = {(g, x["user_id"]) for g, us in groups.items() for a, b in combinations(us, 2)
                if a["real_family"] == b["real_family"] for x in (a, b)}


def check(title, suggestions):
    """suggestions: [(score, group, me, other, is_related)], best 3 per user are shown"""
    mine = defaultdict(list)
    for s in suggestions:
        mine[s[1], s[2]].append(s)
    shown = [s for v in mine.values() for s in sorted(v, key=lambda s: -s[0])[:SHOW_BEST]]
    helped = {(s[1], s[2]) for s in shown if s[4]}
    print(f"  {title:34s} shown {len(shown):6d}   really relatives {sum(s[4] for s in shown) / max(1, len(shown)):6.1%}"
          f"   users with a relative who get one {len(helped) / len(has_relative):6.1%}")


def both_ways(rows, scores, at):
    return [(p, r["group"], x, y, int(r["is_related"])) for r, p in zip(rows, scores) if p >= at
            for x, y in ((r["user_a"], r["user_b"]), (r["user_b"], r["user_a"]))]


print("\nTEST ON NEW FAMILIES")
same_name = [(0, g, x["user_id"], y["user_id"], int(a["real_family"] == b["real_family"]))
             for g, us in groups.items() for a, b in combinations(Users(us).rows, 2)
             if a["family"] and a["family"] == b["family"] for x, y in ((a, b), (b, a))]
check("Rule: same family name only", same_name)
check("Rule: same family name + place", both_ways(test, [int(r["family_same"]) * int(r["place_same"]) for r in test], 1))
for title, model in (("Logistic Regression", lr), ("Random Forest", rf)):
    p = model.predict_proba(numbers(test))[:, 1]
    for at in (SHOW_AT, 0.7, 0.9):
        check(f"{title}, {at:.0%} or more", both_ways(test, p, at))

print("\nWHAT IT LEARNED (+ means more likely relatives)")
for k, w in sorted(zip(names, lr.coef_[0]), key=lambda x: -x[1]):
    print(f"  {k:18s} {w:+.2f}")
MODEL_FILE.write_text(json.dumps({"intercept": float(lr.intercept_[0]), "weights": dict(zip(names, map(float, lr.coef_[0])))}, indent=2))
print("\nSaved model_relatives.json")

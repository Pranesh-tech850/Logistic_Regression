"""Level 1: "Pranesh might be your relative", from profile details only.
Used when a user has no relatives in the tree yet. It can never name the exact relation."""
import json
import re
from collections import Counter
from math import exp, log2
from pathlib import Path

MODEL_FILE = Path(__file__).parent / "model_relatives.json"
SHOW_AT = 0.50   # weakest suggestion we show
SHOW_BEST = 3    # suggestions per user
BLEND = 200      # how many users are needed before real counts take over

SOUND_RULES = [
    (r"[^a-z]", ""), (r"x", "ks"), (r"ck", "k"), (r"ph", "f"), (r"([bcdgkst])h", r"\1"),
    (r"w", "v"), (r"z", "s"), (r"ee|y$", "i"), (r"oo", "u"), (r"(.)\1+", r"\1"),
]


def sound_key(text):
    """Same key for spellings that sound alike: Lakshmi/Laxmi"""
    key = str(text or "").lower()
    for pattern, new in SOUND_RULES:
        key = re.sub(pattern, new, key)
    return key


class Users:
    """users: [{user_id, name, family_name, father_name, native_place, mother_tongue}]"""

    def __init__(self, rows):
        self.rows = [dict(r, family=sound_key(r["family_name"]), father=sound_key(r["father_name"]),
                          place=sound_key(r["native_place"]), tongue=sound_key(r["mother_tongue"])) for r in rows]
        self.count = {k: Counter(r[k] for r in self.rows if r[k]) for k in ("family", "father", "place")}
        self.typical = {"family": 0.01, "father": 0.02, "place": 0.03}

    def rarity(self, field, value):
        """High for a rare value, low for a common one"""
        c = self.count[field]
        return -log2((c[value] + BLEND * self.typical[field]) / (sum(c.values()) + BLEND))


def same_details(a, b):
    return [k for k in ("family", "father", "place") if a[k] and a[k] == b[k]]


def is_candidate(a, b):
    """One equal detail is never enough: two of family name, father's name, native place"""
    return len(same_details(a, b)) >= 2


def features(users, a, b):
    f = {}
    for k in ("family", "father", "place"):
        known = bool(a[k] and b[k])
        same = known and a[k] == b[k]
        f[f"{k}_same"] = int(same)
        f[f"{k}_rarity"] = round(users.rarity(k, a[k]), 3) if same else 0.0
        f[f"{k}_different"] = int(known and not same)
    both = bool(a["tongue"] and b["tongue"])
    f["tongue_same"] = int(both and a["tongue"] == b["tongue"])
    f["tongue_different"] = int(both and a["tongue"] != b["tongue"])
    f["user_count"] = round(log2(max(200, len(users.rows))), 3)
    return f


def load_model():
    return json.loads(MODEL_FILE.read_text(encoding="utf-8"))


def probability(model, f):
    return 1 / (1 + exp(-(model["intercept"] + sum(w * f[k] for k, w in model["weights"].items()))))


REASONS = {"family": "same family name", "father": "same father's name", "place": "same native place"}


def possible_relatives(users, me, model, known=()):
    """known: names already related to me. They are skipped, so they do not use up the best 3."""
    found = []
    for other in users.rows:
        if other["user_id"] != me["user_id"] and other["name"] not in known and is_candidate(me, other):
            p = probability(model, features(users, me, other))
            if p >= SHOW_AT:
                found.append((p, other, [REASONS[k] for k in same_details(me, other)]))
    return sorted(found, key=lambda x: -x[0])[:SHOW_BEST]

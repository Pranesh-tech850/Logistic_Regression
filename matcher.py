"""Finds the SAME real person written in two different family trees.

Two ways to score a pair of records:
  1. the TRAINED model in model_same_person.json (made by train_same_person.py), used when that file exists
  2. fixed points (Fellegi-Sunter), used when that file is missing:
         points = log2(m / u)
         m = how often the detail agrees when it IS the same person
         u = how often it agrees by chance between two different people
The safety rules around the score are the same for both.
"""
import json
import re
import unicodedata
from collections import Counter
from math import log, log2
from pathlib import Path

SUGGEST_AT = 0.95  # sure enough to join two trees
ASK_AT = 0.60      # only sure enough to ask "is this the same person?"
BLEND = 200        # how many people are needed before real name counts take over
MODEL_FILE = Path(__file__).parent / "model_same_person.json"
FAMILY = ("father", "mother", "spouse", "siblings", "children")


# ---------------- names ----------------

SOUND_RULES = [
    (r"x", "ks"), (r"ck", "k"), (r"ph", "f"), (r"([bcdgkst])h", r"\1"), (r"w", "v"),
    (r"z", "s"), (r"ee|y$", "i"), (r"oo", "u"), (r"(.)\1+", r"\1"),
]


def sound_key(name):
    """Same key for spellings that sound alike: Lakshmi/Laxmi, Praneshwar/Praneshvar"""
    key = re.sub(r"[^a-z]", "", unicodedata.normalize("NFKD", str(name or "").lower()))
    for pattern, new in SOUND_RULES:
        key = re.sub(pattern, new, key)
    return key


def jaro_winkler(a, b):
    """Similarity of two words, 0 to 1"""
    if a == b:
        return 1.0 if a else 0.0
    if not a or not b:
        return 0.0
    reach = max(0, max(len(a), len(b)) // 2 - 1)
    used = [False] * len(b)
    hits_a = []
    for i, letter in enumerate(a):
        for j in range(max(0, i - reach), min(len(b) - 1, i + reach) + 1):
            if not used[j] and b[j] == letter:
                used[j] = True
                hits_a.append(letter)
                break
    if not hits_a:
        return 0.0
    hits_b = [letter for j, letter in enumerate(b) if used[j]]
    swaps = sum(x != y for x, y in zip(hits_a, hits_b)) / 2
    m = len(hits_a)
    jaro = (m / len(a) + m / len(b) + (m - swaps) / m) / 3
    prefix = 0
    while prefix < min(4, len(a), len(b)) and a[prefix] == b[prefix]:
        prefix += 1
    return jaro + prefix * 0.1 * (1 - jaro)


def compare_names(a, b):
    """'same', 'close' or 'different'"""
    x, y = sound_key(a), sound_key(b)
    if x == y:
        return "same"
    # Priya / Priyanka: one name continuing the other is usually a different person
    if abs(len(x) - len(y)) >= 2:
        return "different"
    return "close" if jaro_winkler(x, y) >= 0.9 else "different"


# ---------------- preparing the records ----------------

class Person:
    def __init__(self, row):
        self.id = row["id"]
        self.tree = row["treeId"]
        self.name = row["name"]
        self.gender = row.get("gender")
        self.year = row.get("birthYear")
        self.key = sound_key(self.name)
        self.place = sound_key(row.get("place"))
        self.father = None
        self.mother = None
        self.spouses = []
        self.siblings = {}  # id -> Person
        self.children = []


def share_of(keys, typical):
    """How common is each value? Small samples are misleading (3 Priyas out of 16 people),
    so the counts are blended with a typical share."""
    counts = Counter(k for k in keys if k)
    total = sum(counts.values())
    return lambda key: min(0.5, (counts[key] + BLEND * typical) / (total + BLEND))


class Records:
    """people:        [{id, treeId, name, gender, birthYear, place}]
    relationships: [{type: parent | spouse | sibling, a, b}]   (parent: a is b's parent)"""

    def __init__(self, people, relationships):
        self.by_id = {row["id"]: Person(row) for row in people}
        for r in relationships:
            a, b = self.by_id.get(r["a"]), self.by_id.get(r["b"])
            if not a or not b:
                continue
            if r["type"] == "parent":
                if a.gender == "M":
                    b.father = a
                if a.gender == "F":
                    b.mother = a
                a.children.append(b)
            elif r["type"] == "spouse":
                a.spouses.append(b)
                b.spouses.append(a)
            elif r["type"] == "sibling":
                a.siblings[b.id] = b
                b.siblings[a.id] = a
        self._share_parents()
        for p in self.by_id.values():
            for parent in (p.father, p.mother):
                for child in parent.children if parent else []:
                    if child is not p:
                        p.siblings[child.id] = child
        self.name_share = share_of([p.key for p in self.by_id.values()], 0.02)
        self.place_share = share_of([p.place for p in self.by_id.values()], 0.05)

    def _share_parents(self):
        """Brothers and sisters share parents, even if only one of them has them filled in"""
        changed = True
        while changed:
            changed = False
            for p in self.by_id.values():
                for s in p.siblings.values():
                    for side in ("father", "mother"):
                        parent = getattr(s, side)
                        if parent and not getattr(p, side):
                            setattr(p, side, parent)
                            parent.children.append(p)
                            changed = True


# ---------------- scoring one pair ----------------

def points(m, u):
    return log2(m / u)


def name_points(rec, a, b):
    level = compare_names(a.name, b.name)
    if level == "same":
        return points(0.9, rec.name_share(a.key))
    return points(0.07, 0.02) if level == "close" else points(0.03, 0.95)


def overlap_points(rec, list_a, list_b, miss):
    """Do the two people have a relative with the same name? None = not known"""
    if not list_a or not list_b:
        return None
    best = miss
    for x in list_a:
        for y in list_b:
            if x.gender == y.gender and x.key == y.key:
                chance = min(0.5, rec.name_share(x.key) * len(list_a) * len(list_b))
                best = max(best, points(0.7, chance))
    return best


def features(rec, a, b, why):
    """The numbers the trained model looks at. Missing details are all 0."""
    f = {}

    def name(label, x, y):
        level = compare_names(x.name, y.name)
        f[label + "_same"] = float(level == "same")
        f[label + "_close"] = float(level == "close")
        f[label + "_different"] = float(level == "different")
        f[label + "_rarity"] = -log2(rec.name_share(x.key)) if level == "same" else 0.0

    name("name", a, b)
    del f["name_different"], f["name_same"]  # different is never scored; same = not close
    if a.year and b.year:
        gap = abs(a.year - b.year)
        f["year_same"], f["year_near"], f["year_far"] = float(gap == 0), float(1 <= gap <= 2), float(gap > 2)
    if a.place and b.place:
        f["place_same"], f["place_different"] = float(a.place == b.place), float(a.place != b.place)
    for side in ("father", "mother"):
        if getattr(a, side) and getattr(b, side):
            name(side, getattr(a, side), getattr(b, side))
    for kin in ("spouse", "siblings", "children"):
        if kin in why:
            f[kin + "_match"], f[kin + "_miss"] = float(why[kin] > 0), float(why[kin] <= 0)
    f["people_count"] = log2(max(200, len(rec.by_id)))
    return f


def load_model(path=MODEL_FILE):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def model_points(model, f):
    """Logistic regression by hand: intercept + weight x value, grouped so it can be explained"""
    why = {"start": model["intercept"] / log(2)}
    for key, value in f.items():
        weight = model["weights"].get(key, 0.0)
        if value and weight:
            group = "start" if key == "people_count" else key.split("_")[0]
            why[group] = why.get(group, 0.0) + weight * value / log(2)
    return why


def score_pair(rec, a, b, model=None):
    """None when they cannot be the same person"""
    if a.tree == b.tree or (a.gender and b.gender and a.gender != b.gender):
        return None

    # The person's OWN name and birth year must fit. Family details alone are not enough,
    # because two sisters share the same father, mother and native place.
    level = compare_names(a.name, b.name)
    if level == "different":
        return None
    gap = abs(a.year - b.year) if a.year and b.year else None
    if gap is not None and gap > 5:
        return None
    if level == "close" and (gap is None or gap > 2):
        return None

    why = {"name": name_points(rec, a, b)}
    if gap is not None:
        why["birthYear"] = points(0.7, 0.015) if gap == 0 else points(0.22, 0.06) if gap <= 2 else points(0.05, 0.1)
    if a.place and b.place:
        share = rec.place_share(a.place)
        why["place"] = points(0.85, share) if a.place == b.place else points(0.15, 1 - share)
    if a.father and b.father:
        why["father"] = name_points(rec, a.father, b.father)
    if a.mother and b.mother:
        why["mother"] = name_points(rec, a.mother, b.mother)
    extra = {
        "spouse": overlap_points(rec, a.spouses, b.spouses, points(0.07, 0.95)),
        "siblings": overlap_points(rec, list(a.siblings.values()), list(b.siblings.values()), points(0.4, 0.9)),
        "children": overlap_points(rec, a.children, b.children, points(0.4, 0.9)),
    }
    why.update({k: v for k, v in extra.items() if v is not None})

    # Starting point: any two records are almost certainly different people.
    # The more people in the app, the more proof is needed.
    family_agrees = any(why.get(k, 0) > 0 for k in FAMILY)
    if model:
        why = model_points(model, features(rec, a, b, why))
        total = sum(why.values())
    else:
        total = log2(1 / max(200, len(rec.by_id))) + sum(why.values())
    return {
        "a": a.id, "b": b.id, "points": total, "probability": 1 / (1 + 2 ** -min(1000, max(-1000, total))),
        # Same name, birth year and town can still be two different people.
        # Without one agreeing relative we may ask, but never join the trees.
        "familyAgrees": family_agrees,
        "unclear": False, "why": why,
    }


def candidate_pairs(rec):
    # Shortlist: only names starting with the same sound, so not everyone is compared
    blocks = {}
    for p in rec.by_id.values():
        if p.key:
            blocks.setdefault(p.key[0], []).append(p)
    for block in blocks.values():
        for i, a in enumerate(block):
            for b in block[i + 1:]:
                yield a, b


def score_all(rec, model=None):
    scored = (score_pair(rec, a, b, model) for a, b in candidate_pairs(rec))
    pairs = [s for s in scored if s and s["probability"] >= ASK_AT]
    pairs.sort(key=lambda s: -s["points"])

    # Two people in one tree look almost equally good -> not sure, so ask instead
    best = {}
    for s in pairs:
        for me, other in ((s["a"], s["b"]), (s["b"], s["a"])):
            first = best.setdefault((me, rec.by_id[other].tree), s)
            if first is not s and first["points"] - s["points"] < 3:
                first["unclear"] = s["unclear"] = True
    return pairs


# ---------------- grouping records into real people ----------------

class Groups:
    """One group = one real person. It never holds two people of the same tree."""

    def __init__(self, rec):
        self.rec = rec
        self.leader = {i: i for i in rec.by_id}
        self.members = {i: [i] for i in rec.by_id}

    def find(self, i):
        while self.leader[i] != i:
            i = self.leader[i]
        return i

    def can_join(self, a, b):
        tree = lambda i: self.rec.by_id[i].tree
        return not {tree(i) for i in self.members[a]} & {tree(i) for i in self.members[b]}

    def join(self, a, b):
        self.leader[b] = a
        self.members[a] = self.members[a] + self.members.pop(b)


def could_be_same(x, y):
    years_fit = not (x.year and y.year) or abs(x.year - y.year) <= 5
    return years_fit and compare_names(x.name, y.name) != "different"


MODEL = load_model()


def match_people(people, relationships, model=MODEL):
    """model=None uses the fixed points. Returns {groups, joined, questions}
    groups    [[record ids that are one real person], ...]
    joined    the sure matches, with the points that explain them
    questions the unsure ones: ask the user, never join them"""
    rec = Records(people, relationships)
    groups = Groups(rec)
    joined, ask = [], []

    for s in score_all(rec, model):
        A, B = rec.by_id[s["a"]], rec.by_id[s["b"]]
        a, b = groups.find(A.id), groups.find(B.id)
        parents_conflict = any(
            x and y and not could_be_same(x, y) for x, y in ((A.father, B.father), (A.mother, B.mother)))
        sure = s["probability"] >= SUGGEST_AT and s["familyAgrees"] and not s["unclear"] and not parents_conflict
        if not sure or (a != b and not groups.can_join(a, b)):
            ask.append(s)
            continue
        if a != b:
            groups.join(a, b)
        joined.append(s)

    # Same person -> same father and same mother. Repeated, because joining two fathers
    # can show that two grandfathers are the same person too.
    changed = bool(joined)
    while changed:
        changed = False
        for ids in list(groups.members.values()):
            if len(ids) < 2:
                continue
            for side in ("father", "mother"):
                parents = [p for p in (getattr(rec.by_id[i], side) for i in ids) if p]
                for other in parents[1:]:
                    x, y = groups.find(parents[0].id), groups.find(other.id)
                    if x != y and could_be_same(parents[0], other) and groups.can_join(x, y):
                        groups.join(x, y)
                        changed = True

    return {
        "groups": [ids for ids in groups.members.values() if len(ids) > 1],
        "joined": joined,
        "questions": [s for s in ask if groups.find(s["a"]) != groups.find(s["b"])],
    }

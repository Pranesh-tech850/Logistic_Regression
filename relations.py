"""Finds the path between two people (BFS) and gives it a relation name."""
from collections import deque

MAX_STEPS = 4
WORDS = {"parent": ("father", "mother"), "child": ("son", "daughter"),
         "sibling": ("brother", "sister"), "spouse": ("husband", "wife")}

# Path of steps -> relation name. A path that is not here is spelled out: "father's cousin"
NAMES = {}
for steps, name in {
    "parent father": "grandfather", "parent mother": "grandmother", "child son": "grandson", "child daughter": "granddaughter",
    "parent brother": "uncle", "parent sister": "aunt", "sibling son": "nephew", "sibling daughter": "niece",
    "spouse father": "father-in-law", "spouse mother": "mother-in-law", "child husband": "son-in-law", "child wife": "daughter-in-law",
    "spouse brother": "brother-in-law", "spouse sister": "sister-in-law", "sibling husband": "brother-in-law", "sibling wife": "sister-in-law",
    "parent sibling son": "cousin", "parent sibling daughter": "cousin", "spouse sibling son": "nephew-in-law", "spouse sibling daughter": "niece-in-law",
    "parent sibling husband": "uncle", "parent sibling wife": "aunt",
}.items():
    paths = [()]
    for step in steps.split():
        paths = [p + (w,) for p in paths for w in WORDS.get(step, (step,))]
    NAMES.update({p: name for p in paths})


def relation_name(path):
    path = tuple(path)
    if len(path) == 1:
        return path[0]
    for line in ("parent", "child"):
        if len(path) > 2 and all(word in WORDS[line] for word in path):  # straight up or down
            return "great-" * (len(path) - 2) + "grand" + path[-1]
    return NAMES.get(path) or f"{path[0]}'s {relation_name(path[1:])}"


def build_steps(people, links, leader):
    """person -> {neighbour: word}. leader maps every record to the real person it stands for."""
    steps, children = {}, {}
    gender = {}
    for p in people.values():
        gender[leader[p["id"]]] = gender.get(leader[p["id"]]) or p["gender"]

    def add(a, b, step):
        if a != b and gender[b]:
            steps.setdefault(a, {}).setdefault(b, WORDS[step][0 if gender[b] == "M" else 1])

    for link in links:
        a, b = leader[link["a"]], leader[link["b"]]
        if link["type"] == "parent":
            add(b, a, "parent")
            add(a, b, "child")
            children.setdefault(a, []).append(b)
        else:
            add(a, b, link["type"])
            add(b, a, link["type"])
    for brothers_sisters in children.values():
        for a in brothers_sisters:
            for b in brothers_sisters:
                add(a, b, "sibling")
    return steps


def find_paths(start, steps):
    """BFS: the shortest path from one person to everyone within MAX_STEPS"""
    paths, queue = {start: []}, deque([start])
    while queue:
        now = queue.popleft()
        for other, word in steps.get(now, {}).items():
            if other not in paths and len(paths[now]) < MAX_STEPS:
                paths[other] = paths[now] + [word]
                queue.append(other)
    return paths
"""Shows EVERYONE related to one user.   python3 show_all.py Pranesh
  1. people in the user's own tree
  2. people found in other trees, because one person is in both trees
  3. possible relatives, from profile details only
data/sample_family.csv: who is in each tree. data/sample_users.csv: profile details."""
import csv
import sys
from collections import deque
from pathlib import Path

from relatives import Users, load_model, possible_relatives
from matcher import match_people

DATA = Path(__file__).parent / "data"
MAX_STEPS = 4
GENDER = {"father": "M", "brother": "M", "son": "M", "husband": "M", "father-in-law": "M",
          "mother": "F", "sister": "F", "daughter": "F", "wife": "F", "mother-in-law": "F"}
# These need to know THROUGH whom (6th value in sample_family.csv). For example, a nephew is the
# son of one brother or sister:   Ravi,Hari,nephew,2017,Salem,Deepa
# relation: (gender, {relation of the person in between: link to that person})
THROUGH = {}
for man, woman, links in [
    ("grandfather", "grandmother", {"father": "parent", "mother": "parent"}),
    ("nephew", "niece", {"brother": "child", "sister": "child", "brother-in-law": "child", "sister-in-law": "child"}),
    ("uncle", "aunt", {"father": "sibling", "mother": "sibling", "uncle": "spouse", "aunt": "spouse"}),
    ("grandson", "granddaughter", {"son": "child", "daughter": "child"}),
    ("son-in-law", "daughter-in-law", {"son": "spouse", "daughter": "spouse"}),
    ("brother-in-law", "sister-in-law", {"wife": "sibling", "husband": "sibling", "brother": "spouse", "sister": "spouse"}),
]:
    THROUGH[man], THROUGH[woman] = ("M", links), ("F", links)
WORDS = {"parent": ("father", "mother"), "child": ("son", "daughter"),
         "sibling": ("brother", "sister"), "spouse": ("husband", "wife")}

# Path of steps -> relation name. A path that is not here is spelled out: "sister's father-in-law"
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
    return NAMES.get(path) or f"{path[0]}'s {relation_name(path[1:])}"


def read(name):
    with open(DATA / name, encoding="utf-8") as f:
        # restkey: a 6th value works even if the first line of the file has only 5 names
        rows = [{**r, "through": r.get("through") or (r.get("extra") or [""])[0]} for r in csv.DictReader(f, restkey="extra")]
    rows = [{k: (v or "").strip() for k, v in r.items() if k != "extra"} for r in rows]
    # The same person added twice: keep only the last line
    same = {"sample_users.csv": ("name",), "sample_family.csv": ("user", "name", "relation")}.get(name)
    if not same:
        return rows
    last = {}
    for r in rows:
        if r[same[0]]:
            last[tuple(r[k].lower() for k in same)] = r
    if len(last) < len(rows):
        print(f"Note: skipped {len(rows) - len(last)} repeated or empty line(s) in {name}", file=sys.stderr)
    return list(last.values())


def link_through(user, r, pid, relation_of, people):
    """Link for a relative of a relative, such as a grandfather or a nephew"""
    allowed = THROUGH[r["relation"]][1]
    choices = [p for p, rel in relation_of.items() if p.startswith(f"{user}/") and rel in allowed and p != pid]
    names = [people[p]["name"] for p in choices]
    if r["through"]:
        choices = [p for p in choices if people[p]["name"].lower() == r["through"].lower()]
    if len(choices) != 1:
        example = f"{user},{r['name']},{r['relation']},{r['birth_year']},{r['native_place']},{names[0] if names else 'NAME'}"
        who = " / ".join(allowed)
        sys.exit(f"{r['name']} is {user}'s {r['relation']}, but through whom?\n"
                 + (f"Add one of these names at the end: {', '.join(names)}\n  {example}" if names
                    else f"First add {user}'s {who}, then write that name at the end:\n  {example}"))
    other = choices[0]
    link = allowed[relation_of[other]]
    return {"parent": ("parent", pid, other), "child": ("parent", other, pid)}.get(link, (link, other, pid))


def load_trees(users):
    """Turns 'Kavitha is Suresh's wife' into parent / spouse / sibling links"""
    gender = {u["name"]: u["gender"] for u in users}
    people, links = {}, []
    trees, relation_of, later = {}, {}, []
    for r in read("sample_family.csv"):
        r["relation"] = r["relation"].lower()
        if r["relation"] != "self" and r["relation"] not in GENDER and r["relation"] not in THROUGH:
            sys.exit(f"Unknown relation '{r['relation']}' for {r['name']}. Use: self, {', '.join([*GENDER, *THROUGH])}")
        pid = f"{r['user']}/{r['name']}"
        if pid in people:
            sys.exit(f"{r['user']}'s tree has {r['name']} as both {relation_of[pid]} and {r['relation']}.\n"
                     f"Same person? Delete one line. Two people? Add an initial, for example '{r['name']} K'.")
        people[pid] = {"id": pid, "treeId": r["user"], "name": r["name"], "gender": GENDER.get(r["relation"]) or THROUGH.get(r["relation"], [None])[0] or gender.get(r["name"]),
                       "birthYear": int(r["birth_year"]) if r["birth_year"] else None, "place": r["native_place"] or None}
        relation_of[pid] = r["relation"]
        if r["relation"] in THROUGH:
            later.append((r, pid))
        trees.setdefault(r["user"], {}).setdefault(r["relation"], []).append(pid)
    for user, t in trees.items():
        if "self" not in t:
            sys.exit(f"{user}'s tree needs a line with the relation 'self'.")
        get = lambda *names: [p for n in names for p in t.get(n, [])]
        me, parents, spouse = t["self"][0], get("father", "mother"), get("wife", "husband")
        siblings, in_laws = get("brother", "sister"), get("father-in-law", "mother-in-law")
        if in_laws and not spouse:
            sys.exit(f"{user} has a father-in-law or mother-in-law, so add the wife or husband too.")
        links += [("parent", p, c) for p in parents for c in [me] + siblings]
        links += [("sibling", me, s) for s in siblings]
        links += [("parent", p, c) for p in [me] + spouse for c in get("son", "daughter")]
        links += [("spouse", me, s) for s in spouse]
        links += [("parent", p, spouse[0]) for p in in_laws]
        links += [("spouse", *pair) for pair in (parents, in_laws) if len(pair) == 2]
    grand = {}
    for r, pid in later:
        link = link_through(r["user"], r, pid, relation_of, people)
        links.append(link)
        if link[0] == "parent" and link[1] == pid:
            grand.setdefault(link[2], []).append(pid)
    links += [("spouse", *pair) for pair in grand.values() if len(pair) == 2]
    return people, [{"type": t, "a": a, "b": b} for t, a, b in links]


def find_paths(start, people, links, leader):
    """BFS: the shortest path from the user to everyone else"""
    next_to, kids = {}, {}

    def add(a, b, step):
        if a != b:
            word = WORDS[step][0 if gender[b] == "M" else 1]
            next_to.setdefault(a, {}).setdefault(b, word)

    gender = {leader[p["id"]]: p["gender"] for p in people.values()}
    joined = [(l["type"], leader[l["a"]], leader[l["b"]]) for l in links]
    for t, a, b in joined:
        if t == "parent":
            add(b, a, "parent"), add(a, b, "child")
            kids.setdefault(a, []).append(b)
        else:
            add(a, b, t), add(b, a, t)
    for brothers_sisters in kids.values():
        for a in brothers_sisters:
            for b in brothers_sisters:
                add(a, b, "sibling")
    paths, queue = {start: []}, deque([start])
    while queue:
        now = queue.popleft()
        for other, word in next_to.get(now, {}).items():
            if other not in paths and len(paths[now]) < MAX_STEPS:
                paths[other] = paths[now] + [word]
                queue.append(other)
    return paths


def main():
    wanted = " ".join(sys.argv[1:]).strip() or "Pranesh"
    rows = read("sample_users.csv")
    users = Users(rows)
    me = next((u for u in users.rows if u["name"].lower() == wanted.lower()), None)
    if not me:
        sys.exit(f"{wanted} is not in sample_users.csv. Known: {', '.join(u['name'] for u in rows)}")
    people, links = load_trees(rows)
    result = match_people(list(people.values()), links)
    leader = {pid: pid for pid in people}
    for group in result["groups"]:
        leader.update({pid: group[0] for pid in group})

    own, other, shown = [], [], {me["name"]}
    start = f"{me['name']}/{me['name']}"
    if start in people:
        in_my_tree = {leader[p] for p in people if people[p]["treeId"] == me["name"]}
        for person, path in find_paths(leader[start], people, links, leader).items():
            if path:
                (own if person in in_my_tree else other).append((person, path))
                shown |= {people[p]["name"] for p in people if leader[p] == person and people[p]["treeId"] == people[p]["name"]}

    def table(title, found):
        print(f"\n{title}")
        for person, path in found:
            print(f"  {people[person]['name']:10s} {relation_name(path):28s} {' -> '.join(path)}")
        if not found:
            print("  none")

    print(f"\n=== EVERYONE RELATED TO {me['name'].upper()} ===")
    table("1. IN THE OWN TREE", own)
    table("2. FOUND IN OTHER TREES", other)
    for s in result["joined"]:
        if other and me["name"] in (people[s["a"]]["treeId"], people[s["b"]]["treeId"]):
            print(f"     joined because {s['a']} = {s['b']}  {min(99.9, s['probability'] * 100):.1f}%")
    print("\n3. MIGHT BE A RELATIVE (profile details only)")
    maybe = possible_relatives(users, me, load_model(), shown)
    for p, u, why in maybe:
        print(f"  {u['name']:10s} {p:.0%}   {' + '.join(why)}")
    if not maybe:
        print("  none")
    print(f"\nTotal: {len(own)} in the own tree, {len(other)} from other trees, {len(maybe)} possible\n")


if __name__ == "__main__":
    main()

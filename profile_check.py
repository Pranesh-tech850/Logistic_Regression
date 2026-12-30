"""A new user fills in ONLY a profile. Who might be a relative, and how?
    python3 profile_check.py Kumar          one user
    python3 profile_check.py                everyone
    python3 profile_check.py --reset        write the two sample CSV files again (keeps a backup)
Reads data/profile_users.csv (the profile page) and data/profile_family.csv (family trees, if any).

How it works
  1. Every profile becomes a small family tree: the user, the parents and the grandparents.
  2. Trained model 1 (matcher.py) finds people who are surely the same: "may be your uncle".
  3. Rules find people who could be the same: "might be your uncle", to be asked with Yes / No.
  4. BFS (show_all.py) turns the shared person into the relation.
  5. Nothing found? Trained model 2 (relatives.py) can still say "might be a relative"."""
import csv
import sys

import show_all
from matcher import Records, compare_names, match_people, sound_key
from relatives import Users, load_model, possible_relatives

show_all.THROUGH["cousin-brother"] = ("M", {"uncle": "child", "aunt": "child"})
show_all.THROUGH["cousin-sister"] = ("F", {"uncle": "child", "aunt": "child"})

# profile field: (whose parent, gender)
PARENTS = {"father_name": ("self", "M"), "mother_name": ("self", "F"),
           "fathers_father": ("father_name", "M"), "fathers_mother": ("father_name", "F"),
           "mothers_father": ("mother_name", "M"), "mothers_mother": ("mother_name", "F")}
SAME_FAMILY_NAME = ("self", "father_name", "fathers_father")


SAMPLE = {
    "profile_users.csv": """name,gender,birth_year,surname,native_place,mother_tongue,father_name,mother_name,fathers_father,fathers_mother,mothers_father,mothers_mother
Praneshwar,M,1972,Karakudi,Madurai,Tamil,Ganesan,Lakshmi,,,,
Kumar,M,1998,Malaiveedu,Usilampatti,Tamil,Ravi,Devi,,Selvi,,
Pranesh,M,1970,Pudhukulam,Theni,Tamil,Raman,Kamala,,,,
Nitish,M,1999,Pudhukulam,Theni,Tamil,Prabhu,Meera,Raman,Kamala,,
Anitha,F,2001,Pudhukulam,Theni,Tamil,Mohan,Uma,Raman,Kamala,,
Karthi,M,1990,Nellakadu,Erode,Tamil,Raman,Vani,,,,
""",
    "profile_family.csv": """user,name,relation,birth_year,native_place,through
Praneshwar,Praneshwar,self,1972,Madurai,
Praneshwar,Lakshmi,mother,1950,Usilampatti,
Praneshwar,Selvi,aunt,1948,Usilampatti,Lakshmi
Praneshwar,Ravi,cousin-brother,1970,Usilampatti,Selvi
""",
}


def reset():
    for name, text in SAMPLE.items():
        file = show_all.DATA / name
        if file.exists():
            file.replace(file.with_name(file.stem + "_backup.csv"))
        file.write_text(text, encoding="utf-8")
        print(f"Wrote {file}")


def read(name):
    """Reads a CSV file, also when an app added a hidden character, blank lines or ; or lost the first line"""
    file = show_all.DATA / name
    if not file.exists():
        sys.exit(f"{file} is missing. Create it with:  python3 profile_check.py --reset")
    lines = [line for line in file.read_text(encoding="utf-8-sig", errors="replace").splitlines() if line.strip(" ,;\t")]
    columns = SAMPLE[name].splitlines()[0].split(",")
    comma = max(",;\t", key=lines[0].count) if lines else ","
    rows = [[value.strip() for value in row] for row in csv.reader(lines, delimiter=comma)]
    header = [value.lower() for value in rows[0]] if rows else []
    if set(columns[:3]) <= set(header):
        columns, rows = header, rows[1:]
    elif not (rows and len(rows[0]) >= 5 and (rows[0][1] in ("M", "F") if name == "profile_users.csv" else rows[0][0] == rows[0][1])):
        sys.exit(f"{file} has the wrong contents.\nIts first line is:  {lines[0][:100] if lines else '(empty file)'}\n"
                 f"It should be:       {','.join(columns)}\nTo write the sample file again:  python3 profile_check.py --reset")
    return [dict.fromkeys(SAMPLE[name].splitlines()[0].split(","), "") | dict(zip(columns, row)) for row in rows]


def read_trees(rows):
    """Uses the same tree builder as show_all.py, but for profile_family.csv"""
    original = show_all.read
    show_all.read = lambda _: read("profile_family.csv")
    try:
        return show_all.load_trees([{"name": r["name"], "gender": r["gender"]} for r in rows])
    finally:
        show_all.read = original


def add_profiles(rows, people, links):
    """Adds the parents and grandparents from every profile to that user's tree"""
    family = {}  # person -> (surname, native place) for the user and the father's line
    parent_of = {(l["b"], people[l["a"]]["gender"]): l["a"] for l in links if l["type"] == "parent"}
    for r in rows:
        user = r["name"]
        me = f"{user}/{user}"
        people.setdefault(me, {"id": me, "treeId": user, "name": user, "gender": r["gender"], "birthYear": None, "place": None})
        people[me]["birthYear"] = people[me]["birthYear"] or (int(r["birth_year"]) if r["birth_year"] else None)
        people[me]["place"] = people[me]["place"] or r["native_place"] or None
        ids = {"self": me}
        for field, (child, gender) in PARENTS.items():
            if child not in ids:
                continue
            person = parent_of.get((ids[child], gender))
            if not person and r[field]:
                person = f"{user}/{r[field]}"
                if person in people:
                    person += f" ({field})"
                people[person] = {"id": person, "treeId": user, "name": r[field], "gender": gender, "birthYear": None, "place": None}
                links.append({"type": "parent", "a": person, "b": ids[child]})
                other = parent_of.get((ids[child], "F" if gender == "M" else "M"))
                if other:
                    links.append({"type": "spouse", "a": person, "b": other})
                parent_of[ids[child], gender] = person
            if person:
                ids[field] = person
        for field in SAME_FAMILY_NAME:
            if field in ids:
                family[ids[field]] = (r["surname"], r["native_place"])
    return family


def could_be_same(a, b, family):
    """Reasons why two records could be one person, or None"""
    if a.gender != b.gender or compare_names(a.name, b.name) == "different":
        return None
    if a.year and b.year and abs(a.year - b.year) > 5:
        return None
    for x, y in ((a.father, b.father), (a.mother, b.mother)):
        if x and y and compare_names(x.name, y.name) == "different":
            return None
    same = lambda x, y: x.key == y.key and x.gender == y.gender
    reasons, against = [], 0
    for word, xs, ys in (("father", [a.father], [b.father]), ("mother", [a.mother], [b.mother]), ("husband or wife", a.spouses, b.spouses),
                         ("brother or sister", a.siblings.values(), b.siblings.values()), ("child", a.children, b.children)):
        shared = next((x.name for x in xs for y in ys if x and y and same(x, y)), None)
        if shared:
            reasons.append(f"same {word} ({shared})")
    related = len(reasons)
    (surname_a, place_a), (surname_b, place_b) = family.get(a.id, ("", "")), family.get(b.id, ("", ""))
    if surname_a and surname_b:
        if sound_key(surname_a) == sound_key(surname_b):
            reasons.append(f"same family name ({surname_a})")
            related += 1
        else:
            against += 1
    place_a, place_b = a.place or sound_key(place_a), b.place or sound_key(place_b)
    if place_a and place_b:
        if place_a == place_b:
            reasons.append("same native place")
        else:
            against += 1
    if a.year and b.year and abs(a.year - b.year) <= 2:
        reasons.append("same birth year" if a.year == b.year else "nearly the same birth year")
    return reasons if related and len(reasons) - against >= 2 else None


def same_child(a, b, leader):
    """Same name and the same parent: one person, because brothers and sisters do not share a name"""
    if a.gender == b.gender and compare_names(a.name, b.name) == "same" and not (a.year and b.year and abs(a.year - b.year) > 5):
        for x, y in ((a.father, b.father), (a.mother, b.mother)):
            if x and y and leader[x.id] == leader[y.id]:
                return [f"same name and same parent ({x.name})"]
    return None


def age_fits(path, me, other):
    """An uncle should not be much younger than you, and so on"""
    if not me.year or not other.year:
        return True
    up = sum((w in show_all.WORDS["parent"]) - (w in show_all.WORDS["child"]) for w in path)
    older = me.year - other.year
    return -25 <= older <= 25 if up == 0 else older * up > -5 and abs(older) <= 45 * abs(up)


def suggest(rows, people, links):
    """{user: [(other user, kind, relation, path, reasons)]}   kind: may / might"""
    family = add_profiles(rows, people, links)
    everyone = list(people.values())
    rec = Records(everyone, links)
    leader = {p: p for p in people}
    sure = match_people(everyone, links)
    for group in sure["groups"]:
        leader.update({p: group[0] for p in group})
    trees = {}
    for p in rec.by_id.values():
        trees.setdefault(p.tree, []).append(p)

    found = {r["name"]: [] for r in rows}
    exact = {r["name"]: show_all.find_paths(leader[f"{r['name']}/{r['name']}"], people, links, leader) for r in rows}
    for i, r in enumerate(rows):
        for s in rows[i + 1:]:
            one, two = r["name"], s["name"]
            a, b = f"{one}/{one}", f"{two}/{two}"
            pairs = []
            for x in trees[one]:
                for y in trees[two]:
                    if {x.id, y.id} != {a, b}:
                        reasons = could_be_same(x, y, family) or same_child(x, y, leader)
                        if reasons:
                            pairs.append((len(reasons), x, y, reasons))
            pairs.sort(key=lambda p: -p[0])
            joined, used = dict(leader), set()
            for _, x, y, _ in pairs:
                if x.id not in used and y.id not in used and joined[x.id] != joined[y.id]:
                    old, new = joined[y.id], joined[x.id]
                    joined = {p: new if l == old else l for p, l in joined.items()}
                    used |= {x.id, y.id}
            why = []
            if pairs:
                _, x, y, reasons = pairs[0]
                why = [f"{x.name} in {one}'s family and {y.name} in {two}'s family could be the same person: {', '.join(reasons)}."]
            for u, v, start, end in ((one, two, a, b), (two, one, b, a)):
                known = exact[u].get(leader[end])
                if not pairs and not known:
                    continue
                # Joining the possible pairs too can show a closer relation: not an aunt, but the mother
                path = show_all.find_paths(joined[start], people, links, joined).get(joined[end]) if pairs else known
                if path and age_fits(path, rec.by_id[start], rec.by_id[end]):
                    kind = "may" if path == known else "might"
                    found[u].append((v, kind, show_all.relation_name(path), path, why if kind == "might" else []))
    return found


def main():
    if "--reset" in sys.argv:
        return reset()
    rows = read("profile_users.csv")
    names = [r["name"] for r in rows]
    if len(set(names)) < len(names):
        sys.exit("Two users have the same name in profile_users.csv. Add an initial to one of them.")
    wanted = " ".join(sys.argv[1:]).strip().lower()
    if wanted and wanted not in [n.lower() for n in names]:
        sys.exit(f"{wanted} is not in profile_users.csv. Known: {', '.join(names)}")
    people, links = read_trees(rows)
    found = suggest(rows, people, links)
    users = Users([{**r, "user_id": r["name"], "family_name": r["surname"]} for r in rows])
    model = load_model()
    for me in users.rows:
        if wanted and me["name"].lower() != wanted:
            continue
        print(f"\n{me['name']} logs in")
        mine = sorted(found[me["name"]], key=lambda s: (s[1] == "might", len(s[3])))
        for other, kind, relation, path, why in mine:
            print(f"  {other} {kind} be your {relation}")
            print(f"      path: {' -> '.join(path)}")
            for line in why:
                print(f"      {line}")
        known = {s[0] for s in mine}
        rest = possible_relatives(users, me, model, known)
        for p, other, why in rest:
            print(f"  {other['name']} might be a relative ({p:.0%}): {' + '.join(why)}")
        if not mine and not rest:
            print("  no suggestions")
    print()


if __name__ == "__main__":
    main()

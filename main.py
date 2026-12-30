"""MAIN FILE. Shows what every person sees, and checks it against the correct answers.
    python3 main.py
Edit your people in the data folder:
  sample_users.csv    profiles
  sample_family.csv   who is in each tree
  expected.csv        the correct answers: a relation, "might" (possible relative) or "none" """
import show_all
from relatives import Users, load_model, possible_relatives, same_details


def explain_path(start, target, people, links, leader):
    """'Kavitha is your sister. Suresh is Kavitha's husband.'"""
    paths = show_all.find_paths(start, people, links, leader)
    chain, now = [target], target
    while now != start:  # walk back, one step at a time
        steps = paths[now]
        now = next(p for p in paths if paths[p] == steps[:-1]
                   and show_all.find_paths(p, people, links, leader).get(now) == steps[-1:])
        chain.insert(0, now)
    words, names = paths[target], [people[p]["name"] for p in chain]
    text = [f"{names[1]} is your {words[0]}."]
    text += [f"{names[i + 1]} is {names[i]}'s {words[i]}." for i in range(1, len(words))]
    return " ".join(text)


def explain_possible(me, other):
    """What matched, what did not, and what the relation COULD be"""
    labels = {"family": ("family name", "family_name"), "father": ("father's name", "father_name"), "place": ("native place", "native_place")}
    same = same_details(me, other)
    lines = ["Same " + " and ".join(f"{labels[k][0]} ({other[labels[k][1]]})" for k in same) + "."]
    different = [labels[k][0] for k in labels if me[k] and other[k] and k not in same]
    if different:
        lines.append("Different " + " and ".join(different) + ".")
    woman = other["gender"] == "F"
    if "father" in same:
        lines.append(f"Could be your {'sister' if woman else 'brother'}, if both fathers called {other['father_name']} are the same person.")
    else:
        lines.append(f"Could be from your father's side, such as {'an aunt' if woman else 'an uncle'} or a cousin.")
    lines.append("Exact relation not known: no shared person in the family trees yet.")
    return lines


def main():
    rows = show_all.read("sample_users.csv")
    users, model = Users(rows), load_model()
    names = [r["name"] for r in rows]
    people, links = show_all.load_trees(rows)
    result = show_all.match_people(list(people.values()), links)
    leader = {pid: pid for pid in people}
    for group in result["groups"]:
        leader.update({pid: group[0] for pid in group})

    answers, why = {}, {}  # (user, other) -> what the app says, and the explanation
    for me in users.rows:
        name, start = me["name"], f"{me['name']}/{me['name']}"
        paths = show_all.find_paths(leader[start], people, links, leader) if start in people else {}
        for other in names:
            person = leader.get(f"{other}/{other}")
            if other != name and paths.get(person):
                answers[name, other] = show_all.relation_name(paths[person])
                why[name, other] = [explain_path(leader[start], person, people, links, leader)]
        possible = possible_relatives(users, me, model, {o for n, o in answers if n == name})
        for p, u, _ in possible:
            answers[name, u["name"]] = f"might be a relative ({p:.0%})"
            why[name, u["name"]] = explain_possible(me, u)

        print(f"\n{name} sees:")
        mine = [(o, a) for (n, o), a in answers.items() if n == name]
        for other, answer in mine:
            print(f"  {other:10s} {answer}")
            for line in why[name, other]:
                print(f"             - {line}")
        if not mine:
            print("  no suggestions")

    print("\n=== CHECK AGAINST expected.csv ===")
    expected = show_all.read("expected.csv")
    passed = 0
    for e in expected:
        missing = [n for n in (e["user"], e["other"]) if n not in names]
        got = answers.get((e["user"], e["other"]), "none")
        ok = not missing and (got.startswith("might") if e["answer"] == "might" else got == e["answer"])
        passed += ok
        note = f"   <- {', '.join(missing)} is not in sample_users.csv" if missing else "" if ok else f"   <- should be: {e['answer']}"
        print(f"  {'PASS' if ok else 'FAIL'}  {e['user']:10s} -> {e['other']:10s} {got}{note}")
    print(f"\n{len(names)} people, {passed} of {len(expected)} checks passed")
    print(f"Edit the people here: {show_all.DATA}\n")


if __name__ == "__main__":
    main()

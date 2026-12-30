"""Creates made-up users where we KNOW who is really related.   python3 make_relatives_data.py
Family names are invented house names, not real community names."""
import csv
import random
from itertools import combinations
from pathlib import Path

from relatives import Users, features, is_candidate

DATA = Path(__file__).parent / "data"
HOUSES = [a + b for a in "Kala Nella Pudhu Mela Keela Vada Peri Chinna Kara Mana Siva Malai Aru Thiru Ponna".split()
          for b in "veedu kudi thottam kadu medu kulam vayal patti nallur mangalam".split()]
TOWNS = ("Chennai Madurai Coimbatore Salem Trichy Tirunelveli Erode Vellore Thanjavur Dindigul Karur Theni Namakkal "
         "Sivakasi Kumbakonam Pollachi Palani Karaikudi Rajapalayam Tenkasi Ariyalur Perambalur Bodi Cumbum Usilampatti "
         "Melur Natham Attur Omalur Mettur Gobi Bhavani Dharapuram Udumalpet Sankagiri Rasipuram Musiri Thuraiyur Lalgudi "
         "Manapparai").split()
MALE = ("Kumar Suresh Ramesh Murugan Raman Selvam Arun Vijay Karthik Senthil Balaji Prakash Mani Raja Ganesan Saravanan "
        "Dinesh Mohan Gopal Srinivasan Krishnan Velu Palani Sekar Anand Bala Hari Naveen Rajesh Kannan Natarajan Subramani "
        "Pandian Muthu Perumal Govindan Sanjay Pranesh Guru Kathir").split()
FEMALE = ("Priya Lakshmi Devi Kavitha Meena Divya Anitha Sumathi Malathi Revathi Uma Geetha Latha Radha Kamala Selvi Nithya "
          "Swetha Gayathri Deepa Vidya Ramya Sudha Usha Vani Shanthi Jaya Parvathi Kala Chitra").split()
TONGUES = ["Tamil"] * 14 + ["Telugu"] * 3 + ["Sourashtra", "Malayalam", "Kannada"]
FIELDS = ["user_id", "name", "gender", "family_name", "father_name", "native_place", "mother_tongue", "nationality"]


def make_users(rnd, total):
    """Returns users, each with a hidden real_family"""
    common = lambda items: items[int(rnd.random() ** 2 * len(items))]  # first ones are more common
    # In every town a few house names are popular, so many STRANGERS share both name and town
    popular = {t: rnd.sample(HOUSES, 6) for t in TOWNS}
    users, family = [], 0
    while len(users) < total:
        family += 1
        town, tongue = common(TOWNS), rnd.choice(TONGUES)
        new_house = lambda t: rnd.choice(popular[t]) if rnd.random() < 0.5 else common(HOUSES)
        house, brothers = new_house(town), [rnd.choice(MALE) for _ in range(rnd.randint(1, 3))]
        for _ in range(rnd.choice([1, 1, 2, 2, 3, 4, 5])):  # how many of this family use the app
            gender = rnd.choice("MF")
            row = dict(house=house, father=rnd.choice(brothers), town=town)
            if rnd.random() < 0.25:  # in-law: a relative with another name, father and often another town
                t = town if rnd.random() < 0.4 else common(TOWNS)
                row = dict(house=new_house(t), father=rnd.choice(MALE), town=t)
            elif rnd.random() < 0.15:  # this branch moved away
                row["town"] = common(TOWNS)
            users.append({
                "user_id": "", "name": rnd.choice(MALE if gender == "M" else FEMALE), "gender": gender,
                "family_name": "" if rnd.random() < 0.20 else row["house"],
                "father_name": "" if rnd.random() < 0.10 else row["father"],
                "native_place": "" if rnd.random() < 0.10 else row["town"],
                "mother_tongue": "" if rnd.random() < 0.10 else rnd.choice(TONGUES) if rnd.random() < 0.12 else tongue,
                "nationality": "Indian", "real_family": f"F{family:04d}"})
    users = users[:total]
    rnd.shuffle(users)
    for i, u in enumerate(users, 1):
        u["user_id"] = f"U{i:04d}"
    return users


def make_pairs(users, group):
    known = Users(users)
    return [{"group": group, "user_a": a["user_id"], "user_b": b["user_id"], **features(known, a, b),
             "is_related": int(a["real_family"] == b["real_family"])}
            for a, b in combinations(known.rows, 2) if is_candidate(a, b)]


def save(name, rows):
    with open(DATA / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"{name}: {len(rows)} rows")


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for part, seed, groups in (("train", 100, 40), ("test", 900, 15)):  # test families are never trained on
        all_users, all_pairs = [], []
        for g in range(groups):
            users = make_users(random.Random(seed + g), [100, 300, 1000][g % 3])
            all_users += [{"group": g, **u} for u in users]
            all_pairs += make_pairs(users, g)
        save(f"relatives_users_{part}.csv", all_users)
        save(f"relatives_{part}.csv", all_pairs)

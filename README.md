# CmyRoots: relative suggestions (test version)

Run this (nothing to install):

    python3 main.py                   10 people, with PASS or FAIL
    python3 show_all.py Pranesh       everyone related to one person

## Code

| File | Job |
|---|---|
| main.py | MAIN FILE: shows what each person sees, checks the answers |
| show_all.py | builds the trees, finds the relation (BFS) |
| matcher.py | same person in two trees (logistic regression 1) |
| relatives.py | possible relatives from profiles (logistic regression 2) |
| train_same_person.py | trains model 1, saves model_same_person.json |
| train_relatives.py | trains model 2, saves model_relatives.json |
| make_relatives_data.py | creates the training data of model 2 again |

## CSV files, all in the data folder

| File | What it holds | Edit it? |
|---|---|---|
| sample_users.csv | your people: profiles | yes |
| sample_family.csv | your people: who is in each tree | yes |
| expected.csv | the correct answers | yes |
| same_person_train.csv, same_person_test.csv | pairs for model 1 | no |
| relatives_train.csv, relatives_test.csv | pairs for model 2 | no |
| relatives_users_train.csv, relatives_users_test.csv | the people behind the pairs of model 2 | no |

## Train again

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    python3 train_same_person.py
    python3 train_relatives.py

All training people are made up. Test on real families before real users see it.

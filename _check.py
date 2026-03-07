import csv
with open('data/gifts_new_only.csv', 'r', encoding='utf-8') as f:
    for r in csv.DictReader(f):
        print(f"{r['id']:>3} | {r['category']:>15} | {r['title'][:55]}")

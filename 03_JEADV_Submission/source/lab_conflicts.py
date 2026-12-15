"""Writes numbers/Lab_conflicts.json: how many comparator patients lost a count because results on the nearest day conflicted.

For BP and pemphigus the case extraction supplied one closest result per test, so the conflict rule could not be applied to them.
For eczema, urticaria and prurigo all results within 14 days were available, and conflicting results on the nearest day were set to
missing (prepare.py, select_events). This script repeats that rule on the extracted results and counts the patients affected.
Reads patient-level files locally and writes counts only; nothing patient-level is printed or saved.
Run with the project Python from this folder:  ../../.venv/bin/bp-python lab_conflicts.py
"""
import csv, sys, json, pickle, collections
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D01 = ROOT/'02_Experiment_Workspace/ccfa-workfiles/checks/five-disease-d0-d1'
OUT = Path(__file__).resolve().parents[1]/'numbers/Lab_conflicts.json'
COUNTS = ['Eosinophil, absolute', 'WBC', 'Neutrophil, absolute', 'Lymphocyte, absolute', 'Platelet']
CMP = ('Eczema', 'Urticaria', 'Prurigo')
csv.field_size_limit(sys.maxsize)

pts = {p['key']: p for p in csv.DictReader(open(D01/'local_private/Cohort_Patients_PRIVATE.csv', encoding='utf-8-sig')) if p['group'] in CMP}
mat = {r['Study_ID']: r for r in csv.DictReader(open(D01/'local_private/Closest_Matrix_PRIVATE.csv', encoding='utf-8-sig'))}
has = lambda m, c: bool(m) and (m.get(c) or '').strip() not in ('', 'nan', 'NaN')
x = pickle.load(open(D01/'local_private/extracted.pkl', 'rb'))

by = collections.defaultdict(list)
for r in x['new_events']:
    if r['key'] in pts and r['feature'] in COUNTS and r['value'] is not None and r['day_delta'] is not None and abs(r['day_delta']) <= 14:
        by[r['key'], r['feature']].append(r)
conflict = collections.defaultdict(set)
for (k, f), rows in by.items():
    rank = min((abs(r['day_delta']), r['day_delta']) for r in rows)
    if len({(r['value'], r['unit']) for r in rows if (abs(r['day_delta']), r['day_delta']) == rank}) != 1: conflict[k].add(f)

res = {g: collections.Counter() for g in CMP}
for k, p in pts.items():
    m = mat.get(p['study_id']); g = p['group']
    assert not any(c in conflict[k] and has(m, c) for c in COUNTS)  # a conflicting count never reaches the analysis matrix
    any_count = any(has(m, c) for c in COUNTS)
    if p['basic_covariates_available'] not in ('True', 'true', '1'): continue
    if not any_count and conflict[k]: res[g]['excluded_no_usable_count'] += 1  # only conflicting counts -> excluded as having none
    if any_count and p['ha_primary'] not in ('', 'Unknown'):
        res[g]['analysed'] += 1; res[g]['analysed_any_conflict'] += bool(conflict[k])
        res[g]['analysed_wbc_platelet_conflict'] += {'WBC', 'Platelet'} <= conflict[k]
        for c in COUNTS: res[g]['conflict ' + c] += c in conflict[k]

facts = {g: dict(res[g]) for g in CMP}
OUT.write_text(json.dumps(facts, indent=1))
print(json.dumps(facts, indent=1))

# SPDX-License-Identifier: Apache-2.0
"""The library without the command line: one private release from a CSV file, with a budget ledger.

    python examples/python_api.py            # uses the synthetic demo file; nothing here is real feedback
"""
from private_feedback_intelligence.classify import KeywordClassifier
from private_feedback_intelligence.demo import demo_windows, generate
from private_feedback_intelligence.dp import LAPLACE, Ledger, Noise
from private_feedback_intelligence.ingest import read_feedback, windows_between
from private_feedback_intelligence.release import make_release
from private_feedback_intelligence.report import render_text
from private_feedback_intelligence.taxonomy import load_taxonomy

path = generate('data/demo/feedback.csv')
taxonomy = load_taxonomy('product')                               # or the path of your own JSON file
windows = windows_between(*demo_windows(), 'week')                # fixed from the calendar, not from the data

records, dropped = read_feedback(path, secret='a long random key', granularity='week', windows=windows)
labels = KeywordClassifier(taxonomy).classify([r.text for r in records])

noise = Noise.calibrate(LAPLACE, epsilon=1.0, cap=3)              # each user counts in at most 3 cells
ledger = Ledger('data/demo/ledger.json', epsilon_total=3.0, dataset='demo')
release, curator_only = make_release(records, labels, taxonomy.ids, windows, noise, ledger=ledger, note='example')

print(render_text(release, taxonomy, exclude=('other',)))         # computed from the released table: safe to share
print('\nbudget left:', ledger.summary()['remaining'])
print('curator only:', curator_only)                              # exact figures from the raw data: do not share

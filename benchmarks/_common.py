# SPDX-License-Identifier: Apache-2.0
"""Shared by the benchmark scripts: loading the evaluation data and writing result files.

The evaluation data is the "Twitter US Airline Sentiment" set (CrowdFlower / Figure Eight, distributed on Kaggle
under CC BY-NC-SA 4.0): 14,640 tweets to six US airlines from February 2015, each with a user handle, a timestamp,
and for negative tweets a human-assigned reason. It is not redistributed here. Download ``Tweets.csv`` from
https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment and point PFI_AIRLINE_CSV at it.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

from private_feedback_intelligence.ingest import read_feedback, windows_between
from private_feedback_intelligence.taxonomy import load_taxonomy

ROOT = Path(__file__).resolve().parent.parent
RESULTS, RUNS = ROOT / 'results', ROOT / 'runs'
SHA256 = 'ea94b23f41892b290dec3330bb8cf9cb6b8bc669eaae5f3a84c40f7b0de8f15e'
WINDOWS = windows_between('2015-02-17', '2015-02-24', 'day')
SECRET = 'benchmark-only-secret'          # pseudonyms in the benchmarks are not meant to protect anyone; the data is public
REASONS = {'Customer Service Issue': 'customer_service', 'Late Flight': 'late_flight', 'Cancelled Flight': 'cancelled_flight', 'Lost Luggage': 'lost_luggage',
           'Damaged Luggage': 'damaged_luggage', 'Bad Flight': 'bad_flight', 'Flight Booking Problems': 'booking', 'Flight Attendant Complaints': 'flight_attendant',
           'longlines': 'long_lines', "Can't Tell": 'other_complaint', '': 'not_a_complaint'}
AIRLINES = ['United', 'US Airways', 'American', 'Southwest', 'Delta', 'Virgin America']
TAXONOMY = load_taxonomy('airline')
THEMES = TAXONOMY.ids
COMPLAINTS = [t for t in THEMES if t != 'not_a_complaint']


def data_path() -> Path:
    p = os.environ.get('PFI_AIRLINE_CSV')
    if not p or not Path(p).is_file():
        sys.exit('Set PFI_AIRLINE_CSV to the path of Tweets.csv (see benchmarks/README.md for where to get it).')
    digest = hashlib.sha256(Path(p).read_bytes()).hexdigest()
    if digest != SHA256:
        print(f'warning: {p} has SHA-256 {digest[:16]}..., not the file the published results were computed on ({SHA256[:16]}...)', file=sys.stderr)
    return Path(p)


def load():
    """(records, human labels as theme ids). Duplicate tweet ids are read once; the four tweets dated before the first window are dropped."""
    records, dropped = read_feedback(data_path(), SECRET, user_col='name', time_col='tweet_created', text_col='text', granularity='day', windows=WINDOWS,
                                     segment_col='airline', label_col='negativereason', id_col='tweet_id')
    labels = [REASONS[r.label or ''] for r in records]
    return records, labels, dropped


def write_result(name: str, payload: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    payload = {'generated': time.strftime('%Y-%m-%d'), 'dataset': 'Twitter US Airline Sentiment (Tweets.csv)', 'dataset_sha256': SHA256, **payload}
    (RESULTS / name).write_text(json.dumps(payload, indent=1) + '\n')
    print('wrote results/' + name)

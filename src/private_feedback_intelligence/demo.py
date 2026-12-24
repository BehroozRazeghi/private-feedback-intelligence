# SPDX-License-Identifier: Apache-2.0
"""A synthetic feedback file for trying the pipeline: invented users, invented text, eight weeks, a planted rise in
reliability complaints in week six, and a few very active users. Nothing in it comes from real feedback."""
from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from pathlib import Path

PHRASES = {
    'performance': ['The dashboard is slow to load every morning', 'Search takes forever and sometimes hits a timeout', 'Laggy scrolling in long lists'],
    'reliability': ['The app crashed twice while saving', 'I keep getting an error when exporting', 'Sync fails and I lost my notes', 'There was an outage again today'],
    'usability': ['The new navigation is confusing', 'I cannot find the settings page', 'Too many clicks to share a file'],
    'billing': ['I was charged twice this month', 'The pricing page does not match my invoice', 'Please process my refund'],
    'support': ['Still waiting for an answer from support', 'No reply to my ticket for a week'],
    'feature_request': ['Please add export to CSV', 'It would be great to have dark mode', 'I wish there was an integration with my calendar'],
    'privacy_security': ['Why does the app need tracking consent again', 'I want two-factor sign in for my account'],
    'other': ['Thanks, works well for our team', 'Just started using it this week'],
}
WEIGHTS = {'performance': 14, 'reliability': 12, 'usability': 13, 'billing': 9, 'support': 8, 'feature_request': 16, 'privacy_security': 5, 'other': 23}
START = date(2026, 1, 5)
WEEKS = 8


def rows(users: int = 1500, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for u in range(users):
        n = 1 + min(int(rng.paretovariate(1.6)) - 1, 40)                    # most users write once, a few write a lot
        email = f'user{u}@example.com'
        for _ in range(n):
            week = rng.randrange(WEEKS)
            weights = dict(WEIGHTS)
            if week == 5:
                weights['reliability'] *= 4                                  # the planted rise
            theme = rng.choices(list(weights), list(weights.values()))[0]
            text = rng.choice(PHRASES[theme])
            if rng.random() < 0.08:
                text += f'. Contact me at {email}'
            day = START + timedelta(days=7 * week + rng.randrange(7))
            out.append({'user': email, 'time': day.isoformat(), 'text': text, 'plan': rng.choices(['free', 'team', 'enterprise'], [6, 3, 1])[0], 'theme': theme})
    out.sort(key=lambda r: r['time'])
    return out


def generate(path: str | Path, users: int = 1500, seed: int = 7) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['user', 'time', 'text', 'plan', 'theme'])
        w.writeheader()
        w.writerows(rows(users, seed))
    return path


def demo_windows() -> tuple[str, str]:
    return START.isoformat(), (START + timedelta(days=7 * WEEKS - 1)).isoformat()

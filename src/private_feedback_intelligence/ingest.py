# SPDX-License-Identifier: Apache-2.0
"""Reading feedback: one record per piece of feedback, with a pseudonymous user, a time window and redacted text.

Three things happen here, before anything else sees the data:

- the user identifier is replaced by a keyed hash (HMAC-SHA256 with a secret you hold). This is pseudonymisation,
  not anonymity: it keeps identifiers out of logs and exports, and the privacy guarantee does not rest on it;
- the timestamp is mapped to one of a fixed list of windows that you declare up front. Records outside the list
  are dropped, so the set of windows in a release never depends on the data;
- e-mail addresses, phone numbers, URLs, @handles and long digit runs in the text are masked, so that they reach
  neither a classifier nor a language model.
"""
from __future__ import annotations

import csv
import hashlib
import hmac
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable

_PATTERNS = [(re.compile(r'https?://\S+|www\.\S+'), '[url]'), (re.compile(r'\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b'), '[email]'),
             (re.compile(r'(?<!\w)@\w{2,}'), '[handle]'), (re.compile(r'(?<!\w)(?:\+?\d[\d ().-]{7,}\d)(?!\w)'), '[number]')]


def redact(text: str) -> str:
    """Mask direct identifiers in free text. Pattern matching: names and addresses written in words remain."""
    for pattern, token in _PATTERNS:
        text = pattern.sub(token, text)
    return re.sub(r'\b(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{6}\b', '[code]', text)        # booking references such as K3J9QX


def pseudonym(user: str, secret: str) -> str:
    return hmac.new(secret.encode(), user.strip().lower().encode(), hashlib.sha256).hexdigest()[:16]


def parse_time(value: str) -> datetime:
    value = value.strip()
    for fmt in ('%Y-%m-%d %H:%M:%S %z', '%Y-%m-%dT%H:%M:%S%z', '%Y-%m-%d %H:%M:%S', '%Y-%m-%dT%H:%M:%S', '%Y-%m-%d', '%Y-%m', '%m/%d/%Y'):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    return datetime.fromisoformat(value)


def window_of(when: datetime, granularity: str) -> str:
    if granularity == 'day':
        return when.strftime('%Y-%m-%d')
    if granularity == 'week':
        monday = when.date() - timedelta(days=when.weekday())
        return monday.isoformat()
    if granularity == 'month':
        return when.strftime('%Y-%m')
    raise ValueError("granularity must be 'day', 'week' or 'month'")


def windows_between(start: str, end: str, granularity: str) -> list[str]:
    """The fixed, public list of windows from ``start`` to ``end`` inclusive."""
    a, b = parse_time(start).date(), parse_time(end).date()
    out, d = [], a
    while d <= b:
        w = window_of(datetime(d.year, d.month, d.day), granularity)
        if not out or out[-1] != w:
            out.append(w)
        d += timedelta(days=1)
    return out


@dataclass
class Record:
    user: str                      # pseudonym
    window: str
    text: str                      # redacted
    segment: str | None = None
    label: str | None = None       # a theme, when the file carries one


def read_rows(rows: Iterable[dict], secret: str, user_col: str = 'user', time_col: str = 'time', text_col: str = 'text', granularity: str = 'day',
              windows: list[str] | None = None, segment_col: str | None = None, label_col: str | None = None, id_col: str | None = None) -> tuple[list[Record], dict]:
    """Records from rows (dicts), and counts of what was dropped. With ``id_col``, repeated ids are read once."""
    records, seen, dropped = [], set(), {'duplicate': 0, 'outside_windows': 0, 'empty': 0, 'bad_time': 0}
    allowed = set(windows) if windows is not None else None
    for row in rows:
        if id_col:
            if row.get(id_col) in seen:
                dropped['duplicate'] += 1
                continue
            seen.add(row.get(id_col))
        text = (row.get(text_col) or '').strip()
        if not text or not (row.get(user_col) or '').strip():
            dropped['empty'] += 1
            continue
        try:
            window = window_of(parse_time(row[time_col]), granularity) if granularity != 'given' else row[time_col].strip()
        except (ValueError, KeyError, AttributeError):
            dropped['bad_time'] += 1
            continue
        if allowed is not None and window not in allowed:
            dropped['outside_windows'] += 1
            continue
        records.append(Record(pseudonym(row[user_col], secret), window, redact(text), (row.get(segment_col) or '').strip() or None if segment_col else None,
                              (row.get(label_col) or '').strip() or None if label_col else None))
    return records, dropped


def read_feedback(path: str | Path, secret: str, **options) -> tuple[list[Record], dict]:
    """``read_rows`` on a CSV file. Raises ValueError when a named column is missing."""
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        check_columns(reader.fieldnames or [], options)
        return read_rows(reader, secret, **options)


def check_columns(fieldnames: list[str], options: dict) -> None:
    wanted = {k: options.get(k, d) for k, d in (('user_col', 'user'), ('time_col', 'time'), ('text_col', 'text'), ('segment_col', None), ('label_col', None), ('id_col', None))}
    missing = [f'{v!r} ({k.replace("_col", "")})' for k, v in wanted.items() if v and v not in fieldnames]
    if missing:
        raise ValueError(f'column not found: {", ".join(missing)}. The file has: {", ".join(fieldnames)}')


def contribution_profile(records: Iterable[Record]) -> dict:
    """How unevenly users contribute. This is a statistic of the raw data and is NOT private: curator eyes only."""
    per_user: dict[str, int] = {}
    for r in records:
        per_user[r.user] = per_user.get(r.user, 0) + 1
    counts = sorted(per_user.values())
    n = len(counts)
    if not n:
        return {'users': 0, 'records': 0}
    pick = lambda q: counts[min(n - 1, int(q * n))]                 # noqa: E731
    return {'users': n, 'records': sum(counts), 'median': pick(0.5), 'p90': pick(0.9), 'p99': pick(0.99), 'max': counts[-1],
            'users_with_one_record': sum(c == 1 for c in counts), 'share_of_records_from_top_1_percent_of_users': round(sum(counts[-max(1, n // 100):]) / sum(counts), 4)}


def today() -> str:
    return date.today().isoformat()

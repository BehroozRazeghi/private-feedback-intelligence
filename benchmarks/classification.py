#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""How well can feedback be assigned to themes? Keyword taxonomy against a trained classifier, scored on the human labels.

The trained classifier is evaluated out of fold with users kept together: every tweet is labelled by a model that
never saw any tweet of the same user. Its out-of-fold predictions are saved to runs/ (not committed) for the
end-to-end benchmark.

    python benchmarks/classification.py            # writes results/classification.json
"""
import json

import numpy as np
from _common import COMPLAINTS, RUNS, TAXONOMY, THEMES, load, write_result
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold

from private_feedback_intelligence.classify import KeywordClassifier, ModelClassifier


def scores(truth, pred):
    p, r, f, n = precision_recall_fscore_support(truth, pred, labels=THEMES, zero_division=0)
    true_share = {t: truth.count(t) / len(truth) for t in THEMES}
    pred_share = {t: list(pred).count(t) / len(pred) for t in THEMES}
    binary_t, binary_p = [t != 'not_a_complaint' for t in truth], [t != 'not_a_complaint' for t in pred]
    return {'accuracy': accuracy_score(truth, pred), 'macro_f1': f1_score(truth, pred, labels=THEMES, average='macro', zero_division=0),
            'macro_f1_complaint_themes': f1_score(truth, pred, labels=COMPLAINTS, average='macro', zero_division=0),
            'complaint_or_not_f1': f1_score(binary_t, binary_p, average='binary'), 'share_total_variation': 0.5 * sum(abs(true_share[t] - pred_share[t]) for t in THEMES),
            'per_theme': {t: {'precision': p[i], 'recall': r[i], 'f1': f[i], 'support': int(n[i]), 'true_share': true_share[t], 'predicted_share': pred_share[t]} for i, t in enumerate(THEMES)}}


def intervals(truth, keyword, model, users, resamples=1000, seed=20261224):
    """95% intervals from a bootstrap over users (all tweets of a resampled user go together), because tweets of one user are not independent."""
    rng = np.random.default_rng(seed)
    ids = {u: i for i, u in enumerate(sorted(set(users)))}
    who = np.array([ids[u] for u in users])
    t = np.array(truth)
    hit = {'keywords': np.array(keyword) == t, 'tfidf_logistic_regression': np.array(model) == t}
    per_user_n = np.bincount(who, minlength=len(ids)).astype(float)
    per_user_hit = {k: np.bincount(who, weights=v, minlength=len(ids)) for k, v in hit.items()}
    acc = {k: [] for k in hit}
    diff = []
    for _ in range(resamples):
        pick = rng.integers(0, len(ids), len(ids))
        n = per_user_n[pick].sum()
        a = {k: per_user_hit[k][pick].sum() / n for k in hit}
        for k in hit:
            acc[k].append(a[k])
        diff.append(a['tfidf_logistic_regression'] - a['keywords'])
    q = lambda xs: [float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))]       # noqa: E731
    return {'method': f'bootstrap over users, {resamples} resamples', 'accuracy': {k: q(v) for k, v in acc.items()}, 'accuracy_difference_trained_minus_keywords': q(diff)}


def main():
    records, labels, _ = load()
    texts, users = [r.text for r in records], [r.user for r in records]
    keyword = KeywordClassifier(TAXONOMY).classify(texts)
    oof = np.empty(len(texts), dtype=object)
    for train, test in GroupKFold(n_splits=5).split(texts, labels, users):
        model = ModelClassifier(TAXONOMY).fit([texts[i] for i in train], [labels[i] for i in train])
        oof[test] = model.classify([texts[i] for i in test])
    oof = list(oof)
    out = {'records': len(texts), 'themes': THEMES, 'protocol': 'five folds, all tweets of a user in the same fold; trained classifier scored out of fold',
           'methods': {'keywords': scores(labels, keyword), 'tfidf_logistic_regression': scores(labels, oof)},
           'majority_class_accuracy': max(labels.count(t) for t in THEMES) / len(labels)}
    out['intervals'] = intervals(labels, keyword, oof, users)
    RUNS.mkdir(exist_ok=True)
    (RUNS / 'predictions.json').write_text(json.dumps({'keywords': keyword, 'model': oof}))
    for k, m in out['methods'].items():
        print(f'{k:<28} accuracy {m["accuracy"]:.3f}  macro-F1 {m["macro_f1"]:.3f}  complaint themes macro-F1 {m["macro_f1_complaint_themes"]:.3f}  '
              f'complaint-or-not F1 {m["complaint_or_not_f1"]:.3f}  share distance {m["share_total_variation"]:.3f}')
    write_result('classification.json', out)


if __name__ == '__main__':
    main()

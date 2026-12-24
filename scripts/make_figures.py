# SPDX-License-Identifier: Apache-2.0
"""Render the charts in docs/figures from the committed result files.

    python scripts/make_figures.py            # writes docs/figures/*.png and *.svg

Every number drawn is read from a file in results/; nothing is simulated here. A chart is skipped when its result
file is missing.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs' / 'figures'
BLUE, ORANGE, AQUA, GRAY, VIOLET = '#257de0', '#f47230', '#00b894', '#9a9a9a', '#7c5cd6'
INK, INK2, GRID = '#191919', '#5c5c5c', '#e6e6e6'
LAPLACE_C, GAUSS_C = BLUE, VIOLET                      # fixed meanings across charts
SOURCE = 'Data: Twitter US Airline Sentiment, 14,481 tweets from 7,699 users over 8 days (February 2015), human theme labels.'

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10.5, 'axes.edgecolor': GRID, 'axes.linewidth': 1,
    'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.titlesize': 11.5,
    'axes.titleweight': 'bold', 'axes.titlecolor': INK, 'axes.titlelocation': 'left', 'axes.titlepad': 10,
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'svg.fonttype': 'none', 'legend.frameon': False,
})


def load(name):
    path = ROOT / 'results' / name
    return json.loads(path.read_text()) if path.exists() else None


def clean(ax, grid_axis='y'):
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('#c8c8c8')
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def left_edge(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [ax.get_tightbbox(renderer) for ax in fig.axes if ax.get_visible()]
    return fig.transFigure.inverted().transform((min(b.x0 for b in boxes if b is not None), 0))[0]


def finish(fig, name, title, footnote, title_y=1.0, note_y=-0.02):
    x = left_edge(fig)
    fig.suptitle(title, x=x, y=title_y, ha='left', fontsize=13.5, fontweight='bold', color=INK)
    fig.text(x, note_y, footnote, ha='left', va='top', fontsize=9, color=INK2, linespacing=1.45)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'svg'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=160, bbox_inches='tight', pad_inches=0.25)
    plt.close(fig)
    print('wrote', name)


def nice(theme):
    return theme.replace('_', ' ').capitalize()


def contributions():
    d = load('dataset_profile.json')
    if not d:
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={'wspace': 0.32, 'width_ratios': [1.15, 1]})
    hist = d['records_per_user_histogram']
    users, records = sum(h['users'] for h in hist), sum(h['records'] for h in hist)
    names = [str(h['from']) if h['from'] == h['to'] else f'{h["from"]} to {h["to"]}' if h['to'] else f'{h["from"]} or more' for h in hist]
    y = range(len(hist))
    a.barh([i - 0.19 for i in y], [100 * h['users'] / users for h in hist], 0.36, color=BLUE, label='share of users')
    a.barh([i + 0.19 for i in y], [100 * h['records'] / records for h in hist], 0.36, color=ORANGE, label='share of records')
    for i, h in enumerate(hist):
        a.text(100 * h['users'] / users + 1, i - 0.19, f'{h["users"]:,} users', va='center', fontsize=9, color=INK2)
        a.text(100 * h['records'] / records + 1, i + 0.19, f'{h["records"]:,} records', va='center', fontsize=9, color=INK2)
    a.set_yticks(list(y), names)
    a.invert_yaxis()
    a.set_xlim(0, 78)
    a.set_xlabel('percent')
    a.set_ylabel('records written by one user')
    a.set_title('A few users write a large share of the feedback')
    a.legend(loc='lower right', fontsize=9.5)
    clean(a, 'x')
    kept = d['cells_per_user']['share_of_user_cells_kept_at_cap']
    caps = [int(c) for c in kept]
    b.plot(caps, [100 * kept[str(c)] for c in caps], color=BLUE, marker='o', markersize=6, linewidth=2)
    for c in caps:
        if c in (1, 2, 3, 4, 8):
            b.annotate(f'{100 * kept[str(c)]:.1f}%', (c, 100 * kept[str(c)]), textcoords='offset points', xytext=(7, -13), fontsize=9.5, color=INK)
    b.set_xticks(caps)
    b.set_ylim(60, 102)
    b.set_xlabel('cap: cells (theme, day) one user may count in')
    b.set_ylabel('user-cells kept, percent')
    b.set_title('What a cap on each user keeps')
    clean(b)
    finish(fig, 'contributions', 'Why contributions have to be bounded',
           f'{SOURCE}\nOne user wrote {d["profile"]["max"]} records and touched up to {d["cells_per_user"]["max"]} cells. Without a cap, noise would have to hide a change of that size.', 1.03, -0.04)


def classifiers():
    d = load('classification.json')
    if not d:
        return
    k, m = d['methods']['keywords'], d['methods']['tfidf_logistic_regression']
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.8, 4.6), gridspec_kw={'wspace': 0.62, 'width_ratios': [1, 1.05]})
    metrics = [('accuracy', 'Accuracy\n(11 themes)'), ('macro_f1', 'Macro F1\n(11 themes)'), ('complaint_or_not_f1', 'F1, complaint\nor not')]
    x = range(len(metrics))
    a.bar([i - 0.2 for i in x], [k[key] for key, _ in metrics], 0.38, color=GRAY, label='keyword rules (no training)')
    a.bar([i + 0.2 for i in x], [m[key] for key, _ in metrics], 0.38, color=BLUE, label='TF-IDF + logistic regression')
    for i, (key, _) in enumerate(metrics):
        a.text(i - 0.2, k[key] + 0.015, f'{k[key]:.2f}', ha='center', fontsize=9.5, color=INK)
        a.text(i + 0.2, m[key] + 0.015, f'{m[key]:.2f}', ha='center', fontsize=9.5, color=INK)
    a.plot([-0.42, 0.42], [d['majority_class_accuracy']] * 2, color=INK, linewidth=1.3, linestyle=(0, (4, 3)), zorder=4,
           label=f'always answering the largest theme ({d["majority_class_accuracy"]:.2f})')
    a.set_xticks(list(x), [label for _, label in metrics])
    a.set_ylim(0, 1.34)
    a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    a.set_title('Overall')
    a.legend(loc='upper left', fontsize=9.5)
    clean(a)
    themes = sorted(d['themes'], key=lambda t: -k['per_theme'][t]['support'])
    for i, t in enumerate(themes):
        fk, fm = k['per_theme'][t]['f1'], m['per_theme'][t]['f1']
        b.plot([fk, fm], [i, i], color='#c8c8c8', linewidth=2, zorder=1)
        b.scatter([fk], [i], color=GRAY, s=46, zorder=2, edgecolor='white', linewidth=1)
        b.scatter([fm], [i], color=BLUE, s=46, zorder=3, edgecolor='white', linewidth=1)
    b.set_yticks(range(len(themes)), [f'{nice(t)}  ({k["per_theme"][t]["support"]:,})' for t in themes])
    b.invert_yaxis()
    b.set_xlim(0, 1)
    b.set_xlabel('F1 per theme (number of tweets in brackets)')
    b.set_title('By theme')
    clean(b, 'x')
    finish(fig, 'classifier_quality', 'How well themes are assigned',
           f'{SOURCE}\nThe trained classifier is scored out of fold: five folds, all tweets of a user in one fold. Labels are the single reason chosen by crowd workers.', 1.03, -0.04)


def privacy_utility():
    d = load('utility.json')
    if not d:
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.8, 4.5), gridspec_kw={'wspace': 0.3})
    for mech, color, label in (('laplace', LAPLACE_C, 'discrete Laplace'), ('gaussian', GAUSS_C, 'discrete Gaussian (delta 1e-6)')):
        rows = [r for r in d['epsilon'] if r['mechanism'] == mech]
        a.plot([r['epsilon'] for r in rows], [r['cell_mean_absolute_error'] for r in rows], color=color, marker='o' if mech == 'laplace' else 's', markersize=5.5, linewidth=2, label=label)
    floor = d['decomposition']['parts']['cap only']['cell_mean_absolute_error']
    a.axhline(floor, color=INK2, linewidth=1.1, linestyle=(0, (4, 3)))
    a.text(0.052, floor * 1.08, f'error from the cap alone: {floor:.1f}', fontsize=9, color=INK2, va='bottom')
    a.axhline(d['mean_true_cell'], color=INK2, linewidth=1.1, linestyle=(0, (1, 2)))
    a.text(10.5, d['mean_true_cell'] * 1.12, f'average true count per cell: {d["mean_true_cell"]:.0f}', fontsize=9, color=INK2, ha='right')
    a.set_xscale('log')
    a.set_yscale('log')
    ticks = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10]
    a.set_xticks(ticks, [str(t) for t in ticks])
    a.set_yticks([2, 5, 10, 20, 50, 100, 200], ['2', '5', '10', '20', '50', '100', '200'])
    a.minorticks_off()
    a.set_xlabel('epsilon (smaller is more private)')
    a.set_ylabel('mean absolute error per cell, users')
    a.set_title('Error of one (theme, day) count')
    a.legend(loc='upper right', fontsize=9.5, bbox_to_anchor=(1.0, 0.74))
    clean(a)
    rows = [r for r in d['epsilon'] if r['mechanism'] == 'laplace']
    for key, color, label in (('total_relative_error_smallest_theme', ORANGE, 'smallest theme'), ('total_relative_error_median_theme', BLUE, 'median theme'),
                              ('total_relative_error_largest_theme', AQUA, 'largest theme')):
        b.plot([r['epsilon'] for r in rows], [100 * r[key] for r in rows], color=color, marker='o', markersize=5.5, linewidth=2, label=label)
    b.set_xscale('log')
    b.set_yscale('log')
    b.set_xticks(ticks, [str(t) for t in ticks])
    b.legend(loc='upper right', fontsize=9.5)
    b.set_yticks([1, 3, 10, 30, 100, 300], ['1%', '3%', '10%', '30%', '100%', '300%'])
    b.minorticks_off()
    b.set_xlabel('epsilon')
    b.set_ylabel('relative error of the 8-day total')
    b.set_title('Error of a theme total (discrete Laplace)')
    clean(b)
    totals = d['true_theme_totals']
    small, large = min(totals, key=totals.get), max(totals, key=totals.get)
    finish(fig, 'privacy_utility', 'The privacy and accuracy trade-off',
           f'{SOURCE}\nTruth: distinct users per complaint theme and day, uncapped and without noise. Cap 4, {d["draws"]} releases per point. '
           f'Smallest theme: {nice(small).lower()} ({totals[small]:.0f} user-days); largest: {nice(large).lower()} ({totals[large]:,.0f}).', 1.03, -0.04)


def cap_tradeoff():
    d = load('utility.json')
    if not d:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), gridspec_kw={'wspace': 0.25})
    for ax, eps in zip(axes, (1, 0.2)):
        rows = [r for r in d['cap'] if r['epsilon'] == eps]
        lap = [r for r in rows if r['mechanism'] == 'laplace']
        gau = [r for r in rows if r['mechanism'] == 'gaussian']
        caps = [r['cap'] for r in lap]
        ax.plot(caps, [r['bias_only_cell_error'] for r in lap], color=INK2, linewidth=1.3, linestyle=(0, (4, 3)), label='cap alone, no noise (what the cap discards)')
        ax.plot(caps, [r['cell_mean_absolute_error'] for r in gau], color=GAUSS_C, marker='s', markersize=5.5, linewidth=2, label='discrete Gaussian (delta 1e-6)')
        ax.plot(caps, [r['cell_mean_absolute_error'] for r in lap], color=LAPLACE_C, marker='o', markersize=5.5, linewidth=2, label='discrete Laplace')
        best = min(lap, key=lambda r: r['cell_mean_absolute_error'])
        ax.annotate(f'lowest error: cap {best["cap"]}, {best["cell_mean_absolute_error"]:.1f} users', (best['cap'], best['cell_mean_absolute_error']),
                    xytext=(best['cap'] + 2.6, best['cell_mean_absolute_error'] * 0.42), fontsize=9.5, color=INK, ha='left', va='center',
                    arrowprops={'arrowstyle': '-', 'color': INK2, 'linewidth': 0.9, 'shrinkB': 5})
        ax.set_xticks(caps)
        ax.set_ylim(0, max(r['cell_mean_absolute_error'] for r in rows) * 1.08)
        ax.set_xlabel('cap: cells one user may count in')
        ax.set_title(f'epsilon {eps:g}')
        clean(ax)
    axes[0].set_ylabel('mean absolute error per cell, users')
    axes[0].legend(loc='upper center', fontsize=9.5)
    finish(fig, 'cap_tradeoff', 'Choosing the cap: a low cap discards signal, a high cap needs more noise',
           f'{SOURCE}\nError against the uncapped, noise-free count. Laplace noise grows with the cap, Gaussian noise with its square root, so the two meet at high caps.', 1.03, -0.04)


def population():
    d = load('utility.json')
    if not d:
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.8, 4.5), gridspec_kw={'wspace': 0.3})
    for eps, color, marker in ((0.2, ORANGE, '^'), (1, BLUE, 'o'), (5, AQUA, 's')):
        rows = sorted((r for r in d['users'] if r['epsilon'] == eps), key=lambda r: r['users'])
        a.plot([r['users'] for r in rows], [100 * r['total_relative_error_median_theme'] for r in rows], color=color, marker=marker, markersize=6, linewidth=2)
        a.text(rows[-1]['users'] * 1.12, 100 * rows[-1]['total_relative_error_median_theme'], f'epsilon {eps:g}', fontsize=9.5, color=INK, va='center')
    a.axhline(10, color=INK2, linewidth=1.1, linestyle=(0, (4, 3)))
    a.text(1000, 9.4, '10% error', fontsize=9, color=INK2, va='top')
    a.set_xscale('log')
    a.set_yscale('log')
    sizes = sorted({r['users'] for r in d['users']})
    a.set_xticks(sizes, [f'{s:,}' for s in sizes])
    a.set_xlim(300, 22000)
    a.set_yticks([3, 10, 30, 100, 300], ['3%', '10%', '30%', '100%', '300%'])
    a.minorticks_off()
    a.set_xlabel('users in the dataset (random subsamples of users)')
    a.set_ylabel('relative error of a theme total, median theme')
    a.set_title('Fewer users, less accuracy for the same epsilon')
    clean(a)
    rows = d['segments']['airlines']
    b.scatter([r['complaint_user_days'] for r in rows], [100 * r['total_relative_error_median_theme'] for r in rows], color=BLUE, s=60, zorder=3, edgecolor='white', linewidth=1.2)
    for r in rows:
        dx, ha = (9, 'left') if r['complaint_user_days'] < 1500 else (-9, 'right')
        b.annotate(r['airline'], (r['complaint_user_days'], 100 * r['total_relative_error_median_theme']), textcoords='offset points', xytext=(dx, -3), fontsize=9.5, color=INK, ha=ha)
    b.set_xscale('log')
    b.set_yscale('log')
    b.set_xticks([200, 500, 1000, 2000], ['200', '500', '1,000', '2,000'])
    b.set_xlim(120, 3200)
    b.set_yticks([5, 10, 20, 50, 100], ['5%', '10%', '20%', '50%', '100%'])
    b.minorticks_off()
    b.set_xlabel('size of the segment (complaint user-days)')
    b.set_title(f'Splitting by airline at epsilon {d["segments"]["epsilon"]:g}')
    clean(b)
    finish(fig, 'population_and_segments', 'Where privacy gets expensive: small populations and small segments',
           f'{SOURCE}\nDiscrete Laplace, cap 4. Left: the whole pipeline rerun on random subsets of users. Right: one release with every count split by airline (6 times the cells, same epsilon).', 1.03, -0.04)


def error_sources():
    d = load('utility.json')
    if not d or 'decomposition' not in d:
        return
    parts = d['decomposition']['parts']
    order = [('cap only', 'Cap alone', BLUE), ('noise only', 'Noise alone', BLUE), ('cap and noise', 'Cap and noise (the privacy cost)', BLUE),
             ('trained classifier only', 'Trained classifier alone', ORANGE), ('keyword classifier only', 'Keyword rules alone', ORANGE),
             ('trained classifier, cap and noise', 'Trained classifier, cap and noise', VIOLET), ('keyword classifier, cap and noise', 'Keyword rules, cap and noise', VIOLET)]
    order = [o for o in order if o[0] in parts]
    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    vals = [parts[k]['cell_mean_absolute_error'] for k, _, _ in order]
    ax.barh(range(len(order)), vals, 0.62, color=[c for _, _, c in order])
    for i, v in enumerate(vals):
        ax.text(v + 0.4, i, f'{v:.1f}', va='center', fontsize=10, color=INK)
    ax.set_yticks(range(len(order)), [label for _, label, _ in order])
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.12)
    ax.set_xlabel(f'mean absolute error per cell, users (average true count {d["mean_true_cell"]:.0f})')
    clean(ax, 'x')
    for y in (2.5, 4.5):
        ax.axhline(y, color='#c8c8c8', linewidth=0.8)
    finish(fig, 'error_sources', 'Where the error comes from at epsilon 1: the classifier, not the privacy mechanism',
           f'{SOURCE}\nError against counts from the human labels, uncapped and without noise. Blue: human labels with privacy steps. Orange: automatic labels, no privacy steps. Violet: both.', 1.04, -0.05)


def spikes():
    d = load('utility.json')
    if not d or 'example' not in d.get('spikes', {}):
        return
    ex = d['spikes']['example']
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.8, 4.5), gridspec_kw={'wspace': 0.28, 'width_ratios': [1.25, 1]})
    days = [w[5:] for w in ex['windows']]
    x = list(range(len(days)))
    a.plot(x, ex['exact'], color=INK, linewidth=2, label='exact count (never released)', zorder=2)
    for rel, color, dx, marker in ((ex['releases'][0], ORANGE, -0.13, '^'), (ex['releases'][1], BLUE, 0.13, 'o')):
        a.errorbar([i + dx for i in x], rel['one_release'], yerr=rel['interval_95'], fmt=marker, color=color, markersize=6, capsize=3, linewidth=1.3, zorder=3,
                   label=f'one release at epsilon {rel["epsilon"]:g} (95% noise range ±{rel["interval_95"]})')
    a.axhline(0, color='#c8c8c8', linewidth=1)
    a.set_xticks(x, days)
    a.set_xlabel('day (February 2015)')
    a.set_ylabel('users complaining about a cancelled flight')
    a.set_title('A real surge, exact and as released')
    a.legend(loc='upper left', fontsize=9.3)
    a.set_ylim(-90, 345)
    clean(a)
    rows = d['spikes']['by_epsilon']
    eps = [r['epsilon'] for r in rows]
    cancelled = [sum(r['found'][f'cancelled_flight 2015-02-{day}'] for day in (21, 22, 23)) / 3 for r in rows]
    b.plot(eps, [100 * r['recall'] for r in rows], color=BLUE, marker='o', markersize=5.5, linewidth=2)
    b.plot(eps, [100 * c for c in cancelled], color=INK, marker='s', markersize=5.5, linewidth=2)
    b.text(0.047, 82, 'cancelled-flight\nsurge, 21 to 23 Feb', fontsize=9.5, color=INK, ha='left', va='center')
    b.text(0.62, 100 * rows[3]['recall'] - 6, f'all {len(d["spikes"]["real_spikes"])} rises in\nthe exact data', fontsize=9.5, color=INK, va='top')
    b.set_xscale('log')
    b.set_xticks(eps, [f'{e:g}' for e in eps])
    b.minorticks_off()
    b.set_ylim(0, 105)
    b.set_yticks([0, 25, 50, 75, 100], ['0%', '25%', '50%', '75%', '100%'])
    b.set_xlabel('epsilon')
    b.set_ylabel('share of releases in which a rise is found')
    b.set_title('How often rises survive the noise')
    clean(b)
    fa = [r['false_alarms_per_release'] for r in rows]
    finish(fig, 'spike_detection', 'Finding a surge in complaints from the released counts',
           f'{SOURCE}\nA rise is a day more than 3 standard deviations (counting and privacy noise) above the median of the other days and at least 1.5 times it. Cap 4, 300 releases per epsilon.\n'
           f'False alarms: {min(fa):.2f} to {max(fa):.2f} per release of 80 cells.', 1.03, -0.04)


def audit():
    d = load('privacy_audit.json')
    if not d:
        return
    rows = d['mechanisms']
    labels = []
    for r in rows:
        if r['name'].startswith('product'):
            labels.append(f'Shipped release, {r["name"].split("discrete ")[1].capitalize()}, epsilon {r["claimed_epsilon"]:g}')
        elif 'no cap' in r['name']:
            labels.append('No cap on users, noise for one cell')
        else:
            labels.append('Record counts, noise for one record')
    fig, ax = plt.subplots(figsize=(9.8, 4.0))
    for i, r in enumerate(rows):
        ok = r['holds']
        ax.barh(i, r['epsilon_lower_bound'], 0.56, color=AQUA if ok else ORANGE, zorder=2)
        ax.plot([r['claimed_epsilon']] * 2, [i - 0.4, i + 0.4], color=INK, linewidth=2.4, zorder=3)
        ax.text(max(r['epsilon_lower_bound'], r['claimed_epsilon']) + 0.15, i, f'measured at least {r["epsilon_lower_bound"]:.2f}, claimed {r["claimed_epsilon"]:g}' + ('' if ok else ': violated'),
                va='center', fontsize=9.5, color=INK)
    ax.set_yticks(range(len(rows)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 15)
    ax.set_xticks(range(0, 10, 2))
    ax.set_xlabel('epsilon: black line is the claim, bar is the lower bound an attack demonstrates (95% confidence)')
    clean(ax, 'x')
    ax.axhline(3.5, color='#c8c8c8', linewidth=0.8)
    t = d['target_user']
    finish(fig, 'privacy_audit', 'Attacking the release: no violation for the product, clear violations for two common shortcuts',
           f'{SOURCE}\nThe attacker knows all data except whether one user (the one touching the most cells: {t["records"]} records, {t["distinct_cells"]} cells) is present; {d["runs_per_dataset"]:,} releases with and without that user.\n'
           'A bar beyond the black line disproves the claim. A bar below it only shows the attack found no violation. Bounds above about 7 are limited by the number of runs.', 1.05, -0.06)


if __name__ == '__main__':
    for chart in (contributions, classifiers, privacy_utility, cap_tradeoff, population, error_sources, spikes, audit):
        chart()

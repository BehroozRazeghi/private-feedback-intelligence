# SPDX-License-Identifier: Apache-2.0
"""Readable views of a release. Everything here is computed from the noisy grid, so it can be shared as freely as
the release itself."""
from __future__ import annotations

import html

from .release import Release
from .taxonomy import Taxonomy

_BLOCKS = ' ▁▂▃▄▅▆▇█'


def sparkline(values: list[int]) -> str:
    top = max(max(values), 1)
    return ''.join(_BLOCKS[max(0, min(8, round(8 * max(v, 0) / top)))] for v in values)


def privacy_line(release: Release) -> str:
    n = release.noise
    extra = f', delta {n["delta"]:g}' if 'delta' in n else ''
    return (f'user-level differential privacy, epsilon {n["epsilon"]:g}{extra}; each user counts in at most {n["cap"]} cells; '
            f'{n["mechanism"]} noise, 95% of cells within ±{n["interval_95"]} of the capped count')


def render_text(release: Release, taxonomy: Taxonomy, exclude: tuple[str, ...] = ()) -> str:
    shares = release.shares(exclude)
    half = round(1.96 * release.total_std())
    lines = [f'Themes, {release.windows[0]} to {release.windows[-1]} ({len(release.windows)} windows)', privacy_line(release), '',
             f'{"theme":<30} {"users":>7} {"±":>5} {"share":>6}  trend']
    for theme, total in release.ranking(exclude=exclude):
        lines.append(f'{taxonomy.title(theme):<30} {max(total, 0):>7} {half:>5} {100 * shares[theme]:>5.1f}%  {sparkline(release.series(theme))}')
    spikes = release.spikes(exclude=exclude)
    lines.append('')
    lines += [f'Rise: {taxonomy.title(s["theme"])} in {s["window"]}: {s["count"]} against a usual {s["usual"]:.0f}' for s in spikes] or ['No theme rose clearly above its usual level.']
    lines.append('\n"users" is the number of distinct users per theme and window, summed over windows, after the cap and with noise added. Counts near the ± value are noise.')
    return '\n'.join(lines)


def render_html(release: Release, taxonomy: Taxonomy, exclude: tuple[str, ...] = (), title: str = 'Feedback themes') -> str:
    ranking = release.ranking(exclude=exclude)
    top = max(max(v for _, v in ranking), 1)
    half = round(1.96 * release.total_std())
    rows = []
    for theme, total in ranking:
        series, hi = release.series(theme), max(max(release.series(theme)), 1)
        step = 150 / max(len(series) - 1, 1)
        pts = ' '.join(f'{i * step:.1f},{34 - 30 * max(v, 0) / hi:.1f}' for i, v in enumerate(series))
        rows.append(f'<tr><td>{html.escape(taxonomy.title(theme))}</td><td class="n">{max(total, 0)}</td><td class="n">±{half}</td>'
                    f'<td><div class="bar" style="width:{100 * max(total, 0) / top:.1f}%"></div></td>'
                    f'<td><svg viewBox="0 0 150 36" width="150" height="36"><polyline points="{pts}" fill="none" stroke="#257de0" stroke-width="2"/></svg></td></tr>')
    spikes = ''.join(f'<li>{html.escape(taxonomy.title(s["theme"]))} in {html.escape(s["window"])}: {s["count"]} against a usual {s["usual"]:.0f}</li>' for s in release.spikes(exclude=exclude))
    return f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;color:#191919;max-width:860px;margin:32px auto;padding:0 16px}}table{{border-collapse:collapse;width:100%}}
td,th{{padding:6px 10px;border-bottom:1px solid #d9dee5;text-align:left}}.n{{text-align:right;font-variant-numeric:tabular-nums}}.bar{{height:14px;background:#257de0;border-radius:3px}}
p.note{{color:#5c5c5c;font-size:13px}}</style>
<h1>{html.escape(title)}</h1><p>{html.escape(release.windows[0])} to {html.escape(release.windows[-1])}. Released with {html.escape(privacy_line(release))}.</p>
<table><tr><th>Theme</th><th class="n">Users</th><th class="n">95%</th><th style="width:38%"></th><th>Over time</th></tr>{''.join(rows)}</table>
<h2>Rises</h2><ul>{spikes or '<li>No theme rose clearly above its usual level.</li>'}</ul>
<p class="note">Counts are distinct users per theme and window after the contribution cap, with noise added. A count close to the ± value is indistinguishable from zero.</p></html>'''

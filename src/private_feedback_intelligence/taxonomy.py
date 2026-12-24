# SPDX-License-Identifier: Apache-2.0
"""The theme list. It is fixed and public: chosen before looking at the confidential feedback, so that which themes
appear in a release says nothing about anyone's feedback. Discovering themes from private text is deliberately not
offered."""
from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path


@dataclass(frozen=True)
class Theme:
    id: str
    name: str
    description: str = ''
    keywords: tuple[str, ...] = ()


@dataclass(frozen=True)
class Taxonomy:
    name: str
    themes: tuple[Theme, ...]
    default: str
    description: str = ''

    @property
    def ids(self) -> list[str]:
        return [t.id for t in self.themes]

    def title(self, theme_id: str) -> str:
        return next((t.name for t in self.themes if t.id == theme_id), theme_id)

    @classmethod
    def from_dict(cls, d: dict) -> 'Taxonomy':
        themes = tuple(Theme(t['id'], t.get('name', t['id']), t.get('description', ''), tuple(k.lower() for k in t.get('keywords', []))) for t in d['themes'])
        ids = [t.id for t in themes]
        if len(set(ids)) != len(ids):
            raise ValueError('theme ids must be unique')
        default = d.get('default', ids[-1])
        if default not in ids:
            raise ValueError(f'the default theme {default!r} is not in the theme list')
        return cls(d.get('name', 'taxonomy'), themes, default, d.get('description', ''))


def load_taxonomy(name_or_path: str) -> Taxonomy:
    """A bundled taxonomy by name ('airline', 'product') or a JSON file of the same shape."""
    path = Path(name_or_path)
    if path.suffix == '.json' and path.exists():
        return Taxonomy.from_dict(json.loads(path.read_text()))
    try:
        text = resources.files('private_feedback_intelligence').joinpath(f'taxonomies/{name_or_path}.json').read_text(encoding='utf-8')
    except FileNotFoundError:
        raise ValueError(f'no taxonomy {name_or_path!r}; bundled ones are airline and product, or give a path to a JSON file') from None
    return Taxonomy.from_dict(json.loads(text))

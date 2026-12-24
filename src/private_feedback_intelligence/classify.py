# SPDX-License-Identifier: Apache-2.0
"""Assigning each piece of feedback to one theme of the fixed taxonomy.

    KeywordClassifier   counts the taxonomy's keywords; needs no training data and no model
    ModelClassifier     TF-IDF features and logistic regression, trained on labelled feedback you are allowed to
                        learn from (public or consented data); needs scikit-learn
    LLMClassifier       asks a language model behind an OpenAI-compatible endpoint, such as a local model server;
                        the text it sends has already been redacted by ``ingest``

A classifier must not be fitted on the confidential feedback it is then used to count: its parameters would be an
unaccounted release of that data. Train on other data, or use the keyword or language-model classifier.
"""
from __future__ import annotations

import re
from typing import Protocol

from .taxonomy import Taxonomy


class Classifier(Protocol):
    def classify(self, texts: list[str]) -> list[str]: ...


class KeywordClassifier:
    def __init__(self, taxonomy: Taxonomy):
        self.taxonomy = taxonomy
        self._patterns = [(t.id, [re.compile(r'(?<!\w)' + re.escape(k) + r'(?!\w)') for k in t.keywords]) for t in taxonomy.themes]

    def scores(self, text: str) -> dict[str, int]:
        low = text.lower()
        return {tid: sum(len(p.findall(low)) for p in patterns) for tid, patterns in self._patterns}

    def classify(self, texts: list[str]) -> list[str]:
        out = []
        for text in texts:
            s = self.scores(text)
            best = max(s.values(), default=0)
            out.append(next(tid for tid in self.taxonomy.ids if s[tid] == best) if best > 0 else self.taxonomy.default)
        return out


class ModelClassifier:
    """TF-IDF over words and word pairs, then multinomial logistic regression with balanced class weights."""

    def __init__(self, taxonomy: Taxonomy, C: float = 3.0):
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
        except ImportError as e:
            raise RuntimeError('The trained classifier needs: pip install "private-feedback-intelligence[ml]"') from e
        self.taxonomy = taxonomy
        import inspect
        strength = {'alpha': 1 / C} if 'alpha' in inspect.signature(LogisticRegression).parameters else {'C': C}     # scikit-learn 1.10 renamed C
        self.pipeline = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, lowercase=True),
                                      LogisticRegression(max_iter=2000, class_weight='balanced', **strength))

    def fit(self, texts: list[str], labels: list[str]) -> 'ModelClassifier':
        unknown = set(labels) - set(self.taxonomy.ids)
        if unknown:
            raise ValueError(f'labels not in the taxonomy: {sorted(unknown)}')
        self.pipeline.fit(texts, labels)
        return self

    def classify(self, texts: list[str]) -> list[str]:
        return list(self.pipeline.predict(texts))

    def save(self, path: str):
        import joblib
        joblib.dump({'taxonomy': self.taxonomy, 'pipeline': self.pipeline}, path)

    @classmethod
    def load(cls, path: str) -> 'ModelClassifier':
        """Load a model you saved yourself. The file is a pickle: never load one from an untrusted source."""
        import joblib
        d = joblib.load(path)
        obj = cls.__new__(cls)
        obj.taxonomy, obj.pipeline = d['taxonomy'], d['pipeline']
        return obj


class LLMClassifier:
    """One request per text to an OpenAI-compatible chat endpoint. Point ``base_url`` at a model server on your own
    network (llama.cpp, vLLM, Ollama, the sovereign-ai-engine gateway) to keep feedback text in house."""

    def __init__(self, taxonomy: Taxonomy, base_url: str, model: str, api_key: str | None = None, timeout: float = 120.0, transport=None):
        import httpx
        self.taxonomy, self.model, self.base_url = taxonomy, model, base_url.rstrip('/')
        self.http = httpx.Client(timeout=timeout, headers={'Authorization': f'Bearer {api_key}'} if api_key else {}, transport=transport)
        lines = '\n'.join(f'- {t.id}: {t.description or t.name}' for t in taxonomy.themes)
        self.system = ('You label customer feedback with exactly one theme from a fixed list. Answer with the theme id only, nothing else.\n'
                       f'If none fits, answer {taxonomy.default}.\n\nThemes:\n{lines}')

    def classify(self, texts: list[str]) -> list[str]:
        out = []
        for text in texts:
            r = self.http.post(f'{self.base_url}/chat/completions', json={'model': self.model, 'temperature': 0, 'max_tokens': 20, 'messages': [
                {'role': 'system', 'content': self.system}, {'role': 'user', 'content': text}]})
            r.raise_for_status()
            answer = (r.json()['choices'][0]['message'].get('content') or '').strip().lower()
            out.append(next((tid for tid in sorted(self.taxonomy.ids, key=len, reverse=True) if tid in answer), self.taxonomy.default))
        return out

import json

import pytest

from private_feedback_intelligence.classify import KeywordClassifier
from private_feedback_intelligence.taxonomy import Taxonomy, load_taxonomy


def test_bundled_taxonomies_are_well_formed():
    for name in ('product', 'airline'):
        t = load_taxonomy(name)
        assert t.default in t.ids and len(set(t.ids)) == len(t.ids) >= 8
        assert all(th.name and (th.keywords or th.id == t.default) for th in t.themes)
    with pytest.raises((ValueError, FileNotFoundError)):
        load_taxonomy('no-such-taxonomy')


def test_keyword_classifier():
    c = KeywordClassifier(load_taxonomy('product'))
    assert c.classify(['The app crashed twice while saving', 'I was charged twice this month', 'Please add dark mode', 'hello there']) == \
        ['reliability', 'billing', 'feature_request', 'other']
    a = KeywordClassifier(load_taxonomy('airline'))
    assert a.classify(['my flight was cancelled and nobody told me', 'you lost my bag again', 'thanks for the great trip']) == \
        ['cancelled_flight', 'lost_luggage', 'not_a_complaint']


def test_custom_taxonomy_from_a_file(tmp_path):
    path = tmp_path / 't.json'
    path.write_text(json.dumps({'name': 'shop', 'default': 'other', 'themes': [{'id': 'delivery', 'name': 'Delivery', 'keywords': ['late', 'courier']},
                                                                              {'id': 'other', 'name': 'Other'}]}))
    t = load_taxonomy(str(path))
    assert isinstance(t, Taxonomy) and t.title('delivery') == 'Delivery'
    assert KeywordClassifier(t).classify(['the courier was late', 'nice']) == ['delivery', 'other']


def test_trained_classifier_round_trip(tmp_path, demo_csv):
    pytest.importorskip('sklearn')
    import csv

    from private_feedback_intelligence.classify import ModelClassifier
    rows = list(csv.DictReader(open(demo_csv)))
    model = ModelClassifier(load_taxonomy('product')).fit([r['text'] for r in rows[:600]], [r['theme'] for r in rows[:600]])
    held_out = rows[600:900]
    predicted = model.classify([r['text'] for r in held_out])
    assert sum(p == r['theme'] for p, r in zip(predicted, held_out)) / len(held_out) > 0.9      # the demo phrases are easy; this checks the plumbing
    model.save(str(tmp_path / 'm.joblib'))
    assert ModelClassifier.load(str(tmp_path / 'm.joblib')).classify([r['text'] for r in held_out]) == predicted


def test_llm_classifier_sends_one_text_per_request():
    """A label must depend on one record only, or the sensitivity argument fails: no batching of users into one prompt."""
    httpx = pytest.importorskip('httpx')
    from private_feedback_intelligence.classify import LLMClassifier
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        user = body['messages'][-1]['content']
        answer = 'Theme: billing.' if 'charged' in user else 'reliability' if 'crash' in user else 'no idea'
        return httpx.Response(200, json={'choices': [{'message': {'content': answer}}]})

    c = LLMClassifier(load_taxonomy('product'), 'http://model.internal/v1', 'm', 'key', transport=httpx.MockTransport(handler))
    texts = ['I was charged twice', 'it crashes on start', 'something else entirely']
    assert c.classify(texts) == ['billing', 'reliability', 'other']
    assert len(seen) == 3
    for body, text in zip(seen, texts):
        users = [m['content'] for m in body['messages'] if m['role'] == 'user']
        assert users == [text] and body['temperature'] == 0
        assert not any(other in json.dumps(body) for other in texts if other != text)

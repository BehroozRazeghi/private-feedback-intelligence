import pytest

from private_feedback_intelligence.demo import generate


@pytest.fixture(scope='session')
def demo_csv(tmp_path_factory):
    return str(generate(tmp_path_factory.mktemp('demo') / 'feedback.csv', users=400))

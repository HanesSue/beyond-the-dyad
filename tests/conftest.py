from pathlib import Path

import pytest

from beyond_the_dyad import corpus
from beyond_the_dyad.diplomacy import Processor

# 测试用的小型参考数据
TEST_DATA = Path(__file__).resolve().parent / "data"


@pytest.fixture(scope="session")
def test_data():
    return TEST_DATA


@pytest.fixture(scope="session")
def messages():
    return Processor().load()


@pytest.fixture(scope="session")
def diplomacy():
    return corpus.load_diplomacy()


@pytest.fixture(scope="session")
def enron_corpus():
    return corpus.load_enron()

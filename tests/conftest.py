import pytest

from ucpred.io import CaseWindowBuilder, load_raw


@pytest.fixture(scope="session")
def raw():
    return load_raw()


@pytest.fixture(scope="session")
def builder(raw):
    return CaseWindowBuilder(raw)

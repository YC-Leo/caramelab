"""Fixtures for the dessertfab tests."""
import pytest

from . import cases


@pytest.fixture(autouse=True)
def _clear_hits():
    """Every test starts and ends with an empty record of user code that ran."""
    cases.HITS.clear()
    yield
    cases.HITS.clear()


@pytest.fixture(autouse=True)
def _restore_adapters():
    """Adapters a test registers are removed after it, so no test depends on another's registrations."""
    from caramelab.dessertfab import adapters
    before = adapters.registered()
    yield
    for name in adapters.registered():
        if name not in before:
            adapters.unregister(name)

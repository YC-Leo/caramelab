"""CarameLens needs the optional `lens` install (scipy, matplotlib); without it these tests are skipped."""
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("scipy")

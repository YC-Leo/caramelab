"""Smoke test for an installed CarameLens (run from outside the source tree, against the installed wheel).

python wheel_smoke.py            # with the 'lens' extra installed: API, CLI, offline report assets
python wheel_smoke.py --bare     # without the extra: importing must fail with an actionable message
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path


def bare():
    import caramelab  # noqa: F401  (the base package works without the extra)

    try:
        from caramelab import lens  # noqa: F401
    except ImportError as exc:
        assert "pip install 'caramelab[lens]'" in str(exc), exc
        print("bare install: clear ImportError ->", exc)
        return
    raise AssertionError("caramelab.lens imported without its optional dependencies")


def full():
    import numpy as np
    import pandas as pd
    import caramelab
    from caramelab import lens

    assert "site-packages" in lens.__file__, f"not the installed package: {lens.__file__}"
    static = Path(lens.__file__).with_name("static")
    assert {p.name for p in static.iterdir()} >= {"report.css", "report.js"}, "report assets missing from the wheel"
    g = np.random.default_rng(0)
    d = pd.DataFrame(g.normal(size=(600, 4)), columns=list("abcd"))
    d["site"] = np.repeat(np.arange(30), 20)
    d["y"] = d.a + g.normal(size=600)
    r = lens.audit(
        d,
        target="y",
        task="regression",
        roles={"entity": "site"},
        deployment="new_entity",
        modules=["stability", "entity_scope"],
    )
    assert r.metadata["lens_version"] == lens.__version__ and r.metadata["host_package"] == "caramelab " + caramelab.__version__
    assert r.section("entity_scope").findings.shape[0] > 0 and r.frame("stability").shape[0] == 4
    with tempfile.TemporaryDirectory() as tmp:
        out = r.to_bundle(Path(tmp) / "api")
        html = (out / "report.html").read_text()
        # Offline: no external scripts, styles, fonts or images.
        assert not re.search(r'(src|href)="(https?:)?//', html), "report references an external resource"
        assert "data:image/png;base64," in html
        csv = Path(tmp) / "d.csv"
        d.to_csv(csv, index=False)
        cli = subprocess.run(
            [
                sys.executable,
                "-m",
                "caramelab.lens",
                str(csv),
                "--target",
                "y",
                "--task",
                "regression",
                "--entity",
                "site",
                "--deployment",
                "new_entity",
                "--modules",
                "entity_scope",
                "--out",
                str(Path(tmp) / "cli"),
            ],
            capture_output=True,
            text=True,
        )
        assert cli.returncode == 0, cli.stderr
        assert (Path(tmp) / "cli" / "report.html").is_file() and (Path(tmp) / "cli" / "evidence.json").is_file()
    print(f"CarameLens {lens.__version__} (caramelab {caramelab.__version__}): API, CLI and offline report OK")


if __name__ == "__main__":
    bare() if "--bare" in sys.argv else full()

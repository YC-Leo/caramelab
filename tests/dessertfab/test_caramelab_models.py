"""Affogato and Crepe as examples of independently written models: both are drawn from their objects and source
without being trained or run, and without any adapter."""


import os
import sys

import pytest

from caramelab import dessertfab as fab


@pytest.mark.parametrize('which', ['affogato', 'crepe'])
def test_reference_models_are_drawn_without_running_them(which):
    import caramelab
    mod = __import__(f'caramelab.{which}', fromlist=['x'])
    cls = getattr(mod, which.capitalize())
    model = cls()
    folder = os.path.join(os.path.dirname(caramelab.__file__), which)
    ran = []

    def prof(frame, event, arg):
        if event == 'call' and frame.f_code.co_filename.startswith(folder):
            ran.append(frame.f_code.co_name)
    sys.setprofile(prof)
    try:
        d = fab.blueprint(model, user_packages='caramelab').to_contract()
    finally:
        sys.setprofile(None)
    assert ran == []
    assert fab.validate(d) == []
    keys = [c['key'] for c in d['components']]
    assert any(k.endswith('#fit') for k in keys) and any(k.endswith('#predict') for k in keys)
    assert any(c.get('code') for c in d['components'])

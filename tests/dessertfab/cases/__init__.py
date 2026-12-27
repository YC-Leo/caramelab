"""Synthetic code that the dessertfab tests draw. No real data; all secret-looking values are fake.

HITS records every piece of user code that runs, so a test can check that reading ran none of it."""
HITS = []

from . import basics, custom, exceptions, hooks, managers, metaclass_hooks, partial, parts, secret_names, secrets, skips  # noqa: E402,F401

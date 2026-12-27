"""Partial pipelines: training only, inference only, a method whose name says nothing about its stage, and
standalone steps."""


def prepare(x):
    """Prepare a feature."""
    return x + 1


def optimize(x):
    """One optimisation step."""
    return x * 2


def finish(x):
    """Final post-processing."""
    return x / 2


class TrainOnly:
    """Fits only."""

    def fit(self, x):
        return optimize(prepare(x))


class InferOnly:
    """Predicts only."""

    def predict(self, x):
        return finish(prepare(x))


class Unconventional:
    """A method whose name says nothing about its stage."""

    def assemble(self, x):
        return optimize(prepare(x))


def feature_step(x):
    """Standalone feature extraction."""
    return prepare(x)


def objective(x):
    """Standalone optimisation objective."""
    return optimize(x)


def postprocess(x):
    """Standalone post-processing."""
    return finish(x)

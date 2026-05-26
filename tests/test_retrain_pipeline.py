import pytest


def test_retrain_importable():
    from src.ops import retrain_pipeline  # noqa: F401
    assert hasattr(retrain_pipeline, 'run_retrain')

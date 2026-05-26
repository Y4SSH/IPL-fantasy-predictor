import os
from pathlib import Path
import pytest

from src.ops.prediction_logger import PRED_LOG, log_prediction


def test_log_prediction_creates_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    log_prediction('Test Player', 42.5, model='model_50')
    assert PRED_LOG.exists()
    content = PRED_LOG.read_text()
    assert 'Test Player' in content

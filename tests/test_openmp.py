import os
import subprocess
import sys

import pytest

from ucpred.openmp import require_single_runtime, torch_lib_dir

# Runs in a subprocess because the failure is a deadlock or an abort of the whole interpreter.
SCRIPT = """
import numpy as np
import xgboost as xgb
from torch import nn
import torch
from ucpred.models import ucnet

torch.set_num_threads(4)
X = np.random.default_rng(0).random((20000, 20), dtype=np.float32)
xgb.train({"nthread": 4, "tree_method": "hist"}, xgb.DMatrix(X, label=X[:, 0] > 0.5, nthread=4), 3)
net = nn.Conv1d(20, 8, 3, padding=2, dilation=2)
net(torch.randn(32, 20, 168)).sum().backward()
xgb.train({"nthread": 4, "tree_method": "hist"}, xgb.DMatrix(X, label=X[:, 0] > 0.5, nthread=4), 3)
print("ok")
"""


def test_torch_and_xgboost_share_one_openmp_runtime():
    out = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=180)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr[-2000:]


@pytest.mark.skipif(sys.platform != "darwin", reason="only macOS has two OpenMP runtimes")
def test_guard_refuses_without_shared_runtime(monkeypatch):
    monkeypatch.setenv("DYLD_LIBRARY_PATH", "")
    with pytest.raises(RuntimeError, match="env-file"):
        require_single_runtime()
    monkeypatch.setenv("DYLD_LIBRARY_PATH", os.fspath(torch_lib_dir()))
    require_single_runtime()

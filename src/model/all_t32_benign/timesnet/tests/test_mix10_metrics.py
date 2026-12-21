"""Check deterministic score cutoffs and cosine bank parity."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.model.all_t32_benign.experiments.report_mix10_evaluation import Mix10Metrics
from src.model.all_t32_benign.experiments.vertex_evaluate_mix10 import GpuCosine
from src.model.all_t32_benign.timesnet.scoring import KNNScorer


def test_tied_scores_at_low_fpr():
    benign = np.r_[np.ones(52), np.zeros(948)]
    values = Mix10Metrics.metrics(benign, np.ones(200))
    assert values["auroc"] == pytest.approx(0.974)
    for suffix in ("01", "1", "5"):
        assert values["recall_" + suffix] == values["fpr_" + suffix] == 0


def test_cutoffs_with_unique_scores():
    values = Mix10Metrics.metrics(np.arange(1000), np.array([998, 990, 960, 0]))
    assert [values["recall_" + k] for k in ("01", "1", "5")] == [0, 0.5, 0.75]
    assert [values["fpr_" + k] for k in ("01", "1", "5")] == [0.001, 0.01, 0.05]


def test_cuda_search_algorithm_against_cpu(monkeypatch):
    class IsolatedKNN(KNNScorer):
        pass

    monkeypatch.setattr(torch.Tensor, "cuda", lambda tensor: tensor)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    rng = np.random.default_rng(724)
    scorer = IsolatedKNN(max_bank=80).fit(rng.normal(size=(150, 128)))
    data = rng.normal(size=(32, 128))
    expected = scorer.score(data)
    GpuCosine.install(SimpleNamespace(KNNScorer=IsolatedKNN))
    for key, result in scorer.score(data, chunk=7).items():
        np.testing.assert_allclose(expected[key], result, atol=2e-6, rtol=0)

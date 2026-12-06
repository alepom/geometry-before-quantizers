import numpy as np

from geoq import geometry, metrics, predictor
from geoq.quantizers import make
from geoq.search import exact_topk, merge_topk

from conftest import anisotropic


def test_merge_topk_equals_full_sort():
    rng = np.random.default_rng(0)
    S = rng.standard_normal((5, 1000)).astype(np.float32)
    bi, bs = np.empty((5, 0), np.int64), np.empty((5, 0), np.float32)
    for s in range(0, 1000, 137):
        bi, bs = merge_topk(bi, bs, S[:, s:s + 137], s, 12)
    np.testing.assert_array_equal(bi, np.argsort(-S, axis=1)[:, :12])


def test_exact_topk_excludes_self():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((300, 16)).astype(np.float32)
    ids, _ = exact_topk(X[:7], X, 5, self_idx=np.arange(7))
    assert not np.any(ids == np.arange(7)[:, None])


def test_ndcg_and_recall():
    top = np.array([[3, 1, 2]])
    gains = [{1: 1.0, 2: 2.0}]
    disc = 1 / np.log2(np.arange(2, 5))
    expect = (1.0 * disc[1] + 2.0 * disc[2]) / (2.0 * disc[0] + 1.0 * disc[1])
    assert np.isclose(metrics.ndcg(top, gains, k=3)[0], expect)
    assert metrics.recall_vs_exact(np.array([[1, 2, 3]]), np.array([[3, 9, 1]]), 3)[0] == 2 / 3


def test_two_stage_perfect_candidates(data_small):
    X, Q = data_small
    gt, _ = exact_topk(Q, X, 50)
    perm = gt[:, ::-1].copy()                # stessi candidati in ordine invertito
    res = metrics.two_stage(Q, X, perm, gt[:, :10], [{}] * len(Q), [50])
    assert res[50]["recall"].mean() == 1.0


def test_rwf_matches_highrate_gain():
    lam = 0.98 ** np.arange(128)
    hr = 10 * np.log10(lam.mean() / np.exp(np.log(lam).mean())) / 6.02
    assert abs(geometry.rwf_bits_saved(lam, np.ones(128), 8.0) - hr) < 0.02   # alta risoluzione
    assert geometry.rwf_bits_saved(lam, np.ones(128), 0.5) > 0               # sempre un guadagno


def test_calibrated_kappa_matches_turboquant_theory():
    """Su dati centrati κ stimato ≈ D_b/(1-D_b) teorico e la recall simulata ≈ misurata."""
    X = anisotropic(20_000, 128, seed=3, mean_norm=0.5)
    rng = np.random.default_rng(4)
    Q = X[rng.choice(len(X), 120, replace=False)] + 0.15 * rng.standard_normal((120, 128)).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    gt, _ = exact_topk(Q, X, 300)
    q = make({"method": "turboquant", "bits": 2, "centered": True}, 128).fit(X).add(X)
    cal = predictor.calibrate(q, Q, X, q.mu, gt)
    theory = q.D_b / (1 - q.D_b)
    assert abs(cal["kappa_random"] - theory) / theory < 0.15, (cal, theory)
    measured = metrics.recall_vs_exact(q.search(Q, 10)[0], gt[:, :10]).mean()
    sim = predictor.simulate(Q, X, q.mu, cal["kappa_top"], gt, ks=(10, 100), draws=4)
    assert abs(sim["recall@10"].mean() - measured) < 0.06, (sim["recall@10"].mean(), measured)

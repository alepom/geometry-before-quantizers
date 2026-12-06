import numpy as np
import pytest

from geoq.metrics import recall_vs_exact
from geoq.quantizers import make
from geoq.quantizers.klt import allocate
from geoq.quantizers.turboquant import TurboQuantMSE, codebook_distortion, lloyd_max_codebook
from geoq.search import exact_topk

PAPER_MSE = {1: 0.363, 2: 0.117, 3: 0.0345, 4: 0.0095}

SPECS = [
    {"method": "turboquant", "bits": 2, "centered": False},
    {"method": "turboquant", "bits": 2, "centered": True},
    {"method": "klt", "bits": 1, "weighting": "mse"},
    {"method": "klt", "bits": 2, "weighting": "doc"},
    {"method": "klt", "bits": 0.5, "weighting": "doc"},
    {"method": "binary_sym", "bits": 1, "centered": True},
    {"method": "binary_asym", "bits": 1, "centered": True},
    {"method": "sq", "bits": 4},
    {"method": "sq", "bits": 8},
    {"method": "rabitq", "bits": 1},
    {"method": "rabitq", "bits": 4},
    {"method": "pq", "bits": 2},
]

EXPECTED_BYTES = {  # d = 64
    "turboquant": lambda b: 64 * b / 8 + 4,
    "klt": lambda b: np.ceil(64 * b / 8),
    "binary_sym": lambda b: 8,
    "binary_asym": lambda b: 8,
    "sq": lambda b: 64 * b / 8,
    "pq": lambda b: 64 * b / 8,
}


def test_turboquant_codebook_matches_paper():
    for b, ref in PAPER_MSE.items():
        assert abs(codebook_distortion(lloyd_max_codebook(b, 768)[0], 768) - ref) / ref < 0.08


def test_turboquant_mse_on_unit_vectors():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((3000, 256)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    for b in (1, 2, 4):
        tq = TurboQuantMSE(256, b, seed=b).fit(X).add(X)
        Xh = tq._decode(np.arange(len(X))) @ tq.Pi  # dallo spazio ruotato a quello originale
        mse = float(np.mean(np.sum((X - Xh) ** 2, axis=1)))
        assert abs(mse - PAPER_MSE[b]) / PAPER_MSE[b] < 0.1, (b, mse)


def test_allocate_budget_and_order():
    lam = np.array([8.0, 4.0, 2.0, 1.0, 0.01])
    b = allocate(lam, 10)
    assert b.sum() == 10
    assert np.all(np.diff(b) <= 0)       # più varianza → più bit
    assert b[-1] == 0


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: "-".join(str(v) for v in s.values()))
def test_contract(spec, data_small):
    X, Q = data_small
    q = make(spec, X.shape[1], seed=0).fit(X).add(X)
    assert q.n == len(X)
    ids, sc = q.search(Q, 20)
    assert ids.shape == (len(Q), 20) and sc.shape == (len(Q), 20)
    assert np.all(np.diff(sc, axis=1) <= 1e-5), "score non ordinati"
    sub = q.score_subset(Q, ids)
    if sub is not None:  # gli score per id devono coincidere con quelli della ricerca
        np.testing.assert_allclose(sub, sc, rtol=1e-3, atol=1e-3)
    m = spec["method"]
    if m in EXPECTED_BYTES:
        assert q.bytes_per_vec == pytest.approx(EXPECTED_BYTES[m](spec["bits"]))


def test_quality_ordering(data_small):
    X, Q = data_small
    gt, _ = exact_topk(Q, X, 10)
    rec = {}
    for spec in ({"method": "sq", "bits": 8}, {"method": "turboquant", "bits": 1, "centered": True}):
        q = make(spec, X.shape[1]).fit(X).add(X)
        rec[spec["method"]] = recall_vs_exact(q.search(Q, 10)[0], gt).mean()
    assert rec["sq"] > 0.95
    assert rec["sq"] > rec["turboquant"]


def test_klt_beats_random_rotation_on_anisotropic(data_small):
    """Su dati anisotropi la base PCA con allocazione dei bit ha errore minore della rotazione casuale."""
    X, _ = data_small
    errs = {}
    for spec in ({"method": "klt", "bits": 2, "weighting": "mse"}, {"method": "turboquant", "bits": 2, "centered": True}):
        q = make(spec, X.shape[1]).fit(X).add(X)
        rows = np.arange(len(X))
        if spec["method"] == "klt":
            Xh = q._decode(rows) @ q.U.T + q.mu
        else:
            Xh = q._decode(rows) @ q.Pi + q.mu
        errs[spec["method"]] = float(((X - Xh) ** 2).sum(1).mean())
    assert errs["klt"] < errs["turboquant"]


def test_klt_query_weighting_requires_queries(data_small):
    X, Q = data_small
    q = make({"method": "klt", "bits": 1, "weighting": "query"}, X.shape[1])
    assert q.needs_queries
    with pytest.raises(ValueError):
        q.fit(X)
    q.fit(X, Q).add(X)
    assert q.bytes_per_vec == 8


def test_self_exclusion(data_small):
    X, Q = data_small
    self_idx = np.arange(len(Q))  # finge che la query i sia il documento i
    for spec in ({"method": "turboquant", "bits": 2, "centered": True}, {"method": "rabitq", "bits": 2}):
        q = make(spec, X.shape[1]).fit(X).add(X)
        ids, _ = q.search(X[: len(Q)], 10, self_idx)
        assert not np.any(ids == self_idx[:, None])

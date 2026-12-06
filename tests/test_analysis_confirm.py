"""Regression tests for the decision rules of protocol v1 (geoq.analysis, geoq.confirm) on synthetic tables
whose answer is known. Several reproduce findings of the pre-freeze review (B1, B2, I1, I4, M4)."""
import numpy as np
import pandas as pd
import pytest

from geoq import analysis, config, confirm


def test_anova2_pure_model_effect():
    tab = pd.DataFrame([[0.3] * 4, [0.5] * 4, [0.7] * 4], index=list("abc"), columns=list("wxyz"))
    m, k, i = analysis._anova2(tab)
    assert m == pytest.approx(1.0) and k == pytest.approx(0.0, abs=1e-12) and i == pytest.approx(0.0, abs=1e-12)


def test_anova2_shares_sum_to_one():
    rng = np.random.default_rng(0)
    tab = pd.DataFrame(rng.random((6, 5)))
    assert sum(analysis._anova2(tab)) == pytest.approx(1.0)


def test_b_equiv_interpolates_and_flags_out_of_range():
    bs, rs = np.array([1.0, 2.0, 4.0]), np.array([0.5, 0.7, 0.9])
    assert analysis._b_equiv(bs, rs, 0.7) == pytest.approx(2.0)
    assert 2.0 < analysis._b_equiv(bs, rs, 0.8) < 4.0
    assert np.isnan(analysis._b_equiv(bs, rs, 0.95))          # above the measured range
    assert analysis._b_equiv(bs, rs, 0.40) == -np.inf         # below it: negative saving


def test_b_equiv_takes_the_first_crossing_despite_dips_and_ties():  # review I4
    bs = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    assert analysis._b_equiv(bs, np.array([0.5, 0.70, 0.68, 0.8, 0.9, 0.95]), 0.70) == pytest.approx(2.0)
    assert analysis._b_equiv(bs, np.array([0.5, 0.7, 0.8, 0.9, 1.0, 1.0]), 1.0) == pytest.approx(5.0)


def _grid_frame(n_models=5, datasets=("d1", "d2")):
    """Synthetic grid: quality = model effect + tiny method effect, geometry-driven centering gain."""
    rows = []
    for ds in datasets:
        for i in range(n_models):
            m, mu, base = f"m{i}", 0.3 + 0.12 * i, 0.4 + 0.08 * i
            rows.append({"dataset": ds, "model": m, "method": "float32", "family": "float32", "bits": 32.0,
                         "run_id": "float32", "bytes_per_vec": 3072.0, "ndcg@10": base + 0.02, "recall@10": 1.0,
                         "geo.mean_norm": mu})
            for b in (1, 2, 4):
                for j, fam in enumerate(analysis.FAMILIES[b]):
                    rec = 1 - 0.3 / b - (0.2 * mu / b if fam == "tq" else 0.0) - 0.002 * j
                    rows.append({"dataset": ds, "model": m, "method": fam, "family": fam, "bits": float(b),
                                 "run_id": f"{fam}_b{b}", "bytes_per_vec": 96.0 * b, "ndcg@10": base + 0.001 * j,
                                 "recall@10": rec, "geo.mean_norm": mu})
    return pd.DataFrame(rows)


def test_h1_supported_when_the_model_dominates():
    r = confirm.h1(_grid_frame())
    assert r["verdict"] == "supported"
    assert r["median_model_share"] > 0.9 and r["share_cells_model_share_ge_0.5"] == 1.0


def test_h1_not_supported_when_the_method_dominates():
    df = _grid_frame()
    mask = df.method != "float32"
    df.loc[mask, "ndcg@10"] = 0.5 + 0.05 * df.loc[mask, "family"].map(
        {f: j for j, f in enumerate(sorted(set(sum(analysis.FAMILIES.values(), []))))})
    assert confirm.h1(df)["verdict"] == "not supported"


def test_h1_not_supported_by_pure_noise():  # review M1: the old clause "model > method" passed on noise
    rng = np.random.default_rng(1)
    df = _grid_frame(n_models=18, datasets=("d1", "d2", "d3"))
    df["ndcg@10"] = rng.random(len(df))
    assert confirm.h1(df)["verdict"] == "not supported"


def test_h2_detects_geometry_driven_centering_gain():
    r = confirm.h2(_grid_frame(n_models=8))
    assert r["rho"] == pytest.approx(1.0) and r["verdict"] == "supported"


def _h4_frame(families, err=0.005):
    return pd.DataFrame({"family": families, "method": ["binary_x" if f.startswith("bin") else f for f in families],
                         "recall@10": [0.8] * len(families), "pred_recall@10_pred": [0.8 + err] * len(families)})


def test_h4_needs_every_family():  # review B2: a family without predictions used to vanish
    present = [f for f in confirm.FLOAT_QUERY if f != "opq"]
    r = confirm.h4(_h4_frame(present))
    assert r["verdict"] == "not decided" and r["absent_families"] == ["opq"]
    assert confirm.h4(_h4_frame(confirm.FLOAT_QUERY))["verdict"] == "supported"


def test_h4_includes_asymmetric_binary_and_excludes_symmetric():
    df = pd.concat([_h4_frame(confirm.FLOAT_QUERY), _h4_frame(["bin-sym-c"], err=-0.2)], ignore_index=True)
    df.loc[df.family == "bin-asym", "pred_recall@10_pred"] = 0.7
    r = confirm.h4(df)
    assert "bin-sym-c" in r["symmetric_binary_descriptive"] and "bin-sym-c" not in r["families"]
    assert r["verdict"] == "not supported" and r["failing"] == ["bin-asym"]


def _tax_frame(klt2=0.93, klt1=0.78, widths=6):
    rows = []
    curve = (0.5, 0.65, 0.78, 0.87, 0.93, 0.96)[:widths]
    for i in range(6):
        m = f"m{i}"
        for b, rec in zip(range(1, widths + 1), curve):
            rows.append({"dataset": "d", "model": m, "family": "tq-c", "bits": float(b), "recall@10": rec})
        rows.append({"dataset": "d", "model": m, "family": "klt-query", "bits": 2.0, "recall@10": klt2,
                     "geo.bits_saved_rwf_query_b2": 3.0 + 0.05 * i})
        rows.append({"dataset": "d", "model": m, "family": "klt-query", "bits": 1.0, "recall@10": klt1,
                     "geo.bits_saved_rwf_query_b1": 2.0 + 0.05 * i})
    return pd.DataFrame(rows)


def test_h3_uses_every_measured_turboquant_width():
    r = confirm.h3(_tax_frame())
    assert r["share_above_range"] == 0.0 and r["share_below_range"] == 0.0
    assert r["median_observed"] == pytest.approx(2.5, abs=0.01)


def test_h3_counts_negative_savings_against_the_hypothesis():  # review I4
    r = confirm.h3(_tax_frame(klt1=0.40))
    assert r["share_below_range"] == 0.5 and r["verdict"] == "not supported"


def test_h3_excludes_pairs_with_an_incomplete_curve():  # review B2/I5
    r = confirm.h3(_tax_frame(widths=4))
    assert r["excluded_incomplete_tq_curve"] == 12 and r["verdict"] == "no data"


def test_preregistered_pairs_are_fixed():  # review I1, M4
    pairs = confirm.preregistered_pairs()
    assert len(pairs) == 80 and len(set(pairs)) == 80
    # DEVIATIONS.md, D1: the ESCI pilot used multilingual-e5-base, not e5-base-v2
    assert ("esci-us", "multilingual-e5-base") not in pairs and ("esci-us", "openai-3-large") not in pairs
    assert ("esci-us", "e5-base-v2") in pairs
    assert not any(m in ("openai-3-large-1536", "voyage-4", "cohere-embed-v4") for _, m in pairs)
    assert not any(d == "trec-covid" and m in confirm.API_MODELS for d, m in pairs)
    assert not any(d in confirm.EXPLORATORY for d, _ in pairs)


def test_completeness_requires_every_pass(tmp_path, monkeypatch):  # review B2
    monkeypatch.setattr(config, "RESULTS", tmp_path)
    for m, marks in (("full", ["quick", "full", "opq"]), ("partial", ["quick"]), ("broken", ["quick", "full.failed"])):
        f = tmp_path / "runs" / "d" / m
        f.mkdir(parents=True)
        for k in marks:
            (f / f".pass_{k}").touch()
    full = tmp_path / "runs" / "d" / "full"
    (full / "opq_b1.error.txt").write_text("boom")            # failed, never succeeded
    (full / "pq_b2.error.txt").write_text("boom")             # failed once, then succeeded
    for rid in ("float32", "pq_b2"):
        (full / f"{rid}.json").write_text("{}")
    ok, missing, errors, absent = confirm.completeness(
        [("d", "full"), ("d", "partial"), ("d", "broken"), ("d", "none")], confirm.PASSES, grid="quick")
    assert ok == [("d", "full")]
    assert missing == {"d/partial": "pass not finished: full, opq", "d/broken": "pass failed: full",
                       "d/none": "no results"}
    assert errors == {"d/full": ["opq_b1"]}                    # review 2, finding 7
    assert "turboquant_b1" in absent["d/full"] and "pq_b2" not in absent["d/full"]


def test_collect_reads_only_the_selected_folders(tmp_path, monkeypatch):  # review I3
    import json
    from geoq import collect
    monkeypatch.setattr(config, "RESULTS", tmp_path)
    for d, m in (("seen", "a"), ("held", "a"), ("held", "b")):
        f = tmp_path / "runs" / d / m
        f.mkdir(parents=True)
        json.dump({"dataset": d, "model": m, "run_id": "float32", "method": "float32", "bits": 32}, open(f / "float32.json", "w"))
    df = collect.collect(datasets=["seen"], pairs=[("held", "b")])
    assert sorted(zip(df.dataset, df.model)) == [("held", "b"), ("seen", "a")]
    assert not (tmp_path / "runs.parquet").exists()


def test_lock_stamp_certifies_the_frozen_code(tmp_path):  # review 2, finding 1
    from geoq import lock
    (tmp_path / "configs").mkdir()
    (tmp_path / "src" / "geoq").mkdir(parents=True)
    (tmp_path / "protocol-v1.md").write_text("rules")
    (tmp_path / "configs" / "grid.yaml").write_text("a: 1")
    code = tmp_path / "src" / "geoq" / "run.py"
    code.write_text("x = 1")
    assert lock.stamp(root=tmp_path) is None                  # before the freeze
    lock.write(root=tmp_path)
    sha = lock.lock_sha256(root=tmp_path)
    assert lock.stamp(root=tmp_path) == sha and lock.changed(root=tmp_path) == []
    code.write_text("x = 2")                                  # edited after the freeze
    assert lock.stamp(root=tmp_path) == f"dirty:{sha}" and lock.changed(root=tmp_path) == ["src/geoq/run.py"]
    code.write_text("x = 1")
    (tmp_path / "src" / "geoq" / "new.py").write_text("")     # a new module appeared
    assert lock.stamp(root=tmp_path) == f"dirty:{sha}"


def test_stale_pairs_rejects_every_unstamped_row():  # review 1 I2, review 2 finding 6
    df = pd.DataFrame({"dataset": ["d"] * 5, "model": ["ok", "none", "dirty", "geo", "other"],
                       "lock_sha256": ["abc", None, "dirty:abc", "abc", "xyz"],
                       "geo.lock_sha256": ["abc", "abc", "abc", np.nan, "abc"]})
    assert confirm.stale_pairs(df, {"abc"}) == ["d/dirty", "d/geo", "d/none", "d/other"]
    assert confirm.stale_pairs(df.drop(columns=["geo.lock_sha256"]), {"abc"}) == \
        ["d/dirty", "d/geo", "d/none", "d/ok", "d/other"]


def test_accepted_digests_include_declared_refreezes(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT", tmp_path)
    (tmp_path / "protocol-v1.lock").write_text("{}")
    old = "a" * 64
    (tmp_path / "DEVIATIONS.md").write_text(f"2027-01-02: fix X, re-frozen; accepted lock sha256: {old}\n")
    from geoq import lock
    assert confirm.accepted_digests() == {lock.lock_sha256(root=tmp_path), old}


def test_rules_return_no_data_on_sparse_tables():  # review 2, finding 5
    df = _grid_frame(n_models=2, datasets=("d1",))
    assert confirm.h1(df)["verdict"] == "no data"
    assert confirm.dispersion_descriptive(df.iloc[:0]) == {}

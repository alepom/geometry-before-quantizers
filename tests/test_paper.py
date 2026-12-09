"""The paper's generators: confirmatory numbers stay pending until the analysis, and the printed thresholds are the
coded ones."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def pn():
    return _load("paper_numbers")


def test_thresholds_match_the_deciding_code(pn):
    pn.check_thresholds()


def test_confirmatory_macros_pending_without_the_analysis(pn):
    m = pn.rule_macros("Conf", None)
    assert m and all(v == pn.PENDING for v in m.values())
    assert set(m) == {"Conf" + k[4:] for k in pn.rule_macros("Expl", pn.frozen_exploratory())}


def test_exploratory_macros_come_from_the_frozen_copy(pn):
    frozen = pn.frozen_exploratory()
    assert frozen["set"] == "exploratory"
    m = pn.rule_macros("Expl", frozen)
    assert m["ExplVerdictHOne"] in {"supported", "not supported", "not decided"}
    assert m["ExplHTwoRho"] == f"{frozen['H2']['rho']:.2f}"


def test_confirmatory_reader_rejects_another_set(pn, tmp_path, monkeypatch):
    f = tmp_path / "confirmatory.json"
    f.write_text(json.dumps({"set": "exploratory"}))
    monkeypatch.setattr(pn, "CONF_JSON", f)
    with pytest.raises(SystemExit):
        pn.confirmatory()
    monkeypatch.setattr(pn, "CONF_JSON", tmp_path / "absent.json")
    assert pn.confirmatory() is None


def test_verdict_table_marks_pending(pn):
    t = pn.table_verdicts(pn.frozen_exploratory(), None)
    assert t.count(pn.PENDING) == 4


def test_figures_refuse_confirmatory_before_the_analysis():
    if (ROOT / "results" / "confirm" / "confirmatory.json").exists():
        pytest.skip("the confirmatory analysis has run")
    r = subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "paper_figures.py"), "--confirmatory"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode != 0 and "confirmatory analysis has not run" in (r.stderr + r.stdout)


def test_figure_families_match_the_rules():
    sys.path.insert(0, str(ROOT / "src"))
    from geoq import confirm
    pf = _load("paper_figures")
    assert pf.FLOAT_QUERY_FAMILIES == confirm.FLOAT_QUERY
    assert set(pf.FAMILY_TEXT) == set(confirm.FLOAT_QUERY)


def test_rule_macros_survive_a_rule_without_data(pn):
    d = {"set": "confirmatory", "pairs_used": 0, "pairs_expected": 80, "missing": {"quora/bge-m3": "pass not finished"},
         "H1": {"verdict": "no data"}, "H2": {"verdict": "no data"}, "H3": {"verdict": "no data"},
         "H4": {"verdict": "no data"}}
    m = pn.rule_macros("Conf", d)
    assert set(m) == {"Conf" + k for k in pn.RULE_KEYS}
    assert m["ConfVerdictHOne"] == "no data" and m["ConfHTwoRho"] == pn.NA
    assert "BGE-M3 on Quora" in m["ConfMissingList"]
    assert "no data" in pn.table_verdicts(pn.frozen_exploratory(), d)
    pn.table_h4(d)


def test_design_macros_describe_the_freeze_and_its_deviation(pn):
    """The original lock comes from the tag protocol-v1, the lock in force from the last re-freeze tag, and every
    declared deviation has its tag (DEVIATIONS.md, D1)."""
    m = pn.design_macros()
    assert m["FreezeLockDigestShort"] == "4116d988f12b"
    entries, tags = pn.deviations()
    assert entries[0] == "D1" and tags[0] == "protocol-v1-dev1" and len(entries) == len(tags)
    assert m["DevTag"] == tags[-1] and m["LockDigest"] == pn.lock_digest_at(tags[-1])
    assert m["DeviationsText"].endswith("declared deviation" + ("" if len(entries) == 1 else "s"))


def test_protocol_bundle_matches_its_lock(tmp_path):
    """The deposit archive comes from the last freeze tag and passes freeze --check once unpacked."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("release", ROOT / "scripts" / "release.py")
    rel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rel)
    folder = rel.protocol_bundle(out=tmp_path)
    fz = rel.freezes()
    assert folder.name == fz[-1]["tag"] and fz[0]["lock_sha256"].startswith("4116d988")
    sums = (folder / "SHA256SUMS.txt").read_text()
    assert "README.md" in sums and f"geoq-{fz[-1]['tag']}.zip" in sums

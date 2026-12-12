"""Unit tests for the replication decision logic: labels, Bonferroni level, attempts, guards, estimators, hashing."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPLICATION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPLICATION))
import _paths  # noqa: E402
import analyze_replication as ar  # noqa: E402
import gate_and_run as gr  # noqa: E402
import hashing  # noqa: E402
import package_compat as pc  # noqa: E402
import simulate as sim  # noqa: E402

from landauergap.regression import residualise  # noqa: E402
from landauergap.statistics import partial_correlation  # noqa: E402

SUP, REF, INC, NID, INV = ar.SUP, ar.REF, ar.INC, ar.NID, ar.INV


def cfg_of(name: str) -> dict:
    return yaml.safe_load((pc.EXPERIMENT_ROOT / name).read_text(encoding="utf-8"))


# --- H2 label truth table (order of precedence INV, NID, SUP, REF, INC) -------------------------------------------

@pytest.mark.parametrize("args, expected", [
    ((False, True, True, 1.0, 0.0, -0.1, 0.1), INV),          # invalid session
    ((True, False, True, 1.0, 0.0, -0.1, 0.1), INV),          # energy not measured
    ((False, True, False, 1.0, 0.0, -0.1, 0.1), INV),         # INV takes precedence over NID
    ((True, True, False, 1.0, 0.0, -0.1, 0.1), NID),          # missing cell
    ((True, True, True, 150.0, 0.0, -0.1, 0.1), NID),         # VIF above 100
    ((True, True, True, 100.0, 0.0, -0.1, 0.1), SUP),         # VIF exactly 100 is allowed
    ((True, True, True, 1.0, float("nan"), -0.1, 0.1), NID),  # non-finite r
    ((True, True, True, 1.0, 0.0, -0.1, float("inf")), NID),  # non-finite interval end
    ((True, True, True, 1.0, 0.0, -0.19, 0.19), SUP),
    ((True, True, True, 1.0, 0.0, -0.2, 0.1), INC),           # margin is open: -0.2 is not inside
    ((True, True, True, 1.0, 0.6, 0.45, 0.7), REF),
    ((True, True, True, 1.0, 0.5, 0.21, 0.7), REF),           # |r| = 0.5 counts
    ((True, True, True, 1.0, -0.6, -0.7, -0.45), REF),        # negative side
    ((True, True, True, 1.0, 0.49, 0.3, 0.6), INC),           # |r| below 0.5
    ((True, True, True, 1.0, 0.6, 0.2, 0.7), INC),            # lower end not beyond the margin
    ((True, True, True, 1.0, 0.45, -0.32, 0.645), INC),       # the original session
])
def test_h2_label_truth_table(args, expected):
    assert ar.h2_label(*args) == expected


def test_h2_labels_are_exhaustive_and_exclusive_on_a_grid():
    seen = set()
    for r in np.linspace(-0.9, 0.9, 19):
        for lo in np.linspace(-1, 1, 21):
            for hi in np.linspace(-1, 1, 21):
                if lo > hi:
                    continue
                label = ar.h2_label(True, True, True, 1.0, float(r), float(lo), float(hi))
                inside = -0.2 < lo and hi < 0.2
                refuted = (r >= 0.5 and lo > 0.2) or (r <= -0.5 and hi < -0.2)
                assert not (inside and refuted)
                assert label == (SUP if inside else REF if refuted else INC)
                seen.add(label)
    assert seen == {SUP, REF, INC}


@pytest.mark.parametrize("ratios, expected", [
    (None, NID), ({"C1": 150.0, "C6": float("inf")}, SUP), ({"C1": 100.0}, SUP), ({"C1": 99.9, "C2": 1e4}, REF)])
def test_h3_label(ratios, expected):
    assert ar.h3_label(ratios) == expected


@pytest.mark.parametrize("args, expected", [
    ((False, 100, 100, True, True, 0.01, 0.02), INV),
    ((True, 99, 100, True, True, 0.01, 0.02), NID),
    ((True, 100, 100, True, True, float("nan"), 0.02), NID),
    ((True, 100, 100, False, True, 0.01, 0.02), REF),   # reversal fails
    ((True, 100, 100, True, True, -0.02, -0.01), REF),  # C6 costs less
    ((True, 100, 100, True, True, 0.01, 0.02), SUP),
    ((True, 100, 100, True, False, 0.01, 0.02), INC),   # no extra state
    ((True, 100, 100, True, True, -0.01, 0.02), INC),   # interval spans zero
])
def test_h4_label(args, expected):
    assert ar.h4_label(*args) == expected


@pytest.mark.parametrize("valid, lows, highs, expected", [
    (False, {"C1": 14.0}, {"C1": 15.0}, INV),
    (True, {}, {}, NID),
    (True, {"C1": float("-inf")}, {"C1": 15.0}, NID),
    (True, {"C1": 1.0, "C2": 14.0}, {"C1": 2.9, "C2": 15.0}, REF),
    (True, {"C1": 6.0, "C2": 14.0}, {"C1": 7.0, "C2": 15.0}, SUP),
    (True, {"C1": 5.9, "C2": 14.0}, {"C1": 7.0, "C2": 15.0}, INC),
])
def test_h5_label(valid, lows, highs, expected):
    assert ar.h5_label(valid, lows, highs) == expected


def test_h6_label():
    assert ar.h6_label([{"passed": True}] * 8) == SUP
    assert ar.h6_label([{"passed": True}] * 7 + [{"passed": False}]) == REF
    assert ar.h6_label([]) == REF


# --- Bonferroni ------------------------------------------------------------------------------------------------

def test_bonferroni_level_splits_alpha_over_h4_and_h5():
    assert ar.BONFERRONI_LEVEL == pytest.approx(1 - 0.05 / 2)


def test_mean_interval_matches_a_dense_reference_and_widens_with_the_level():
    cfg = {"statistics": {"seed": 20261117, "bootstrap": 4000}}
    v = np.random.default_rng(1).normal(1.0, 0.3, 100)
    m, lo, hi = ar.mean_interval(v, cfg, 0.975)
    idx = np.random.default_rng(20261117).integers(0, v.size, size=(4000, v.size))
    ref_lo, ref_hi = np.quantile(v[idx].mean(axis=1), [0.0125, 0.9875])
    assert (m, lo, hi) == pytest.approx((v.mean(), ref_lo, ref_hi))
    _, lo95, hi95 = ar.mean_interval(v, cfg, 0.95)
    assert lo < lo95 < hi95 < hi


# --- attempts ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("history, expected", [
    ([], "retry"), ([False], "retry"), ([False, False], "retry"), ([False, False, False], "stop_cap"),
    ([True], "stop_valid"), ([False, True], "stop_valid"), ([False, False, True], "stop_valid")])
def test_next_action(history, expected):
    assert ar.next_action(history, 3) == expected


def test_select_attempt():
    a = lambda k, v, rec=True: {"attempt": k, "valid": v, "has_record": rec}  # noqa: E731
    assert ar.select_attempt([a(1, False), a(2, True), a(3, True)])["selected"] == 2
    assert ar.select_attempt([a(2, True), a(1, True)])["selected"] == 1
    s = ar.select_attempt([a(1, False), a(2, False), a(3, False, rec=False)])
    assert s == {"selected": 2, "valid": False, "reason": s["reason"]}
    assert ar.select_attempt([a(1, False, False)])["selected"] is None
    assert ar.select_attempt([a(4, True)])["selected"] is None, "an attempt beyond the cap never counts"


# --- configuration guard ----------------------------------------------------------------------------------------

def test_replication_config_differs_from_the_original_only_where_allowed():
    orig, rep = cfg_of("config.yaml"), cfg_of("replication/config.replication.yaml")
    assert gr.config_diff(orig, rep) == ["ablations.blocks", "blocks", "configurations"]
    assert gr.config_guard(orig, rep) == []
    assert rep["blocks"] == 100 and rep["ablations"]["blocks"] == 0
    assert rep["configurations"] == pc.TWELVE_CONFIGURATIONS
    small = cfg_of("replication/config.small.replication.yaml")
    assert small == pc.twelve_configuration_config(cfg_of("config.small.yaml"))


@pytest.mark.parametrize("path, value", [(("statistics", "bootstrap"), 2000), (("stability", "max_reference_cv"), 0.2),
                                         (("ablations", "blocks"), 2), (("measurement", "window_seconds"), 3)])
def test_config_guard_flags_other_changes(path, value):
    orig, rep = cfg_of("config.yaml"), cfg_of("replication/config.replication.yaml")
    bad = copy.deepcopy(rep)
    bad[path[0]][path[1]] = value
    assert gr.config_guard(orig, bad)


def test_config_guard_flags_a_changed_configuration():
    orig, rep = cfg_of("config.yaml"), cfg_of("replication/config.replication.yaml")
    bad = copy.deepcopy(rep)
    bad["configurations"][9]["lr"] = 0.02
    assert any("C1 to C12" in p for p in gr.config_guard(orig, bad))


# --- estimators against dense references --------------------------------------------------------------------------

def _design_data(seed=0, k=8, blocks=30):
    rng = np.random.default_rng(seed)
    G = np.repeat([f"C{i}" for i in range(1, k + 1)], blocks)
    BL = np.tile(np.arange(blocks), k)
    B = np.repeat(rng.uniform(1, 5, k), blocks)
    F = np.repeat(rng.uniform(1, 5, k), blocks)
    T = B * 0.3 + rng.normal(0, 0.1, G.size)
    N = np.repeat(rng.uniform(0, 3, k), blocks) + rng.normal(0, 0.2, G.size)
    E = 2 * T + 0.3 * N + rng.normal(0, 0.2, G.size)
    return {"E": E, "N": N, "B": B, "F": F, "T": T, "groups": G, "blocks": BL}


def test_partial_correlation_matches_the_precision_matrix_formula():
    a = _design_data()
    X = np.column_stack([a["E"], a["N"], a["B"], a["F"], a["T"]])
    P = np.linalg.inv(np.cov(X, rowvar=False))
    ref = -P[0, 1] / math.sqrt(P[0, 0] * P[1, 1])
    assert partial_correlation(a["E"], a["N"], [a["B"], a["F"], a["T"]]) == pytest.approx(ref, abs=1e-10)


def test_diagnostics_match_explicit_decompositions():
    a = _design_data(seed=3)
    cfg = {"statistics": {"seed": 20261117, "bootstrap": 50, "equivalence_margin": 0.2, "refute_r": 0.5}}
    d = ar.h2_diagnostics(a, cfg, True, True, INC)
    rE = residualise(a["E"], [a["B"], a["F"], a["T"]])
    rN = residualise(a["N"], [a["B"], a["F"], a["T"]])
    ids = sorted(set(a["groups"]))
    between = lambda x: sum(((x[a["groups"] == c] - 0).mean() ** 2) * (a["groups"] == c).sum() for c in ids)  # noqa: E731
    assert d["between_share_ss_N"] == pytest.approx(between(rN) / (rN ** 2).sum())
    assert d["between_share_ss_E"] == pytest.approx(between(rE) / (rE ** 2).sum())
    # within-configuration demeaning (Frisch-Waugh) gives the fixed-effects partial correlation
    dm = lambda x: x - np.array([x[a["groups"] == g].mean() for g in a["groups"]])  # noqa: E731
    eE, eN, eT = dm(a["E"]), dm(a["N"]), dm(a["T"])
    beta = lambda y: (y @ eT) / (eT @ eT)  # noqa: E731
    uE, uN = eE - beta(eE) * eT, eN - beta(eN) * eT
    assert d["fixed_effects_partial_r"] == pytest.approx(uE @ uN / math.sqrt((uE @ uE) * (uN @ uN)))
    assert d["configuration_means_residual_df"] == len(ids) - 4
    assert set(d["leave_one_configuration_out"]) == set(ids)


# --- validity, simulated end to end -----------------------------------------------------------------------------

def test_block_gate_threshold_is_80_percent():
    def rows(b, foreign):
        r = [{"phase": "confirmatory", "block": b, "configuration": "reference", "energy_total_j": e, "calls": 10,
              "wall_s": 1.0, "foreign_cores": 0.1} for e in (10.0, 10.1, 9.9)]
        r.append({"phase": "confirmatory", "block": b, "configuration": "C1", "energy_total_j": 1.0, "calls": 1,
                  "wall_s": 1.0, "foreign_cores": foreign})
        return r
    ok = [x for b in range(8) for x in rows(b, 0.5)]
    assert ar.block_gate(ok + [x for b in (8, 9) for x in rows(b, 2.5)], 10)["passed"]        # 8 of 10
    assert not ar.block_gate(ok[:-4] + [x for b in (7, 8, 9) for x in rows(b, 2.5)], 10)["passed"]  # 7 of 10


def _small_attempt(tmp_path, scenario, name="attempt-1"):
    cfg = cfg_of("replication/config.small.replication.yaml")
    sim.write_session(tmp_path / name, cfg, scenario)
    return cfg, tmp_path / name


def test_simulated_small_session_is_valid_and_h5_matches_the_hand_formula(tmp_path):
    cfg, folder = _small_attempt(tmp_path, sim.Scenario("t", "", {}, seed=99))
    v = ar.check_validity(folder, cfg)
    assert v["valid"], v["reasons"]
    att = ar.load_attempt(folder)
    h5 = ar.h5_bonferroni(att, cfg, True)
    t = cfg["temperature"]
    for c, d in h5["configurations"].items():
        e_lo = d["energy_j"][1]
        n_hi = d["erasure_bits"][2]
        ref = math.log10(e_lo / (n_hi * ar.K_B * (t["kelvin"] + t["uncertainty_k"]) * math.log(2)))
        assert d["log10_gap_low"] == pytest.approx(ref)
    assert "C6" not in h5["configurations"], "C6 has N = 0 and is excluded from H5"


def test_missing_accounting_or_windows_makes_an_attempt_invalid(tmp_path):
    cfg, folder = _small_attempt(tmp_path, sim.Scenario("t", "", {}, seed=98))
    next((folder / "accounting").glob("C4_*_seed1.json")).unlink()
    v = ar.check_validity(folder, cfg)
    assert not v["valid"] and v["integrity"]["missing_accounting"] == ["C4/seed 1"]
    assert ar.h3(ar.load_attempt(folder), cfg, ar.SECONDARY_IDS)["label"] == NID


def test_attempt_without_record_is_invalid(tmp_path):
    (tmp_path / "attempt-1").mkdir()
    v = ar.check_validity(tmp_path / "attempt-1", cfg_of("replication/config.small.replication.yaml"))
    assert not v["valid"] and not v["has_record"]


# --- gate wrapper with injected fakes ---------------------------------------------------------------------------

def test_wait_for_quiet_waits_for_browsers_and_load():
    state = {"t": 0.0, "calls": 0}
    loads = iter([50.0, 10.0, 10.0])
    browsers = iter([["msedge.exe"], ["msedge.exe"], []])
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        state["t"] += s

    res = gr.wait_for_quiet(load=lambda w: next(loads), browsers=lambda: next(browsers), sleep=sleep,
                            clock=lambda: state["t"])
    assert res["load_percent_at_start"] == 10.0 and sleeps == [20, 20, 120.0]
    with pytest.raises(RuntimeError):
        gr.wait_for_quiet(max_wait_s=30, load=lambda w: 99.0, browsers=lambda: [], sleep=sleep, clock=lambda: state["t"])


def _fake_loop(tmp_path, validity, verify=lambda p: [], layout="public", out="out"):
    cfg_path = pc.EXPERIMENT_ROOT / "replication" / "config.small.replication.yaml"
    cfg = ar.load_config(cfg_path)
    made = []

    def attempt(k, path, root):
        sc = sim.Scenario(f"a{k}", "", {}, seed=k, foreign_fail_blocks=0 if validity[k - 1] else 2)
        sim.write_session(Path(root) / f"attempt-{k}", cfg, sc)
        made.append(k)
        return {"attempt": k, "folder": f"attempt-{k}", "exit_code": 0}

    hist = gr.run_loop(cfg_path, tmp_path / out if isinstance(out, str) else out, 3,
                       quiet=lambda: {"waited_seconds": 0}, attempt=attempt, tests=lambda: 0, verify=verify,
                       original_path="config.small.yaml", layout=layout)
    return hist, made


def test_run_loop_stops_at_the_first_valid_attempt(tmp_path):
    hist, made = _fake_loop(tmp_path, [False, True, True])
    assert made == [1, 2] and [h["valid"] for h in hist] == [False, True]
    assert json.loads((tmp_path / "out" / "attempts.json").read_text())[1]["valid"] is True


def test_run_loop_stops_after_three_refused_attempts(tmp_path):
    hist, made = _fake_loop(tmp_path, [False, False, False])
    assert made == [1, 2, 3] and not any(h["valid"] for h in hist)


def test_run_loop_refuses_to_start_on_a_digest_mismatch(tmp_path):
    with pytest.raises(SystemExit):
        _fake_loop(tmp_path, [True], verify=lambda p: ["file config.yaml: expected x, found y"])
    assert not (tmp_path / "out" / "attempt-1").exists()


@pytest.mark.parametrize("layout", ["monorepo", "unknown"])
def test_run_loop_refuses_outside_the_public_repository(tmp_path, layout):
    with pytest.raises(SystemExit, match="run from the public repository " + _paths.PUBLIC_REPOSITORY_URL):
        _fake_loop(tmp_path, [True], layout=layout)
    assert not (tmp_path / "out").exists()
    assert hashing.layout_refusal("public") is None


@pytest.mark.parametrize("folder", ["", "cpu-session-1", "cpu-session-1/replication", "attempt-1-sensor-refused"])
def test_run_loop_never_writes_into_the_original_results(tmp_path, folder):
    out = pc.EXPERIMENT_ROOT / "results" / folder
    assert _paths.writes_original_results(out)
    with pytest.raises(SystemExit, match="original session folder"):
        _fake_loop(tmp_path, [True], out=out)
    assert not _paths.writes_original_results(pc.EXPERIMENT_ROOT / "results" / "replication")


def _make_tree(root: Path, files: list[str]) -> Path:
    for rel in files:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("x\n", encoding="utf-8")
    return root


def test_layout_detection_on_synthetic_trees(tmp_path):
    public = _make_tree(tmp_path / "pub" / "repo", ["shared/energy_ledger.py", "src/jouleledger/__init__.py",
                                                     "src/landauergap/__init__.py"])
    assert _paths.detect_layout(public) == "public"
    assert _paths.layout_roots(public, "public") == (public, public / "src")
    mono = tmp_path / "mono"
    _make_tree(mono, ["shared/energy_ledger.py", f"experiments/{_paths.INSTRUMENT_STUDY_DIR}/src/jouleledger/__init__.py",
                      "experiments/study/src/landauergap/__init__.py"])
    study = mono / "experiments" / "study"
    assert _paths.detect_layout(study) == "monorepo"
    assert _paths.layout_roots(study, "monorepo") == (mono, mono / "experiments" / _paths.INSTRUMENT_STUDY_DIR / "src")
    assert _paths.detect_layout(_make_tree(tmp_path / "other" / "a" / "b", ["src/landauergap/__init__.py"])) == "unknown"


def test_this_layout_is_recognised_and_its_paths_exist():
    assert _paths.LAYOUT in ("public", "monorepo")
    assert (_paths.REPO_ROOT / "shared" / "energy_ledger.py").is_file()
    assert (_paths.INSTRUMENT_SRC / "jouleledger").is_dir()
    assert set(hashing.DIGEST_PATHS) == set(hashing.EXPECTED_DIGESTS)
    assert all(p.exists() for p in hashing.DIGEST_PATHS.values())


# --- hashing recipe ---------------------------------------------------------------------------------------------

def test_tree_digest_follows_the_recipe(tmp_path):
    (tmp_path / "b").mkdir()
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "a.py").write_bytes(b"x = 1\n")
    (tmp_path / "b" / "c.txt").write_bytes(b"hello")
    (tmp_path / "__pycache__" / "a.pyc").write_bytes(b"junk")
    h = hashlib.sha256()
    for rel, data in (("a.py", b"x = 1\n"), ("b/c.txt", b"hello")):
        h.update(rel.encode() + b"\0" + data + b"\0")
    assert hashing.tree_sha256(tmp_path) == (h.hexdigest(), 2)


def test_digests_do_not_depend_on_line_endings_and_binary_files_are_untouched(tmp_path):
    binary = b"\x89PNG\0\r\n\x1a\n\0\r\nend"
    texts = {"a.py": b"x = 1\r\ny = 2\n", "b/c.yaml": b"k: v\nm: n\r\n", "d.txt": b"no newline"}

    def build(name: str, convert) -> Path:
        root = tmp_path / name
        for rel, data in texts.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_bytes(convert(data))
        (root / "img.bin").write_bytes(binary)
        return root

    to_lf = lambda b: b.replace(b"\r\n", b"\n")  # noqa: E731
    to_crlf = lambda b: to_lf(b).replace(b"\n", b"\r\n")  # noqa: E731
    roots = [build("as_is", lambda b: b), build("crlf", to_crlf), build("lf", to_lf)]
    trees = {hashing.tree_sha256(r) for r in roots}
    assert len(trees) == 1 and next(iter(trees))[1] == 4
    for rel in texts:
        assert len({hashing.file_sha256(r / rel) for r in roots}) == 1
    for r in roots:
        assert hashing.normalised_bytes(r / "img.bin") == binary
        assert hashing.file_sha256(r / "img.bin") == hashlib.sha256(binary).hexdigest()


def test_pinned_code_digests_of_this_layout_hold():
    expected = hashing.ORIGINAL_DIGESTS if _paths.LAYOUT == "monorepo" else hashing.PUBLIC_DIGESTS
    assert hashing.EXPECTED_DIGESTS is expected
    assert hashing.verify_code() == []
    d = hashing.collect()["code"]
    assert d["config.yaml"] == "ab4f7b71524c5bf114a48b2a24bea4d811f5430bc03d6736bf0d662583d9cef2"
    assert d["config.small.yaml"] == "3ffa4136a72ab5a3ec36dd3501343a10db410400634ad0e3e37fafdd6600e97a"
    if _paths.LAYOUT == "monorepo":
        assert d["src/"]["sha256"] == "1a5e66263667388ebb064c05f694a8e5a7bd4c00260a71297d2cfbe08d6dd419"
        assert d["jouleledger src/"]["sha256"] == "b9ad531b7f49bab8b4cb4a9c7c2beedcfe7f022c8e0f8d9913c120930c40a888"
    else:
        assert d["src/landauergap/"]["sha256"] == hashing.PUBLIC_DIGESTS["src/landauergap/"]
        assert d["src/jouleledger/"]["sha256"] == hashing.PUBLIC_DIGESTS["src/jouleledger/"]


def test_public_and_original_digests_differ_only_where_the_layouts_differ():
    same = ("config.yaml", "config.small.yaml", "requirements.txt")
    assert all(hashing.PUBLIC_DIGESTS[k] == hashing.ORIGINAL_DIGESTS[k] for k in same)
    assert hashing.PUBLIC_DIGESTS["shared/energy_ledger.py"] != hashing.ORIGINAL_DIGESTS["shared/energy_ledger.py"]
    assert len(hashing.PUBLIC_DIGESTS) == len(hashing.ORIGINAL_DIGESTS) == 7


def test_a_changed_code_digest_is_reported():
    bad = hashing.verify_code({"config.yaml": "0" * 64}, {"config.yaml": pc.EXPERIMENT_ROOT / "config.yaml"})
    assert len(bad) == 1 and bad[0].startswith("code config.yaml")

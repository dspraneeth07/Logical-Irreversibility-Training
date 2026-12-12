"""Gate wrapper for the GAI-002 replication session (preregistration Sections 7.1 and 7.2).

The wrapper runs only from the root of the public repository
https://github.com/dspraneeth07/Logical-Irreversibility-Training; in any other layout it refuses before any attempt
("run from the public repository"). It never writes into ``results/`` itself or into an original session folder.
Before every attempt: the digests of the original code must match the values pinned in ``hashing.py`` and the
digests of the replication code must match ``replication/frozen_digests.json`` (written once at freezing by
``hashing.py --write``); the replication configuration may differ from the original ``config.yaml`` only in
``blocks``, ``configurations`` and ``ablations.blocks``; before attempt 1 the package tests and the replication tests
must pass. Then the quiet-machine gate (no Chrome, Edge or Firefox process, system CPU below 15% over 10 s, then a
120 s cooldown), then ``python -m landauergap.cli session`` into ``attempt-k``. After each attempt the four validity
conditions are checked from its records (``analyze_replication.check_validity``). The loop stops at the first valid
attempt or after three attempts, and writes ``attempts.json`` after each one.

    python replication/gate_and_run.py --config replication/config.replication.yaml --out results/replication
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _paths  # noqa: E402
import analyze_replication as ar  # noqa: E402
import hashing  # noqa: E402
import package_compat as pc  # noqa: E402

BROWSERS = ("chrome.exe", "msedge.exe", "firefox.exe")
ALLOWED_CONFIG_CHANGES = frozenset({"blocks", "configurations", "ablations.blocks"})


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def browser_processes() -> list[str]:
    import psutil

    return sorted({p.info["name"] for p in psutil.process_iter(["name"]) if (p.info["name"] or "").lower() in BROWSERS})


def system_load(window_s: float) -> float:
    import psutil

    return float(psutil.cpu_percent(interval=window_s))


def wait_for_quiet(cpu_percent: float = 15.0, window_s: float = 10.0, cooldown_s: float = 120.0,
                   max_wait_s: float = 43200.0, load: Callable[[float], float] = system_load,
                   browsers: Callable[[], list[str]] = browser_processes, sleep: Callable[[float], None] = time.sleep,
                   clock: Callable[[], float] = time.time) -> dict[str, Any]:
    """As in GAI-007: wait until no browser runs and system CPU use stays below ``cpu_percent`` over ``window_s``,
    then sleep ``cooldown_s``. Returns the wait time and the load at start; raises after ``max_wait_s``."""
    t0 = clock()
    log = []
    while clock() - t0 < max_wait_s:
        open_browsers = browsers()
        level = load(window_s)
        log.append({"utc": now_utc(), "load_percent": level, "browsers": open_browsers})
        if level < cpu_percent and not open_browsers:
            sleep(cooldown_s)
            return {"waited_seconds": clock() - t0, "load_percent_at_start": level, "cooldown_seconds": cooldown_s,
                    "checks": log[-50:]}
        print(f"waiting for a quiet machine: browsers={open_browsers} load={level:.0f}%", flush=True)
        sleep(20)
    raise RuntimeError("the machine did not become quiet")


def _flatten(d: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(d, dict):
        out: dict[str, Any] = {}
        for k, v in d.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict):
                out.update(_flatten(v, key))
            else:
                out[key] = v
        return out
    return {prefix: d}


def config_diff(original: dict[str, Any], replication: dict[str, Any]) -> list[str]:
    """Dotted keys whose values differ between two configurations (added and removed keys included)."""
    a, b = _flatten(original), _flatten(replication)
    return sorted(k for k in set(a) | set(b) if a.get(k, object()) != b.get(k, object()))


def config_guard(original: dict[str, Any], replication: dict[str, Any]) -> list[str]:
    """Problems with the replication configuration: changes outside the allowed keys, a configuration list that is
    not C1 to C12 of the preregistration, or ablation blocks other than zero. Empty list: the guard passes."""
    problems = [f"changed key not allowed: {k}" for k in config_diff(original, replication) if k not in ALLOWED_CONFIG_CHANGES]
    if replication.get("configurations") != pc.TWELVE_CONFIGURATIONS:
        problems.append("configurations differ from C1 to C12 of the preregistration")
    if replication.get("ablations", {}).get("blocks") != 0:
        problems.append("ablations.blocks is not 0")
    return problems


def run_tests() -> int:
    """The package tests and the replication tests, with pytest; returns its exit code."""
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests", "replication/tests"]
    return subprocess.run(cmd, cwd=pc.EXPERIMENT_ROOT, env=pc.package_env()).returncode


def run_attempt(k: int, config_path: Path, out_root: Path) -> dict[str, Any]:
    """Run the package ``session`` command into ``out_root/attempt-k``; console output goes to ``console.txt``."""
    folder = Path(out_root) / f"attempt-{k}"
    folder.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "landauergap.cli", "session", "--config", str(Path(config_path).resolve()),
           "--out", str(folder.resolve())]
    start = now_utc()
    with (folder / "console.txt").open("w", encoding="utf-8") as fh:
        code = subprocess.run(cmd, cwd=pc.EXPERIMENT_ROOT / "src", env=pc.package_env(), stdout=fh,
                              stderr=subprocess.STDOUT).returncode
    return {"attempt": k, "folder": folder.name, "start_utc": start, "end_utc": now_utc(), "exit_code": code}


def run_loop(cfg_path: Path, out_root: Path, max_attempts: int = ar.MAX_ATTEMPTS, digests: Path = hashing.MANIFEST,
             quiet: Callable[[], dict[str, Any]] = wait_for_quiet, attempt: Callable[..., dict[str, Any]] = run_attempt,
             tests: Callable[[], int] = run_tests, verify: Callable[[Path], list[str]] = hashing.verify,
             original_path: str | Path = "config.yaml", layout: str | None = None) -> list[dict[str, Any]]:
    """The attempt loop. Pre-attempt gates raise ``SystemExit`` with a message; they never count as an attempt.
    ``original_path`` is the configuration the guard compares against (the original ``config.yaml``). ``layout``
    defaults to the detected layout; outside the public repository the loop refuses before any attempt."""
    refusal = hashing.layout_refusal(_paths.LAYOUT if layout is None else layout)
    if refusal:
        raise SystemExit(f"launch refused: {refusal}")
    out_root = Path(out_root)
    if _paths.writes_original_results(out_root):
        raise SystemExit(f"launch refused: {out_root} is results/ itself or an original session folder")
    cfg = ar.load_config(cfg_path)
    original = ar.load_config(original_path)
    out_root.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    while ar.next_action([h["valid"] for h in history], max_attempts) == "retry":
        k = len(history) + 1
        mismatches = verify(digests)
        if mismatches:
            raise SystemExit("digest check failed:\n" + "\n".join(mismatches))
        guard = config_guard(original, cfg)
        if guard:
            raise SystemExit("configuration guard failed:\n" + "\n".join(guard))
        if k == 1 and tests() != 0:
            raise SystemExit("tests failed before attempt 1")
        gate = quiet()
        entry = attempt(k, cfg_path, out_root)
        validity = ar.check_validity(out_root / entry["folder"], cfg)
        entry.update({"gate": gate, "valid": validity["valid"], "has_record": validity["has_record"],
                      "reasons": validity["reasons"]})
        history.append(entry)
        (out_root / "attempts.json").write_text(json.dumps(ar._clean(history), indent=2) + "\n", encoding="utf-8",
                                                newline="\n")
        print(f"attempt {k}: valid={entry['valid']} {entry['reasons']}", flush=True)
    return history


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GAI-002 replication: gates, then up to three session attempts")
    ap.add_argument("--config", default="replication/config.replication.yaml")
    ap.add_argument("--out", default="results/replication")
    ap.add_argument("--max-attempts", type=int, default=ar.MAX_ATTEMPTS)
    args = ap.parse_args(list(argv) if argv is not None else None)
    if args.max_attempts > ar.MAX_ATTEMPTS:
        raise SystemExit(f"at most {ar.MAX_ATTEMPTS} attempts are preregistered")
    out = Path(args.out)
    if not out.is_absolute():
        out = pc.EXPERIMENT_ROOT / out
    history = run_loop(Path(args.config) if Path(args.config).is_absolute() else pc.EXPERIMENT_ROOT / args.config,
                       out, args.max_attempts)
    return 0 if any(h["valid"] for h in history) else 1


if __name__ == "__main__":
    sys.exit(main())

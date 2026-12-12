"""The preregistration's hashing recipe (Section 11) and the digest check run by the gate wrapper.

Every file's bytes are first normalised: if the first 8,000 bytes contain no NUL byte the file is text and every
CR LF is replaced by LF; otherwise the bytes are used unchanged. This matches the original package's own freeze
check, so digests verify identically on every platform and checkout. A file digest is SHA-256 of the normalised
bytes. A tree digest lists every file below a folder, recursively, leaving out any path with a component in the
exclusion set; sorts the POSIX relative paths by Python string order; then feeds one SHA-256 object, for each path
in that order, the UTF-8 bytes of the path, one zero byte, the file's normalised bytes and one zero byte. The hex
digest is reported.

Two groups of digests are checked before every attempt:

* the original code that the replication runs unchanged (configurations, requirements, shared modules and the
  source trees of ``landauergap`` and ``jouleledger``), pinned below. The replication runs from the public
  repository (``_paths.PUBLIC_REPOSITORY_URL``); there these are the ``PUBLIC_DIGESTS``. In the author's working
  copy (``monorepo`` layout) the same code checks the ``ORIGINAL_DIGESTS`` of the original study's working copy, so
  the tests and the dry run still verify that copy, but ``layout_refusal`` makes the gate wrapper refuse a real
  attempt there;
* the replication code itself, recorded in ``replication/frozen_digests.json`` (identical in both layouts).

    python replication/hashing.py            print every digest of this layout as JSON
    python replication/hashing.py --write    also write replication/frozen_digests.json (done once, at freezing)
    python replication/hashing.py --verify   check every digest of this layout; exit 1 on mismatch
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import (EXPERIMENT_ROOT, INSTRUMENT_SRC, LAYOUT, PUBLIC_REPOSITORY_URL, REPLICATION_ROOT,  # noqa: E402
                    REPO_ROOT)

SRC_EXCLUDED = frozenset({"__pycache__"})
# The replication tree digest also leaves out caches, the temporary smoke folder and the digest manifest itself.
REPLICATION_EXCLUDED = frozenset({"__pycache__", ".pytest_cache", "_smoke"})
MANIFEST_NAME = "frozen_digests.json"
MANIFEST = REPLICATION_ROOT / MANIFEST_NAME

# The original code as it stands in the public repository (preregistration, Section 11). Keys ending in "/" are
# tree digests over the folder; the others are file digests. Paths are relative to the repository root.
PUBLIC_DIGESTS: dict[str, str] = {
    "config.yaml": "ab4f7b71524c5bf114a48b2a24bea4d811f5430bc03d6736bf0d662583d9cef2",
    "config.small.yaml": "3ffa4136a72ab5a3ec36dd3501343a10db410400634ad0e3e37fafdd6600e97a",
    "requirements.txt": "a6255722c51109b61a249b7b5475a5ae2297d9922aa6c0891c107aa30baf7242",
    "shared/energy_ledger.py": "827456da8ff2c3b67366c5ec341d8700787ffa3776285cf0d9e59d47c5747769",
    "shared/erasure_counter.py": "1818116bff50507e3b74488d4f7ec4b39db3d526ac10cdf98ef923778f030d97",
    "src/landauergap/": "d61e73ec9eaed8f4a1a579ac5bd10510cbf7533331dfe805cc3fc492ad2c633d",
    "src/jouleledger/": "5cdf37550e3682ab0294c91d490078d96a07ae0682a18c40b7ef115b31c6aa34",
}
PUBLIC_PATHS: dict[str, Path] = {
    "config.yaml": EXPERIMENT_ROOT / "config.yaml",
    "config.small.yaml": EXPERIMENT_ROOT / "config.small.yaml",
    "requirements.txt": EXPERIMENT_ROOT / "requirements.txt",
    "shared/energy_ledger.py": EXPERIMENT_ROOT / "shared" / "energy_ledger.py",
    "shared/erasure_counter.py": EXPERIMENT_ROOT / "shared" / "erasure_counter.py",
    "src/landauergap/": EXPERIMENT_ROOT / "src" / "landauergap",
    "src/jouleledger/": EXPERIMENT_ROOT / "src" / "jouleledger",
}

# The same code in the original study's working copy (the author's monorepo), computed 2026-12-12: "src/" is the
# experiment's src folder and "jouleledger src/" the instrument study's src folder. Checked only in that layout,
# where no real attempt may be launched.
ORIGINAL_DIGESTS: dict[str, str] = {
    "config.yaml": "ab4f7b71524c5bf114a48b2a24bea4d811f5430bc03d6736bf0d662583d9cef2",
    "config.small.yaml": "3ffa4136a72ab5a3ec36dd3501343a10db410400634ad0e3e37fafdd6600e97a",
    "requirements.txt": "a6255722c51109b61a249b7b5475a5ae2297d9922aa6c0891c107aa30baf7242",
    "shared/energy_ledger.py": "f73d2b2e6521bc24ef8f9b66101f7ce7e5bd3a2f75af699ac5ccf089780a1827",
    "shared/erasure_counter.py": "498b7572e2944dd41e2c1ce2386df47aa9bebd35eec2568cab6369d212e6c251",
    "src/": "1a5e66263667388ebb064c05f694a8e5a7bd4c00260a71297d2cfbe08d6dd419",
    "jouleledger src/": "b9ad531b7f49bab8b4cb4a9c7c2beedcfe7f022c8e0f8d9913c120930c40a888",
}
ORIGINAL_PATHS: dict[str, Path] = {
    "config.yaml": EXPERIMENT_ROOT / "config.yaml",
    "config.small.yaml": EXPERIMENT_ROOT / "config.small.yaml",
    "requirements.txt": EXPERIMENT_ROOT / "requirements.txt",
    "shared/energy_ledger.py": REPO_ROOT / "shared" / "energy_ledger.py",
    "shared/erasure_counter.py": REPO_ROOT / "shared" / "erasure_counter.py",
    "src/": EXPERIMENT_ROOT / "src",
    "jouleledger src/": INSTRUMENT_SRC,
}

# The expectations and paths of the layout this code runs in.
EXPECTED_DIGESTS, DIGEST_PATHS = ((ORIGINAL_DIGESTS, ORIGINAL_PATHS) if LAYOUT == "monorepo"
                                  else (PUBLIC_DIGESTS, PUBLIC_PATHS))

# Replication files whose digests the manifest records (POSIX paths relative to the experiment folder).
REPLICATION_FILES: dict[str, Path] = {
    "replication/config.replication.yaml": REPLICATION_ROOT / "config.replication.yaml",
    "replication/config.small.replication.yaml": REPLICATION_ROOT / "config.small.replication.yaml",
    "replication/requirements-replication.txt": REPLICATION_ROOT / "requirements-replication.txt",
    "replication/_paths.py": REPLICATION_ROOT / "_paths.py",
    "replication/package_compat.py": REPLICATION_ROOT / "package_compat.py",
    "replication/hashing.py": REPLICATION_ROOT / "hashing.py",
    "replication/gate_and_run.py": REPLICATION_ROOT / "gate_and_run.py",
    "replication/analyze_replication.py": REPLICATION_ROOT / "analyze_replication.py",
    "replication/simulate.py": REPLICATION_ROOT / "simulate.py",
    "replication/dryrun.py": REPLICATION_ROOT / "dryrun.py",
    "replication/smoke_package_compat.py": REPLICATION_ROOT / "smoke_package_compat.py",
    "replication/dryrun/dryrun_report.json": REPLICATION_ROOT / "dryrun" / "dryrun_report.json",
}


def layout_refusal(layout: str = LAYOUT) -> str | None:
    """None in the public repository; otherwise the reason a real attempt is refused."""
    if layout == "public":
        return None
    return (f"layout '{layout}': run from the public repository {PUBLIC_REPOSITORY_URL} "
            "(a real attempt is launched only from its root)")


TEXT_SNIFF_BYTES = 8000


def normalised_bytes(path: Path) -> bytes:
    """A file's bytes for hashing: CR LF replaced by LF in text files (no NUL in the first 8,000 bytes)."""
    data = Path(path).read_bytes()
    if b"\0" in data[:TEXT_SNIFF_BYTES]:
        return data
    return data.replace(b"\r\n", b"\n")


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's normalised bytes."""
    return hashlib.sha256(normalised_bytes(path)).hexdigest()


def tree_files(root: Path, excluded: frozenset[str] = SRC_EXCLUDED, skip_files: frozenset[str] = frozenset()) -> list[str]:
    """Sorted POSIX relative paths of the files the tree digest covers."""
    root = Path(root)
    out = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in excluded for part in rel.parts) or rel.as_posix() in skip_files:
            continue
        out.append(rel.as_posix())
    return sorted(out)


def tree_sha256(root: Path, excluded: frozenset[str] = SRC_EXCLUDED, skip_files: frozenset[str] = frozenset()) -> tuple[str, int]:
    """Tree digest by the recipe above, and the number of files it covers."""
    h = hashlib.sha256()
    files = tree_files(root, excluded, skip_files)
    for rel in files:
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(normalised_bytes(Path(root) / rel))
        h.update(b"\0")
    return h.hexdigest(), len(files)


def digest_of(path: Path) -> str:
    """File digest of a file, tree digest of a folder (source-tree exclusions)."""
    path = Path(path)
    return tree_sha256(path)[0] if path.is_dir() else file_sha256(path)


def code_digests(paths: dict[str, Path] | None = None) -> dict[str, str | None]:
    """The digests of the original code in this layout; None for a missing path."""
    paths = DIGEST_PATHS if paths is None else paths
    return {k: (digest_of(p) if p.exists() else None) for k, p in paths.items()}


def verify_code(expected: dict[str, str] | None = None, paths: dict[str, Path] | None = None) -> list[str]:
    """Mismatches between the original code on disk and the pinned digests of this layout (empty list = pass)."""
    expected = EXPECTED_DIGESTS if expected is None else expected
    now = code_digests(DIGEST_PATHS if paths is None else paths)
    return [f"code {k}: expected {v}, found {now.get(k)}" for k, v in expected.items() if now.get(k) != v]


def collect() -> dict[str, object]:
    """Every digest of this layout: the original code, the replication files and the replication tree."""
    code = {}
    for k, p in DIGEST_PATHS.items():
        if p.is_dir():
            digest, n = tree_sha256(p)
            code[k] = {"sha256": digest, "files": n}
        elif p.exists():
            code[k] = file_sha256(p)
    files = {k: file_sha256(p) for k, p in REPLICATION_FILES.items() if p.exists()}
    digest, n = tree_sha256(REPLICATION_ROOT, REPLICATION_EXCLUDED, frozenset({MANIFEST_NAME}))
    return {"layout": LAYOUT, "code": code, "files": files, "trees": {"replication/": {"sha256": digest, "files": n}}}


def verify(manifest_path: Path = MANIFEST) -> list[str]:
    """Every mismatch: the original code against the pinned digests of this layout, and the replication files and
    tree against a digest manifest. An empty list means every digest matches."""
    problems = verify_code()
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    now = collect()
    for k, v in manifest.get("files", {}).items():
        if now["files"].get(k) != v:
            problems.append(f"file {k}: expected {v}, found {now['files'].get(k)}")
    for k, v in manifest.get("trees", {}).items():
        if now["trees"].get(k, {}).get("sha256") != v["sha256"]:
            problems.append(f"tree {k}: expected {v['sha256']}, found {now['trees'].get(k, {}).get('sha256')}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args(argv)
    if args.verify:
        problems = verify()
        print(f"layout {LAYOUT}: " + ("\n".join(problems) if problems else "all digests match, 0 mismatches"))
        return 1 if problems else 0
    d = collect()
    if args.write:
        manifest = {"files": d["files"], "trees": d["trees"]}
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(d, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

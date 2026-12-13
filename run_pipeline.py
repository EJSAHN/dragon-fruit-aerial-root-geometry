"""Recompute numerical results from the distributed CSV measurements."""
from pathlib import Path
import argparse
import hashlib
import os
import subprocess
import sys

BASE = Path(__file__).resolve().parent


def digest(file: Path) -> str:
    return hashlib.sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check(manifest: str) -> bool:
    records = [ln for ln in (BASE / manifest).read_text(encoding="utf-8").splitlines() if ln.strip()]
    bad = []
    for item in records:
        expected, name = item.split("  ", 1)
        file = BASE / name
        if not file.is_file() or digest(file) != expected:
            bad.append(name)
    print(f"{manifest}  {len(records) - len(bad)}/{len(records)} files match", flush=True)
    if bad:
        print("Inspect these files before interpreting results:", *bad, sep="\n")
    return not bad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", action="store_true", help="Render quantitative panels locally.")
    parser.add_argument("--strict", action="store_true", help="Require reference output hashes as well as numerical invariants.")
    parser.add_argument("--check-only", action="store_true", help="Check input, documentation, and source hashes without analysis.")
    flags = parser.parse_args()
    if not check("SHA256SUMS.txt"):
        raise SystemExit(1)
    if flags.check_only:
        return
    env = dict(os.environ, PYTHONUTF8="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

    def run(name: str):
        subprocess.run([sys.executable, "-B", str(BASE / name)], check=True, cwd=BASE, env=env)

    run("scripts/analysis.py")
    run("tests/test_invariants.py")
    matches = check("reference_csv_sha256.txt")
    if flags.strict and not matches:
        raise SystemExit(2)
    if flags.figures:
        run("scripts/plots.py")
    print("Finished. See results/ for the numerical tables.")


if __name__ == "__main__":
    main()

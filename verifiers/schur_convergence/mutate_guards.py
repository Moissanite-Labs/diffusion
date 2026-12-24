"""Exhaustive guard mutation check for the exact verifier. Standard library only."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PROBE = ROOT / "verify_schur_convergence.py"

MUTANTS = (
    ("M001", "boundary_cmp", "actual != expected", "actual == expected"),
    ("M002", "guard_if_reject", "if actual != expected:", "if False:"),
    ("M003", "guard_except_reject",
     'except OSError as exc:\n        raise Mismatch("schedule I/O") from exc',
     'except OSError as exc:\n        pass'),
)


def run(source):
    proc = subprocess.run([sys.executable, "-I", "-B", "-W", "error", "-"],
                          input=source.encode(), cwd=ROOT, capture_output=True)
    return proc.returncode


def main():
    source = PROBE.read_text()
    if run(source) != 0:
        raise SystemExit("null mutant failed")
    killed = 0
    for name, kind, old, new in MUTANTS:
        if source.count(old) != 1:
            raise SystemExit("mutation anchor not unique: " + name)
        rc = run(source.replace(old, new, 1))
        status = "KILLED" if rc != 0 else "SURVIVED"
        killed += rc != 0
        print(name, kind, status, "returncode", rc)
    print("mutants", killed, "/", len(MUTANTS), "killed")
    if killed != len(MUTANTS):
        raise SystemExit("guard mutation failure")


if __name__ == "__main__":
    main()

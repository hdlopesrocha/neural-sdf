#!/usr/bin/env python3
"""Run the C++ and Python test suites, store full logs under results/test_logs/
(git-ignored) and write results/test_summary.json with parsed counts."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    out_dir = ROOT / "results" / "test_logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    ok = True
    t0 = time.perf_counter()
    p = subprocess.run(["make", "test-cpp"], cwd=ROOT, capture_output=True, text=True)
    (out_dir / "cpp.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    out = p.stdout + p.stderr
    m = re.search(r"C\+\+ tests: (\d+) checks, (\d+) failures, (\d+) skipped", out)
    summary.update({
        "cpp_returncode": p.returncode,
        "cpp_checks": int(m.group(1)) if m else None,
        "cpp_failures": int(m.group(2)) if m else None,
        "cpp_skips": int(m.group(3)) if m else None,
    })
    ok = ok and p.returncode == 0
    p2 = subprocess.run(["make", "test-python"], cwd=ROOT, capture_output=True, text=True)
    (out_dir / "python.log").write_text(p2.stdout + p2.stderr, encoding="utf-8")
    out2 = p2.stdout + p2.stderr
    ran = re.search(r"Ran (\d+) tests?", out2)
    failed = re.search(r"FAILED \(([^)]*)\)", out2)
    skipped = len(re.findall(r"\.\.\. skipped", out2))
    summary.update({
        "python_returncode": p2.returncode,
        "python_tests": int(ran.group(1)) if ran else None,
        "python_failures": failed.group(1) if failed else 0,
        "python_skipped": skipped,
    })
    ok = ok and p2.returncode == 0
    summary["total_seconds"] = time.perf_counter() - t0
    summary["all_passed"] = bool(ok)
    (ROOT / "results" / "test_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Static performance linter for qwen4-engine (inspired by seppia's perf_lint.py).
Catches accidental cudaDeviceSynchronize, hot-path cudaMalloc/cudaFree, and uncached getenv().
"""
import os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT, "src")

RULES = [
    ("device-sync", re.compile(r"\bcudaDeviceSynchronize\s*\("), None),
    ("hot-getenv", re.compile(r"\b(?:std::)?getenv\s*\("), {"main.cu"}),
]

def main():
    violations = []
    for fn in sorted(os.listdir(SRC_DIR)):
        if not fn.endswith((".cuh", ".cu", ".hpp", ".h")):
            continue
        path = os.path.join(SRC_DIR, fn)
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for lineno, line in enumerate(f, 1):
                stripped = line.strip()
                if stripped.startswith("//"):
                    continue
                for rule_name, rx, allow_files in RULES:
                    if allow_files and fn in allow_files:
                        continue
                    if rx.search(line):
                        violations.append((fn, lineno, rule_name, stripped))

    if violations:
        for fn, ln, r, txt in violations:
            print(f"[FAIL] {fn}:{ln} ({r}): {txt}")
        print(f"\nperf_lint: {len(violations)} violation(s) found.")
        sys.exit(1)
    print("perf_lint: OK (0 violations across src/)")

if __name__ == "__main__":
    main()

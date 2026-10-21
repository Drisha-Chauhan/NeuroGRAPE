"""
run_tests.py - Run all tests and the smoke experiment.
Execute with: python run_tests.py
"""
import os
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(str(ROOT))
sys.path.insert(0, str(ROOT))

import pytest

print("=" * 70)
print("NEURO-GRAPE: Running test suite")
print("=" * 70)
# ── Unit tests ────────────────────────────────────────────────────────────
ret = pytest.main([
    "tests/test_preprocess.py",
    "tests/test_group_dro.py",
    "tests/test_model.py",
    "tests/test_evaluate.py",
    "-v", "--tb=short", "--no-header",
])
print(f"\nUnit-test exit code: {ret}")
if ret != 0:
    print("UNIT TESTS FAILED — fix errors before smoke test.")
    sys.exit(ret)

# ── Integration test (synthetic data) ────────────────────────────────────
print("\n" + "=" * 70)
print("Running integration tests (synthetic data, no FIF needed)")
print("=" * 70)
ret2 = pytest.main([
    "tests/test_training.py",
    "-v", "--tb=short", "--no-header",
])
print(f"\nIntegration-test exit code: {ret2}")
if ret2 != 0:
    print("INTEGRATION TESTS FAILED.")
    sys.exit(ret2)

# ── Real-data tests (metadata, no FIF needed) ────────────────────────────
print("\n" + "=" * 70)
print("Running real-data integration tests (no FIF needed)")
print("=" * 70)
ret3 = pytest.main([
    "tests/test_real_data.py",
    "-v", "--tb=short", "--no-header",
])
print(f"\nReal-data test exit code: {ret3}")
if ret3 != 0:
    print("REAL-DATA TESTS FAILED.")
    sys.exit(ret3)

print("\n" + "=" * 70)
print("ALL TESTS PASSED")
print("=" * 70)

"""Run the delivered test suite and write an auditable local verification record."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import io
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "verification" / "tests.json")
    args = parser.parse_args()
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    versions = {}
    for name in ("numpy", "torch", "transformers"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    summary = {"completed_at_utc": datetime.now(timezone.utc).isoformat(),
               "python": sys.version, "executable": sys.executable, "packages": versions,
               "tests": result.testsRun, "passed": result.testsRun - len(result.failures) - len(result.errors) - len(result.skipped),
               "failures": len(result.failures), "errors": len(result.errors),
               "skipped": [{"test": str(test), "reason": reason} for test, reason in result.skipped],
               "successful": result.wasSuccessful()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.output.with_suffix(".log").write_text(stream.getvalue(), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not result.wasSuccessful():
        print(stream.getvalue())
        raise SystemExit(1)


if __name__ == "__main__":
    main()

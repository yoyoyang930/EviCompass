"""Hash this implementation and the exact manuscript sources used to build it."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def main():
    excluded = {"runs", "__pycache__", ".git", ".venv", "verification"}
    files = {}
    for path in sorted(ROOT.rglob("*")):
        relative = path.relative_to(ROOT)
        if path.is_file() and not excluded.intersection(relative.parts) and path.name != "MANIFEST.json":
            files[relative.as_posix()] = {"bytes": path.stat().st_size, "sha256": digest(path)}
    sources = {}
    base = ROOT.parent / "EviCompass_Overleaf_Final"
    for name in ("sec/3_problem_definition.tex", "sec/4_method.tex", "sec/appendix_training.tex",
                 "sec/appendix_experiment_protocol.tex", "sec/appendix_task_requirements.tex"):
        path = base / name
        if path.is_file():
            sources["../EviCompass_Overleaf_Final/" + name] = digest(path)
    result = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "version": "1.0.0",
              "status": "reference implementation; historical benchmark reproduction not claimed",
              "manuscript_sha256": sources, "files": files}
    (ROOT / "MANIFEST.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Hashed {len(files)} project files and {len(sources)} manuscript sources")


if __name__ == "__main__":
    main()

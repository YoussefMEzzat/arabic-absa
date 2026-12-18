"""Build submission.zip: everything needed to read, re-run (LOAD_TRAINED=1) and demo the project.

Left out on purpose: the raw HARD corpus (we ship our 6,000-review sample), weights of non-final runs
(their train_log.json files are kept), smoke-test folders and caches.
    python tools/build_submission.py
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "submission.zip"

FILES = ["README.md", "requirements.txt", "SUBMISSION_CHECKLIST.md", "DECISIONS.md", "PROGRESS.md", "TODO_HUMANS.md",
         "errors.md",
]
TREES = ["notebook", "app", "docs", "tools", "data", "outputs", "models/task_a", "models/task_b", "models/task_c"]
SKIP_PARTS = {"__pycache__", ".ipynb_checkpoints", "hard"}          # data/raw/hard = full HARD corpus


def wanted(path):
    rel = path.relative_to(ROOT)
    if SKIP_PARTS & set(rel.parts) or path.suffix in {".zip", ".rar"}:
        return False
    return path.is_file()


paths = [ROOT / f for f in FILES if (ROOT / f).exists()]
for tree in TREES:
    paths += [p for p in sorted((ROOT / tree).rglob("*")) if wanted(p)]
paths += sorted((ROOT / "models").glob("bilstm_task_*.pt"))
paths += sorted((ROOT / "models" / "runs").glob("*/train_log.json"))

with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
    for p in paths:
        zf.write(p, Path("arabic-absa") / p.relative_to(ROOT))
print(f"{len(paths)} files -> {OUT} ({OUT.stat().st_size / 1e9:.2f} GB)")

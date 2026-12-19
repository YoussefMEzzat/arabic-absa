"""Build submission.zip: everything needed to read, re-run (LOAD_TRAINED=1) and demo the project.

Left out on purpose: the raw HARD corpus (we ship our 6,000-review sample), weights of non-final runs
(their train_log.json files are kept), smoke-test folders and caches.
    python tools/build_submission.py
"""
import subprocess
import sys
import zipfile
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "submission.zip"
REPLAY = ROOT / "submission/Arabic_ABSA_Replay.mp4"

FILES = ["README.md", "requirements.txt", "SUBMISSION_CHECKLIST.md", "DECISIONS.md", "PROGRESS.md", "TODO_HUMANS.md",
         "errors.md",
]
TREES = ["notebook", "app", "docs", "tools", "data", "outputs", "models/task_a", "models/task_b", "models/task_c"]
SKIP_PARTS = {"__pycache__", ".ipynb_checkpoints", "hard", ".kaggle", "kaggle.json", "credentials.json"}


def wanted(path):
    rel = path.relative_to(ROOT)
    if SKIP_PARTS.intersection(s.lower() for s in rel.parts) or path.name.startswith(".env"):
        return False
    if path.is_symlink() or path.suffix.lower() in {".zip", ".rar", ".pem", ".key", ".pyc"}:
        return False
    return path.is_file()


if not REPLAY.is_file() or REPLAY.stat().st_size == 0:
    raise SystemExit(f"Place the captioned demo at {REPLAY} before packaging.")
subprocess.run([sys.executable, str(ROOT / "tools/check_submission.py"), "--require-weights"], check=True)
paths = [ROOT / f for f in FILES]
for tree in TREES:
    paths += [p for p in sorted((ROOT / tree).rglob("*")) if wanted(p)]
paths += sorted((ROOT / "models").glob("bilstm_task_*.pt"))
paths += sorted((ROOT / "models" / "runs").glob("*/train_log.json"))

with NamedTemporaryFile(dir=ROOT, suffix=".zip", delete=False) as tmp:
    staged = Path(tmp.name)
try:
    with zipfile.ZipFile(staged, "w", allowZip64=True) as zf:
        for p in paths:
            compression = zipfile.ZIP_STORED if p.suffix == ".safetensors" else zipfile.ZIP_DEFLATED
            zf.write(p, Path("arabic-absa") / p.relative_to(ROOT), compress_type=compression)
        zf.write(REPLAY, "arabic-absa/" + REPLAY.name)
    with zipfile.ZipFile(staged) as zf:
        if len(set(zf.namelist())) != len(paths) + 1 or zf.testzip() is not None:
            raise ValueError("Duplicate or corrupt archive entries")
    staged.replace(OUT)
finally:
    staged.unlink(missing_ok=True)
print(f"{len(paths) + 1} files -> {OUT} ({OUT.stat().st_size / 1e9:.2f} GB)")

"""Stage the private Kaggle dataset (assets) and the private kernel (final notebook) for Phase 10.

The dataset holds what the notebook needs with LOAD_TRAINED=True: data/, the final weights (models/task_a|b|c,
BiLSTM checkpoints), the training logs of every run (no non-final weights), and outputs/ (metrics, predictions,
SQLite, embedding index, traces, agent evaluation results).
    python tools/kaggle_package.py <staging_dir> <kaggle_username>
Then (private by default):
    python tools/kaggle_cli.py datasets create -p <staging_dir>/dataset -r zip
    python tools/kaggle_cli.py kernels push -p <staging_dir>/kernel --accelerator NvidiaTeslaT4
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
stage, user = Path(sys.argv[1]), sys.argv[2]
dataset, kernel = stage / "dataset", stage / "kernel"
for d in (dataset, kernel):
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)

ignore_raw_hard = shutil.ignore_patterns("hard", "*.zip")
shutil.copytree(ROOT / "data", dataset / "data", ignore=ignore_raw_hard)
for task in ["task_a", "task_b", "task_c"]:
    shutil.copytree(ROOT / "models" / task, dataset / "models" / task)
for ckpt in (ROOT / "models").glob("bilstm_task_*.pt"):
    shutil.copy2(ckpt, dataset / "models" / ckpt.name)
for run in (ROOT / "models" / "runs").iterdir():            # logs only: weights of non-final runs stay local
    (dataset / "models" / "runs" / run.name).mkdir(parents=True)
    shutil.copy2(run / "train_log.json", dataset / "models" / "runs" / run.name / "train_log.json")
shutil.copytree(ROOT / "outputs", dataset / "outputs", ignore=shutil.ignore_patterns("logs", "env_install.log"))
(dataset / "dataset-metadata.json").write_text(json.dumps({
    "title": "arabic-absa-assets", "id": f"{user}/arabic-absa-assets",
    "licenses": [{"name": "other"}]}, indent=1), encoding="utf-8")

shutil.copy2(ROOT / "notebook" / "Arabic_ABSA_Review_Intelligence.ipynb", kernel)
(kernel / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{user}/arabic-absa-final-notebook", "title": "arabic-absa-final-notebook",
    "code_file": "Arabic_ABSA_Review_Intelligence.ipynb", "language": "python", "kernel_type": "notebook",
    "is_private": True, "enable_gpu": True, "enable_internet": True,
    "dataset_sources": [f"{user}/arabic-absa-assets"], "competition_sources": [], "kernel_sources": []},
    indent=1), encoding="utf-8")
size = sum(f.stat().st_size for f in dataset.rglob("*") if f.is_file()) / 1e9
print(f"dataset staged: {size:.2f} GB -> {dataset}\nkernel staged -> {kernel}")

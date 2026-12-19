"""Offline checks for the submitted notebook, saved results and optional local weights."""
import argparse
import csv
import json
import re
import sqlite3
import struct
import subprocess
import sys
import tempfile
import shutil
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    def invalid(value):
        raise ValueError(f"{path}: invalid JSON value {value}. Re-render the shared documents.")
    return json.loads(path.read_text("utf-8"), parse_constant=invalid)


def check_notebook():
    path = ROOT / "notebook/Arabic_ABSA_Review_Intelligence.ipynb"
    cells = read(path)["cells"]
    script = path.with_suffix(".py")
    parts = script.read_text("utf-8").split("\n# %%")[1:]
    require(len(cells) == len(parts), "Notebook and Python cell counts differ")
    executed = 0
    for i, (cell, part) in enumerate(zip(cells, parts)):
        marker, source = part.split("\n", 1)
        md = marker.strip() == "[markdown]"
        if md:
            source = "\n".join(re.sub("^# ?", "", line) for line in source.splitlines())
        require(cell["cell_type"] == ("markdown" if md else "code")
                and "".join(cell["source"]).strip("\n") == source.strip("\n"), f"Notebook cell {i} differs")
        if not md:
            compile(source, f"cell {i}", "exec")
            require(cell["execution_count"] is not None and all(o["output_type"] != "error"
                    for o in cell["outputs"]), f"Failed or unexecuted cell {i}")
            executed += 1
    require(executed == 63, "Unexpected execution count for this submission")
    for p in (ROOT / "app").glob("*.py"):
        compile(p.read_bytes(), str(p), "exec")
    # Rebuild generated files in isolation so checking a checkout never overwrites work.
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        (tmp / "app").mkdir()
        for name in ("tools/export_runtime.py", "tools/render_docs.py", "outputs/metrics.json",
                     script.relative_to(ROOT), *(p.relative_to(ROOT) for p in (ROOT / "docs/templates").glob("*.md"))):
            (tmp / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, tmp / name)
        for tool in ("export_runtime.py", "render_docs.py"):
            subprocess.run([sys.executable, str(tmp / "tools" / tool)], check=True, stdout=subprocess.DEVNULL)
        for name in ("app/runtime.py", "README.md", "SUBMISSION_CHECKLIST.md",
                     "docs/DEMO_SCRIPT.md", "docs/DISCUSSION_PREP.md"):
            require((ROOT / name).read_text("utf-8") == (tmp / name).read_text("utf-8"), f"Stale {name}")
    print(f"Notebook: {executed} executed cells. Python, app export and generated docs agree.")


def check_corpus(metrics):
    with sqlite3.connect((OUT / "absa.sqlite").as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        require(db.execute("PRAGMA integrity_check").fetchone() == ("ok",), "SQLite integrity failure")
        counts = metrics["corpus"]["counts"]
        for table in ("hotels", "reviews", "sentences", "category_opinions", "aspect_opinions", "opinion_targets"):
            n = db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
            require(n == counts[table], f"{table} count differs from metrics")
        for table, parent, key in [("reviews", "hotels", "hotel_id"), ("sentences", "reviews", "review_id"),
                                   ("category_opinions", "sentences", "sentence_id"),
                                   ("aspect_opinions", "sentences", "sentence_id"),
                                   ("opinion_targets", "aspect_opinions", "opinion_id")]:
            orphan = db.execute(f"SELECT 1 FROM {table} c LEFT JOIN {parent} p USING ({key}) "
                                f"WHERE p.{key} IS NULL LIMIT 1").fetchone()
            require(orphan is None, f"Unlinked {table} row")
        with (ROOT / "data/hand_check_20.csv").open(encoding="utf-8-sig", newline="") as handle:
            sample = list(csv.DictReader(handle))
        require(len({r["sentence_id"] for r in sample}) == len(sample) == 20, "Invalid hand-check sample")
        with (ROOT / "data/hand_check_20_audit.csv").open(encoding="utf-8-sig", newline="") as handle:
            decisions = list(csv.DictReader(handle))
        audit = {r["sentence_id"]: r for r in decisions}
        require(len(audit) == len(decisions) == 20, "Missing or duplicate corpus audit decisions")
        disagreements = set()
        for row in sample:
            sid = row["sentence_id"]
            decision = audit[sid]
            require(decision["original_verdict"] == row["verdict"] and
                    decision["ai_verdict"] in {"correct", "partly", "wrong"} and
                    decision["human_verdict"] in {"", "correct", "partly", "wrong"} and
                    decision["confidence"] in {"high", "medium", "low"} and
                    decision["evidence"].strip() and decision["evidence"] in row["text"] and
                    decision["rationale"].strip(), f"Invalid corpus review for {sid}")
            if decision["ai_verdict"] != row["verdict"]:
                disagreements.add(sid)
            require(db.execute("SELECT text FROM sentences WHERE sentence_id=?", (sid,)).fetchone()
                    == (row["text"],), f"Hand-check text differs for {sid}")
            predictions = db.execute("SELECT category || ':' || polarity FROM category_opinions "
                                     "WHERE sentence_id=?", (sid,)).fetchall()
            require(sorted(p[0] for p in predictions) == sorted(row["predicted"].split()),
                    f"Hand-check predictions differ for {sid}")
        require(disagreements == {"277479_0", "191611_0", "374731_2"} and
                all(audit[s]["ai_verdict"] == "partly" for s in disagreements),
                "Corpus disagreements differ from the review notes")
        for key, verdict in (("fully_correct", "correct"), ("partly_correct", "partly"), ("wrong", "wrong")):
            require(sum(r["verdict"] == verdict for r in sample) == metrics["corpus"]["hand_check"][key],
                    f"Original corpus count differs for {key}")
        print("HARD audit: 20 cases matched, three AI disagreements kept separate from section 9.1.")
        saved = [read(OUT / "traces" / f"demo_{i}.json") for i in (1, 2, 3)]
        require([r["status"] for r in saved] == ["answered", "answered", "unanswerable"],
                "Expected two saved answers and a refusal")
        for item in saved[0]["trace"]["steps"][1]["result"]["ranking"]:
            n, neg = db.execute("SELECT count(*),sum(polarity='negative') FROM aspect_opinions "
                                "JOIN hotels USING(hotel_id) WHERE name=? AND aspect=?",
                                ("فندق دار النعيم", item["aspect"])).fetchone()
            require((n, neg) == (item["n"], item["negative"]), f"Stale demo ranking for {item['aspect']}")
        for demo in saved:
            for rid in re.findall(r"\[R:(\d+)\]", demo["answer"]):
                require(db.execute("SELECT 1 FROM reviews WHERE review_id=?", (rid,)).fetchone(),
                        f"Unknown demo citation {rid}")
    index = np.load(OUT / "index/e5_embeddings.npy", mmap_mode="r", allow_pickle=False)
    require(index.shape == (counts["sentences"], 384) and np.allclose(np.linalg.norm(index, axis=1), 1,
            atol=1e-4), "Retrieval index shape or normalization error")
    print(f"SQLite: {counts['reviews']} reviews, {len(index)} indexed sentences. Saved examples agree.")


def check_agents(metrics):
    tasks = {t["id"]: t for t in read(ROOT / "data/agent_tasks.json")["tasks"]}
    require(len(tasks) == 30, "Expected 30 agent tasks")
    records = read(OUT / "agent_eval_results.json")
    modes = ["no_tools", "single", "full"]
    expected = {(key, mode) for key in tasks for mode in modes}
    totals = dict.fromkeys(modes, 0)
    for row in records:
        s = row["score"]
        key, mode = s["id"], s["mode"]
        require((key, mode) in expected, f"Unexpected or duplicate run {key}/{mode}")
        expected.remove((key, mode))
        trace = read(OUT / "traces" / f"{key}_{mode}.json")
        require(all(row["task"][k] == v for k, v in tasks[key].items())
                and trace["question"] == tasks[key]["question"] and trace["mode"] == mode
                and {k: v for k, v in trace.items() if k != "trace"} == row["result"],
                f"Task or saved trace mismatch for {key}/{mode}")
        totals[mode] += int(s["success"])
    require(not expected, f"Missing runs: {expected}")
    for mode in modes:
        require(round(totals[mode] / len(tasks), 3) == metrics["agent"]["eval"][mode]["task_success"],
                f"Agent success rate mismatch for {mode}")
    print(f"Saved agent runs: {len(records)}. Successes per 30 tasks: {totals}")


def check_models(metrics):
    missing = []
    models = ROOT / "models"
    for task in "ab":
        checkpoint = models / f"bilstm_task_{task}.pt"
        with zipfile.ZipFile(checkpoint) as archive:
            require(archive.testzip() is None, f"Corrupt {checkpoint}")
    runs = {f"task{r['task']}_{r['encoder']}_s{r['seed']}" for r in metrics["transformers"]["runs"]}
    runs.update([metrics["final_models"]["C"], "taskA_AraBERT_s42_aggr"])
    require(len(runs) == 10, "Expected ten transformer runs")
    for name in sorted(runs | {"svm_task_a", "svm_task_b", "bilstm_task_a", "bilstm_task_b"}):
        pred = OUT / "predictions" / (name + ".npz")
        with zipfile.ZipFile(pred) as archive:
            require(archive.testzip() is None and {"dev.npy", "test.npy"} <= set(archive.namelist()),
                    f"Invalid predictions in {pred}")
        if name in runs:
            path = models / "runs" / name / "train_log.json"
            if not path.is_file():
                missing.append(path)
            else:
                log = read(path)
                suffix = "_aggr" if log["text_col"] == "aggr" else ""
                require(name == f"task{log['task']}_{log['encoder']}_s{log['seed']}{suffix}", f"Wrong run: {name}")
    for task, size in (("a", 34), ("b", 3), ("c", 3)):
        folder = models / f"task_{task}"
        for file in ["absa_meta.json", "config.json", "tokenizer.json", "tokenizer_config.json",
                     "model.safetensors"]:
            path = folder / file
            if not path.is_file():
                missing.append(path)
                continue
            if file.endswith(".json"):
                data = read(path)
                if file == "absa_meta.json":
                    require(data["run"] == metrics["final_models"][task.upper()] and len(data["labels"]) == size,
                            f"Mismatched checkpoint metadata for {task}")
                    if task == "a":
                        require(len(data["thresholds"]) == 34, "Missing task A thresholds")
                continue
            with path.open("rb") as f:
                length = struct.unpack("<Q", f.read(8))[0]
                require(0 < length < 10_000_000, f"Invalid safetensors header in {file}")
                header = json.loads(f.read(length))
            end = max(v["data_offsets"][1] for k, v in header.items() if k != "__metadata__")
            require(end + length + 8 == path.stat().st_size and header["classifier.weight"]["shape"][0] == size,
                    f"Incorrect checkpoint size or output classes in {path}")
    if missing:
        print(f"External model assets absent: {len(missing)}. See README.md, Weights.")
    else:
        print("Three transformer checkpoints, two BiLSTMs, ten run logs and 14 prediction archives checked.")
    return missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-weights", action="store_true")
    options = parser.parse_args()
    metrics = read(OUT / "metrics.json")
    check_notebook()
    check_corpus(metrics)
    check_agents(metrics)
    missing = check_models(metrics)
    if options.require_weights and missing:
        raise SystemExit("Restore model files before packaging. First missing file: " + str(missing[0]))
    print("Offline checks passed. Live inference and human sign-off are separate.")


if __name__ == "__main__":
    main()

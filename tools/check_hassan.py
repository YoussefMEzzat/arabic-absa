"""Run sections 3, 4, 8.5 and 8.7 against the packaged data and predictions.

python tools/check_hassan.py             # isolated regression check
python tools/check_hassan.py --refresh   # also update these sections' outputs after checks

No model downloads. The only fits are the two small aggressive SVM baselines in 8.5.
"""
import argparse
import ast
import base64
import html
import io
import json
import re
import shutil
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebook" / "Arabic_ABSA_Review_Intelligence.py"
BOOK = SOURCE.with_suffix(".ipynb")
OUTPUTS = ROOT / "outputs"
SECTIONS = {"3", "4", "8.5", "8.7"}


def read_cells(source):
    """Read the repo's percent format. Refuse to update a different notebook layout."""
    section = ""
    for chunk in source.split("\n# %%")[1:]:
        marker, body = chunk.split("\n", 1)
        body = body.strip("\n")
        if marker.strip() == "[markdown]":
            body = "\n".join(re.sub("^# ?", "", line) for line in body.splitlines())
            heading = re.match(r"^## (\d+)\. |^### (8\.\d+) ", body)
            if heading:
                section = heading[1] or heading[2]
            yield section, "markdown", body
        else:
            yield section, "code", body


def setup(directory, source):
    """Use a scratch data tree, keeping the original XML layout and a fresh metrics store."""
    data, out = directory / "data", directory / "outputs"
    (out / "figures").mkdir(parents=True)
    shutil.copytree(ROOT / "data" / "raw" / "semeval", data / "raw" / "semeval")
    for name in ("hard_sample.parquet", "error_analysis_labels.csv", "error_analysis_review.csv"):
        shutil.copyfile(ROOT / "data" / name, data / name)
    assert list(data.rglob("AR_Hotels_Train_SB1.xml")) and list(data.rglob("AR_HOTE_SB1_TEST.xml.gold"))
    env = dict(DATA_DIR=data, OUT_DIR=out, FAST_DEV_RUN=False, SEED=42, np=np, pd=pd,
               Path=Path, html=html, re=re, plt=plt, json=json, sys=sys, time=time, matplotlib=matplotlib)
    # Load only the notebook's existing helpers, without executing other experiment cells.
    helpers = {"log_metric", "ar", "save_fig", "multilabel_scores", "evaluate_task_a",
               "evaluate_task_b", "tune_thresholds", "tune_global_threshold", "task_a_test_metrics",
               "tfidf_features", "train_svm_task_a", "svm_b_features", "train_svm_task_b"}
    nodes = []
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name in helpers:
            nodes.append(node)
        elif isinstance(node, ast.ImportFrom) and node.module.startswith("sklearn."):
            nodes.append(node)
        elif isinstance(node, ast.Import) and node.names[0].name == "scipy.sparse":
            nodes.append(node)
        elif isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in {
                "METRICS_PATH", "METRICS", "MPL_SHAPES_TEXT", "SVM_GRID", "TH_GRID"}:
            nodes.append(node)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), env)
    if not env["MPL_SHAPES_TEXT"]:
        import arabic_reshaper
        from bidi.algorithm import get_display
        env.update(arabic_reshaper=arabic_reshaper, get_display=get_display)
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 110})
    np.random.seed(env["SEED"])
    return env


def cached_inputs(env, original):
    """Reconstruct the inputs normally supplied by sections 5, 7, 8.2 and 8.4."""
    def load(name):
        with np.load(OUTPUTS / "predictions" / (name + ".npz"), allow_pickle=False) as cache:
            return dict(cache)

    # The published best-epoch values are in the full training log, before the saved-score replay.
    log = (OUTPUTS / "logs" / "full_train.log").read_text(encoding="utf-8", errors="replace")
    match = re.search(r"AraBERT\s+A dev macro-F1 \(selection metric\)\s+([\d.]+)\s+([\d.]+)", log)
    assert match, "Missing original ablation training metrics"
    light, aggressive = map(float, match.groups())

    def cached_run(task, encoder, seed, text_col="clean"):
        assert (task, encoder, seed) == ("A", "AraBERT", 42) and text_col in ("clean", "aggr")
        name = "taskA_AraBERT_s42" + ("_aggr" if text_col == "aggr" else "")
        scores = load(name)
        for split in ("dev", "test"):
            assert scores[split].shape == env["YA"][split].shape and np.isfinite(scores[split]).all()
        print(name, "from saved predictions and training log")
        return {**scores, "log": {"best_dev_metric": aggressive if text_col == "aggr" else light}}

    clean = cached_run("A", "AraBERT", 42)
    clean["metrics"] = env["task_a_test_metrics"](clean)
    svm_a, svm_b = load("svm_task_a"), load("svm_task_b")
    final = original["final_models"]
    a, b = load(final["A"]), load(final["B"])
    pred_a = a["test"] >= env["task_a_test_metrics"](a)["thresholds"]
    assert env["evaluate_task_a"](env["YA"]["test"], pred_a) == original["final"]["taskA"]
    assert env["evaluate_task_b"](env["TB"]["test"].label, b["test"].argmax(1)) == original["final"]["taskB"]
    env.update(WINNER={"A": "AraBERT"}, RUNS={("A", "AraBERT", 42): clean}, run_transformer=cached_run,
               svm_a_test=env["evaluate_task_a"](env["YA"]["test"], svm_a["test"] >= svm_a["threshold"]),
               svm_b_test=env["evaluate_task_b"](env["TB"]["test"].label, svm_b["test"]),
               best_pred_a=pred_a, pol_live=b["test"])


def run_cell(body, env):
    """Capture real console output and figures from a plain Python execution."""
    outputs, stream = [], io.StringIO()

    def flush():
        if stream.tell():
            outputs.append(dict(output_type="stream", name="stdout", text=stream.getvalue().splitlines(True)))
            stream.seek(0)
            stream.truncate()

    save = env["save_fig"]

    def capture(fig, name):
        flush()
        path = save(fig, name)
        png = base64.b64encode(path.read_bytes()).decode("ascii")
        outputs.append(dict(output_type="display_data", metadata={},
                            data={"image/png": png, "text/plain": [str(fig)]}))
        return path

    env["save_fig"] = capture
    try:
        with redirect_stdout(stream):
            exec(compile(body, str(SOURCE), "exec"), env)
            flush()
    finally:
        env["save_fig"] = save
    return outputs


def execute_sections(source, book, env, original, refresh):
    entered = set()
    for cell, (section, kind, body) in zip(book["cells"], read_cells(source), strict=True):
        current = "".join(cell["source"])
        assert cell["cell_type"] == kind
        if not refresh or section not in SECTIONS:
            assert body == current, f"Notebook source mismatch near {body[:60]}"
        if section not in SECTIONS:
            continue
        if section == "8.5" and section not in entered:
            cached_inputs(env, original)
        if section not in entered:
            print("Running", section, flush=True)
            entered.add(section)
        cell["source"] = body.splitlines(True)
        if kind == "code":
            results = run_cell(body, env)
            if refresh and (current != body or results or cell["outputs"]):
                cell["outputs"] = results
                cell["metadata"].pop("execution", None)
                cell["metadata"]["hassan_replay"] = {"runner": "tools/check_hassan.py", "python": sys.version.split()[0]}
    assert entered == SECTIONS
    assert not any(o["output_type"] == "error" for c in book["cells"] for o in c.get("outputs", []))


def expect_failure(fn, *args):
    try:
        fn(*args)
    except (AssertionError, ValueError):
        return
    raise AssertionError(f"{fn.__name__} accepted invalid input")


def check_data(e):
    metrics = e["METRICS"]["data"]
    assert [metrics["splits"][s]["sentences"] for s in ("train", "dev", "test")] == [4096, 691, 1227]
    assert metrics["train_dev_overlap"]["dev_sids"] == ["1606:2", "1080:0", "395:1", "426:3"]
    assert metrics["train_dev_overlap"]["distinct_texts"] == 4
    assert metrics["train_dev_overlap"]["train_rows"] == 5
    assert metrics["traps"]["offsets_matching_text"] == metrics["traps"]["explicit_targets_train"] == 9620
    assert metrics["traps"]["explicit_targets_test"] == 2372
    assert metrics["hard"]["repeated_bodies_within_hotel"] == 21
    assert metrics["hard"]["repeated_title_body_within_hotel"] == 0
    assert metrics["hard"]["rating_counts"] == {"1": 188, "2": 575, "3": 1150, "4": 1867, "5": 2220}
    for name in ("train_sentences", "train_opinions", "test_sentences", "test_opinions"):
        rel = Path("semeval_parsed") / (name + ".csv")
        assert (e["DATA_DIR"] / rel).read_text("utf8") == (ROOT / "data" / rel).read_text("utf8")
    broken = e["test_ops"].copy()
    broken.loc[0, "end"] += 1
    expect_failure(e["validate_semeval"], e["test_sents"], broken)
    expect_failure(e["describe_hard"], e["hard"].iloc[:-1])
    assert e["split_title"]("“فندق جميل”. الغرفة واسعة", set()) == ("فندق جميل", "الغرفة واسعة")
    assert e["split_title"]("ممتاز. الموقع جيد", {"ممتاز"}) == ("ممتاز", "الموقع جيد")
    assert e["split_title"]("غرفة نظيفة. موقع جيد", set()) == ("", "غرفة نظيفة. موقع جيد")

    light, aggressive = e["clean_light"], e["normalize_aggressive"]
    assert light(" <b>جميــــيل</b>   www.site.net test@example.org &#128512; ") == "جمييل 😀"
    assert light("الفـنـدق\u200b   جمييييل!!! 1000 😄") == "الفندق جمييل!! 1000 😄"
    assert light("لا   أنصح به https://example.org/a") == "لا أنصح به"
    assert aggressive("إِلَى غرفةٍ آمنة") == "الي غرفه امنه"
    for word in ("لا", "مش", "ليس", "غير", "مو", "ما", "وليس", "ميتعوضش", "لايعمل"):
        for cleaner in (light, aggressive):
            assert word in cleaner(f"الفندق {word} جيد").split()
    for split in ("train", "dev", "test"):
        sents = e["sents_by_split"][split]
        ops = e["ops_by_split"][split]
        positions = dict(zip(sents.sid, range(len(sents))))
        gold = ops.groupby(["sid", "category"]).polarity.nunique()
        a = e["YA"][split]
        assert a.sum() == len(gold) and set(np.unique(a)) <= {0, 1}
        assert all(a[positions[sid], e["CATEGORIES"].index(cat)] for sid, cat in gold.index)
        b = e["TB"][split]
        if split != "test":
            assert set(zip(b.sid, b.category)) == set(gold[gold == 1].index)
        assert b.label.tolist() == [e["POLARITIES"].index(p) for p in b.polarity]
        expected = {key: set() for key in gold.index}
        for r in ops.itertuples():
            if r.target != "NULL":
                expected[r.sid, r.category].add((r.start, r.end))
        raw = dict(zip(sents.sid, sents.text))
        c = e["TC"][split]
        assert {(r.sid, r.category): set(r.spans) for r in c.itertuples()} == expected
        assert all(raw[r.sid] == r.text for r in c.itertuples())


def check_analysis(e, original):
    metrics = e["METRICS"]
    assert metrics["ablation_preprocessing"] == original["ablation_preprocessing"], metrics["ablation_preprocessing"]
    analysis = metrics["preprocessing_sensitivity"]
    assert (analysis["n_full"], analysis["n_filtered"]) == (691, 687)
    assert [r["threshold"] for r in analysis["scores"]] == [0.65, 0.70]
    assert analysis["delta"] == {"full": 0.008555, "filtered": 0.008348}
    print("Sensitivity", analysis)
    cases, labels, reviewed = e["candidates"], e["err"], e["checked"]
    assert len(e["errors_b"]) == 282 and len(e["errors_a"]) == 1739
    assert len(cases) == 90 and cases.sid.nunique() == 85 and cases.error_id.nunique() == 89
    assert metrics["error_analysis"]["groups"] == {
        "other": 41, "mixed sentiment": 21, "annotation noise": 18, "negation": 5,
        "implicit aspect": 3, "dialect": 2}
    assert metrics["error_analysis"]["status"] == "ai_reviewed_provisional"
    assert metrics["error_analysis"]["by_kind"] == {"A missed aspect": 10, "A spurious aspect": 20,
                                                    "B wrong polarity": 60}
    assert reviewed.proposed_group.isin(labels.group).all() and reviewed.rationale.str.strip().ne("").all()
    assert reviewed.proposed_group.ne(reviewed.original_group).sum() == 23
    assert reviewed.hassan_group.isin(["", *labels.group.unique()]).all()
    assert reviewed.loc[reviewed.error_id == "B|373:0|SERVICE#GENERAL", "target"].tolist() == [
        "الخدمة", "طقم الريسيبشن"]
    assert reviewed.confidence.isin(["medium", "high", "low"]).all()
    flag = (reviewed.original_group != reviewed.proposed_group) | (reviewed.confidence != "high") | (
        reviewed.proposed_group == "annotation noise")
    assert reviewed.initially_flagged.isin(["yes", "no"]).all()
    assert reviewed.initially_flagged.eq("yes").equals(flag)
    changed = reviewed.group != reviewed.original_group
    assert reviewed.status.isin(["ai_revised", "ai_retained"]).all()
    assert reviewed.status.eq("ai_revised").equals(changed)
    assert reviewed.group.equals(reviewed.proposed_group)
    assert reviewed.loc[flag, "note"].equals(reviewed.loc[flag, "rationale"])
    assert flag.sum() == 46 and changed.sum() == 23 and (flag & ~changed).sum() == 23
    assert reviewed.loc[changed, "kind"].str.startswith("B").sum() == 15
    for r in reviewed.itertuples():
        assert r.evidence and r.evidence in r.text
        ops = e["test_ops"]
        if r.case_id.startswith("B|"):
            opinion = int(r.case_id.split("|op")[-1]) - 1
            refs = ops.iloc[[opinion]]
            assert refs.iloc[0].polarity == r.gold and e["POLARITIES"][e["pol_live"][opinion].argmax()] == r.pred
        else:
            refs = ops[(ops.sid == r.sid) & (ops.category == r.category)]
            assert int(r.gold) == int(len(refs) > 0)
        assert all((op.sid, op.category) == (r.sid, r.category) for op in refs.itertuples())
        assert r.target == (" / ".join(refs.target) or "(absent)")
        assert r.raw_offsets == (" / ".join(f"{x.start}-{x.end}" for x in refs.itertuples()) or "(absent)")
    expect_failure(e["validate_error_labels"], cases, labels.iloc[:-1])
    expect_failure(e["validate_error_labels"], cases, labels.assign(case_id="same"))
    expect_failure(e["validate_error_labels"], cases, labels.assign(pred="stale"))
    expect_failure(e["validate_error_labels"], cases, labels.assign(group="unknown"))
    print("Review", len(reviewed), "cases,", int(flag.sum()), "initially flagged,", int(changed.sum()), "revised")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="publish checked outputs only for Hassan's sections")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O so all regression checks are enabled.")
    source = SOURCE.read_text("utf8")
    book = json.loads(BOOK.read_text("utf8"))
    metrics_path = OUTPUTS / "metrics.json"
    original = json.loads(metrics_path.read_text("utf8"))
    with TemporaryDirectory() as tmp:
        env = setup(Path(tmp), source)
        execute_sections(source, book, env, original, args.refresh)
        check_data(env)
        check_analysis(env, original)
        results = env["METRICS"]
        assert set(results) == {"data", "ablation_preprocessing", "preprocessing_sensitivity", "error_analysis"}
        paths = [Path("error_analysis_candidates.csv")]
        paths += [Path("figures") / (name + ".png") for name in
                  ("eda_categories_polarity", "eda_lengths", "eda_hard", "preprocessing_ablation")]
        for path in paths:
            assert (env["OUT_DIR"] / path).stat().st_size > 0
        if args.refresh:
            results["data"] = {**original["data"], **results["data"]}
            original.update(results)
            BOOK.write_text(json.dumps(book, ensure_ascii=False, indent=1) + "\n", encoding="utf8")
            metrics_path.write_text(json.dumps(original, ensure_ascii=False, indent=1), encoding="utf8")
            for path in paths:
                shutil.copyfile(env["OUT_DIR"] / path, OUTPUTS / path)
        else:
            assert all(original[k] == v for k, v in results.items() if k != "data"), "Metrics differ from replay"
            assert all(original["data"][k] == v for k, v in results["data"].items()), "Data metrics differ"
            assert (env["OUT_DIR"] / paths[0]).read_text("utf8") == (OUTPUTS / paths[0]).read_text("utf8")
    print("Hassan section checks passed.")


if __name__ == "__main__":
    main()

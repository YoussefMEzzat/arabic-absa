"""Arabic Review Intelligence - Gradio demo (right-to-left Arabic interface).

Tabs: (1) analyse a review with our three fine-tuned models, (2) hotel dashboard, (3) ask the agents.
All model / retrieval / agent code comes from app/runtime.py, which is exported from the notebook.

Run:   python app/app.py            (local)
       python app/app.py --share    (Kaggle / Colab: public gradio link)
       python app/app.py --no-llm   (tabs 1-2 only, plus the saved agent runs)
"""
import argparse
import html
import json
import os
import queue
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("ABSA_ROOT", str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gradio as gr  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import runtime as rt  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--share", action="store_true", help="create a public gradio link (Kaggle/Colab)")
parser.add_argument("--no-llm", action="store_true", help="do not load the LLM (agent tab shows saved runs only)")
parser.add_argument("--port", type=int, default=7860)
args, _ = parser.parse_known_args()

DB_PATH = rt.OUT_DIR / "absa.sqlite"
METRICS = json.loads((rt.OUT_DIR / "metrics.json").read_text(encoding="utf-8"))
print("Loading our fine-tuned models ...")
PIPE = rt.ABSAPipeline(rt.MODELS_DIR)
RETRIEVER = rt.HybridRetriever(DB_PATH, rt.OUT_DIR / "index")
TOOLS = rt.AgentTools(DB_PATH, RETRIEVER, PIPE, rt.OUT_DIR / "reports", rt.make_model_note(METRICS))
HOTELS = TOOLS.hotels.sort_values("avg_rating").name.tolist()
AGENT = None
AGENT_LOCK = threading.Lock()   # one agent run at a time on a small GPU
POL_COLOR = {"positive": "#2e7d32", "negative": "#c62828", "neutral": "#616161", "mixed": "#ef6c00"}
POL_AR = {"positive": "إيجابي", "negative": "سلبي", "neutral": "محايد", "mixed": "مختلط"}
SAVED_RUNS = {f"مثال محفوظ {i}: {json.loads(p.read_text(encoding='utf-8'))['question']}": p
              for i, p in enumerate(sorted((rt.OUT_DIR / "traces").glob("demo_*.json")), 1)}


def get_agent():
    global AGENT
    if AGENT is None:
        llm = rt.LocalLLM(rt.LLM_ID)
        AGENT = rt.AgentSystem(llm, TOOLS)
    return AGENT


# ---------------- tab 1: analyse a review ----------------
def highlight(sentence, opinions):
    """Wrap every extracted target span in a coloured <mark>."""
    spans = sorted({(a, b, o["polarity"]) for o in opinions for a, b in o["spans"]})
    out, pos = [], 0
    for a, b, pol in spans:
        if a < pos:
            continue
        out.append(html.escape(sentence[pos:a]))
        out.append(f'<mark style="background:{POL_COLOR[pol]}33;border-bottom:3px solid {POL_COLOR[pol]}">'
                   f'{html.escape(sentence[a:b])}</mark>')
        pos = b
    out.append(html.escape(sentence[pos:]))
    return "".join(out)


def analyze(text):
    if not text or not text.strip():
        return "<p>اكتب ريفيو الأول.</p>", pd.DataFrame()
    results = PIPE.analyze(rt.split_sentences(text) or [text])
    blocks, rows = [], []
    for r in results:
        blocks.append(f'<p style="font-size:1.15em;line-height:2">{highlight(r["sentence"], r["opinions"])}</p>')
        for o in r["opinions"]:
            rows.append({"الجملة": r["sentence"][:60], "الجانب": rt.ASPECT_AR[o["aspect"]], "الفئة": o["category"],
                         "الاتجاه": POL_AR[o["polarity"]], "الثقة": o["confidence"],
                         "الكلمات": "، ".join(o["targets"]) or "(ضمني)"})
    legend = " ".join(f'<span style="color:{c}">■ {POL_AR[p]}</span>' for p, c in POL_COLOR.items() if p != "mixed")
    return f'<div dir="rtl">{"".join(blocks)}<p>{legend}</p></div>', pd.DataFrame(rows)


# ---------------- tab 2: hotel dashboard ----------------
def dashboard(hotel):
    summary = TOOLS.aspect_summary(hotel)
    df = pd.DataFrame(summary["aspects"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [f"{rt.ASPECT_AR[a]} (n={n})" for a, n in zip(df.aspect, df.n)]
    ax.barh(labels, df.pct_positive, color="#2e7d32", label="% positive")
    ax.barh(labels, -df.pct_negative, color="#c62828", label="% negative")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlim(-100, 100)
    ax.set_title(f"{hotel} - {summary['n_reviews']} reviews")
    ax.legend(loc="lower right")
    fig.tight_layout()
    prio = TOOLS.priority_score(hotel)["ranking"]
    prio_df = pd.DataFrame([{"الأولوية": r.get("rank", "-"), "الجانب": rt.ASPECT_AR[r["aspect"]], "n": r["n"],
                             "% سلبي": r["pct_negative"], "درجة الأولوية": r["priority"],
                             "عينة صغيرة": "نعم" if r["small_sample"] else ""} for r in prio])
    top_aspect = prio[0]["aspect"]
    complaints = TOOLS.top_complaints(hotel, top_aspect)
    comp_df = pd.DataFrame([{"الشكوى": c["target"], "عدد المرات": c["count"], "رقم الريفيو": c["example_review_id"]}
                            for c in complaints["complaints"]])
    examples = TOOLS.search_reviews(f"مشكلة {rt.ASPECT_AR[top_aspect]}", hotel=hotel, aspect=top_aspect,
                                    polarity="negative", k=5)["results"]
    ex_md = "\n".join(f"- [R:{e['review_id']}] {e['text'].replace('<review>', '').replace('</review>', '')}"
                      for e in examples)
    note = (f"**أول حاجة تتصلح: {rt.ASPECT_AR[top_aspect]}**\n\nأمثلة من كلام النزلاء:\n{ex_md}\n\n"
            f"> {summary['model_note']}")
    return fig, prio_df, comp_df, note


# ---------------- tab 3: ask the agents ----------------
def show_quotes(answer):
    """Gradio Markdown drops unknown HTML tags with their text, so show <review>x</review> as «x»."""
    return answer.replace("<review>", "«").replace("</review>", "»")


def ask(question):
    if not question or not question.strip():
        yield "اكتب سؤال.", ""
        return
    if args.no_llm:
        yield "الـ LLM مش متحمّل في الوضع ده (--no-llm). اختار مثال محفوظ تحت.", ""
        return
    updates = queue.Queue()

    def worker():
        with AGENT_LOCK:
            try:
                res = get_agent().run(question, mode="full", on_step=updates.put)
                updates.put(("done", res))
            except Exception as e:   # shown to the user, never swallowed
                updates.put(("error", repr(e)))

    threading.Thread(target=worker, daemon=True).start()
    yield "⏳ الوكلاء شغالين ...", ""
    while True:
        item = updates.get()
        if isinstance(item, tuple) and item[0] == "done":
            res = item[1]
            yield show_quotes(res["answer"]), rt.render_trace(res["trace"])
            return
        if isinstance(item, tuple) and item[0] == "error":
            yield f"حصل خطأ: {item[1]}", ""
            return
        yield "⏳ الوكلاء شغالين ...", rt.render_trace(item)


def show_saved(name):
    res = json.loads(SAVED_RUNS[name].read_text(encoding="utf-8"))
    return ("> 🗂️ **تشغيل محفوظ مسبقاً (saved run)، مش تشغيل مباشر.**\n\n" + show_quotes(res["answer"]),
            rt.render_trace(res["trace"]))


CSS = ".rtl, .rtl * {direction: rtl; text-align: right}"   # no global table rule: it flipped the Dataframe headers but not the cells
with gr.Blocks(title="تحليل آراء الفنادق", css=CSS) as demo:
    gr.Markdown("# 🏨 نظام ذكاء آراء الفنادق العربية\nنماذج مدرَّبة على SemEval-2016 + وكلاء ذكاء اصطناعي محليين",
                elem_classes="rtl")
    with gr.Tab("حلل ريفيو"):
        inp = gr.Textbox(label="الريفيو", lines=4, rtl=True,
                         value="الأوضة كانت نضيفة بس التكييف مكانش شغال خالص والريسبشن مردوش علينا")
        btn = gr.Button("حلل", variant="primary")
        out_html = gr.HTML()
        out_table = gr.Dataframe(label="الجوانب")
        btn.click(analyze, inp, [out_html, out_table])
    with gr.Tab("لوحة الفندق"):
        hotel = gr.Dropdown(HOTELS, value=HOTELS[0], label="الفندق")
        btn2 = gr.Button("اعرض", variant="primary")
        plot = gr.Plot()
        prio_table = gr.Dataframe(label="ترتيب الأولويات (حجم × سلبية مع تصحيح العينات الصغيرة)")
        comp_table = gr.Dataframe(label="أكتر الشكاوى في الجانب الأول")
        notes = gr.Markdown(elem_classes="rtl")
        btn2.click(dashboard, hotel, [plot, prio_table, comp_table, notes])
    with gr.Tab("اسأل الوكيل"):
        q = gr.Textbox(label="سؤالك", rtl=True, value="ليه نزلاء فندق دار النعيم زعلانين وأصلح إيه الأول؟")
        btn3 = gr.Button("اسأل", variant="primary")
        answer = gr.Markdown(elem_classes="rtl")
        with gr.Accordion("خطوات الوكلاء (trace)", open=True):
            trace_md = gr.Markdown()
        btn3.click(ask, q, [answer, trace_md])
        if SAVED_RUNS:
            gr.Markdown("### أمثلة محفوظة (saved runs)", elem_classes="rtl")
            saved = gr.Dropdown(list(SAVED_RUNS), value=None, label="اختار مثال محفوظ")   # no preselection, so example 1 fires .change
            saved.change(show_saved, saved, [answer, trace_md])

if __name__ == "__main__":
    on_notebook_host = any(k in os.environ for k in ["KAGGLE_KERNEL_RUN_TYPE", "COLAB_RELEASE_TAG"])
    demo.queue().launch(share=args.share or on_notebook_host, server_port=args.port)

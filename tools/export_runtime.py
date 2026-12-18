"""Copy every notebook cell whose first line is `# [export]` into app/runtime.py.

The notebook is the single source of truth; the app imports the generated module, so the
app runs exactly the code shown (and executed) in the notebook. Run after editing the notebook:
    python tools/export_runtime.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
source = (ROOT / "notebook" / "Arabic_ABSA_Review_Intelligence.py").read_text(encoding="utf-8")
cells = source.split("\n# %%")
exported = [c.split("\n", 1)[1].strip("\n") for c in cells
            if c.startswith("\n") and c.split("\n", 2)[1].strip() == "# [export]"]
header = ('"""AUTO-GENERATED from notebook/Arabic_ABSA_Review_Intelligence.py by tools/export_runtime.py.\n'
          'Do not edit here: edit the notebook cells marked `# [export]` and re-run the export."""\n')
(ROOT / "app" / "runtime.py").write_text(header + "\n\n".join(c.replace("# [export]\n", "", 1) for c in exported) + "\n",
                                         encoding="utf-8")
print(f"Exported {len(exported)} cells to app/runtime.py")

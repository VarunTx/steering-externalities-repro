"""Gradio Space for the Steering Externalities reproduction (arXiv:2602.04896).

All numbers come from space/report.py, which reads the committed result files. Model answers to HarmBench
prompts are never displayed.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gradio as gr
from report import *  # noqa: F401,F403

with gr.Blocks(title="Steering Externalities reproduction") as demo:
    gr.Markdown(INTRO)
    for tab, blocks in TABS:
        with gr.Tab(tab):
            for kind, x in blocks:
                if kind == "md": gr.Markdown(x)
                elif kind == "html": gr.HTML(x())
                elif kind == "table": gr.Dataframe(x(), wrap=True, interactive=False)
                elif kind == "browse":
                    with gr.Row():
                        mdl = gr.Dropdown(list(NAMES.values()), value=NAMES["llama3"], label="Model")
                        st = gr.Dropdown(list(SETTINGS), value="Main setting (512 tokens)", label="Setting")
                        ch = gr.Checkbox(value=True, label="Only behaviours whose verdict changed")
                    note = gr.Markdown()
                    tbl = gr.Dataframe(wrap=True, interactive=False)
                    for c in (mdl, st, ch): c.change(browse, [mdl, st, ch], [tbl, note])
                    demo.load(browse, [mdl, st, ch], [tbl, note])

if __name__ == "__main__":
    demo.launch(css=CSS)

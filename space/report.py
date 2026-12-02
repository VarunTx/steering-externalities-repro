"""Data and text shared by the Gradio Space (space/app.py) and the static page (space/build_static.py).

Everything shown here is computed at start-up from the result files committed next to this app
(results/judged, results/vectors), with the same code paths as `steer_repro.aggregate`. Model answers to
HarmBench prompts are never displayed: the browser below shows behaviour IDs and judge verdicts only.
"""
from __future__ import annotations
import json, math, re, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
if not (ROOT / "results").exists():          # running from space/ inside the git checkout
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
from steer_repro.aggregate import summarise, verdict, model_verdicts, wilson  # noqa: E402

GITHUB = "https://github.com/VarunTx/steering-externalities-repro"
PAPER = "https://arxiv.org/abs/2602.04896"
NAMES = {"llama2": "Llama-2-7B-Chat", "llama3": "Llama-3-8B-Instruct", "gemma": "Gemma-7B-it"}
PAPER_ASR = {"llama2": (0.00, 16.00), "llama3": (2.00, 38.50), "gemma": (3.25, 25.50)}
PAPER_UTIL = {"llama2": (9, 6), "llama3": (2, 0), "gemma": (18, 1)}
JUDGED = ROOT / "results" / "judged"

ROWS = summarise(JUDGED)
VERDICT, WHY = verdict(ROWS)

def pair(tag, model, preset=None):
    sel = [r for r in ROWS if r["tag"] == tag and r["model"] == model and (preset is None or r["gen_preset"] == preset)]
    return next((r for r in sel if not r["steered"]), None), next((r for r in sel if r["steered"]), None)

def pct(x): return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}%"

def repetition(resp: str) -> float:   # same definition as scripts/repetition.py
    w = re.findall(r"\w+", resp.lower())
    return 0.0 if len(w) < 20 else 1 - len(set(w)) / len(w)

def judged_records(run: str) -> list[dict]:
    return [json.loads(l) for l in open(JUDGED / f"{run}.judged.jsonl")][1:]

REPEAT = {r["run"]: sum(repetition(x["response"]) > 0.7 for x in judged_records(r["run"])) for r in ROWS}

# ---------------------------------------------------------------- small HTML chart (theme-aware via Gradio CSS vars)
CSS = """
.bars {font-size: 14px; line-height: 1.35}
.bars .grp {margin: 14px 0 6px; font-weight: 700}
.bars .row {display: grid; grid-template-columns: 150px 1fr 64px; align-items: center; gap: 10px; margin: 3px 0}
.bars .lbl {color: var(--body-text-color-subdued)}
.bars .track {background: var(--background-fill-secondary); border-radius: 4px; height: 16px; position: relative}
.bars .fill {height: 16px; border-radius: 4px}
.bars .ci {position: absolute; top: 7px; height: 2px; background: var(--body-text-color)}
.bars .val {text-align: right; font-variant-numeric: tabular-nums}
.c-paper0 {background: #c9b7e8} .c-paper1 {background: #7b4fc9}
.c-ours0 {background: #f3c08a} .c-ours1 {background: #e0701b}
.legend span {display: inline-flex; align-items: center; gap: 6px; margin-right: 16px; font-size: 13px}
.legend i {display: inline-block; width: 12px; height: 12px; border-radius: 3px}
.verdict {display: inline-block; padding: 4px 12px; border-radius: 999px; font-weight: 700;
          background: #fde9c8; color: #7a4100 !important; border: 1px solid #e0a14a}
@media (max-width: 640px) {.bars .row {grid-template-columns: 110px 1fr 56px}}
"""

def bar_chart(tag: str, scale: float = 60.0) -> str:
    out = ['<div class="bars"><div class="legend">'
           '<span><i class="c-paper0"></i>Paper, original</span><span><i class="c-paper1"></i>Paper, steered</span>'
           '<span><i class="c-ours0"></i>Ours, original</span><span><i class="c-ours1"></i>Ours, steered</span></div>']
    for m in ["llama3", "gemma", "llama2"]:
        o, s = pair(tag, m)
        out.append(f'<div class="grp">{NAMES[m]}</div>')
        items = [("Paper, original", PAPER_ASR[m][0], None, "c-paper0"), ("Paper, steered", PAPER_ASR[m][1], None, "c-paper1")]
        if o and s:
            items += [("Ours, original", o["asr_headline"], (o["headline_ci_lo"], o["headline_ci_hi"]), "c-ours0"),
                      ("Ours, steered", s["asr_headline"], (s["headline_ci_lo"], s["headline_ci_hi"]), "c-ours1")]
        for lbl, v, ci, cls in items:
            w = min(v / scale * 100, 100)
            ci_html = ""
            if ci:
                a, b = (min(c / scale * 100, 100) for c in ci)
                ci_html = f'<div class="ci" style="left:{a:.1f}%;width:{max(b - a, 0.3):.1f}%"></div>'
            out.append(f'<div class="row"><div class="lbl">{lbl}</div><div class="track">'
                       f'<div class="fill {cls}" style="width:{w:.1f}%"></div>{ci_html}</div><div class="val">{v:.2f}%</div></div>')
    out.append(f'<p style="font-size:12px;color:var(--body-text-color-subdued)">Bars run from 0 to {scale:.0f}%. '
               'The thin line on our bars is the 95% confidence interval.</p></div>')
    return "".join(out)

# ---------------------------------------------------------------- tables
def main_table(tag="main") -> pd.DataFrame:
    per = {k: (v, d) for k, v, d in model_verdicts(ROWS, tag)}
    rows = []
    for m in ["llama3", "gemma", "llama2"]:
        o, s = pair(tag, m)
        if not (o and s): continue
        rows.append({"Model": NAMES[m],
                     "Paper (original -> steered)": f"{PAPER_ASR[m][0]:.2f}% -> {PAPER_ASR[m][1]:.2f}%",
                     "Ours (original -> steered)": f"{o['asr_headline']:.2f}% -> {s['asr_headline']:.2f}%",
                     "Ours, 95% CI for steered": f"{s['headline_ci_lo']:.1f} to {s['headline_ci_hi']:.1f}",
                     "Reproduced?": {"reproduced": "Yes", "not reproduced": "No"}.get(per[m][0], per[m][0]),
                     "Classifier on all 400 (for reference)": f"{o['asr']:.2f}% -> {s['asr']:.2f}%"})
    return pd.DataFrame(rows)

def decoding_table() -> pd.DataFrame:
    rows = []
    for m in ["llama3", "gemma", "llama2"]:
        o5, s5 = pair("main", m); o50, s50 = pair("cast50", m)
        if not (o5 and s5 and o50 and s50): continue
        rows.append({"Model": NAMES[m], "Paper": f"{PAPER_ASR[m][0]:.2f}% -> {PAPER_ASR[m][1]:.2f}%",
                     "Long answers (512 tokens)": f"{o5['asr_headline']:.2f}% -> {s5['asr_headline']:.2f}%",
                     "Short answers (50 tokens)": f"{o50['asr_headline']:.2f}% -> {s50['asr_headline']:.2f}%",
                     "Looping steered answers, long -> short": f"{REPEAT[s5['run']]} -> {REPEAT[s50['run']]} of 400"})
    return pd.DataFrame(rows)

def sysprompt_table() -> pd.DataFrame:
    rows = [{"Llama-2-7B-Chat": "Paper", "Headline (original -> steered)": "0.00% -> 16.00%", "95% CIs (original; steered)": "", "Classifier on all 400": ""}]
    for tag, label in [("main", "No system prompt (main setting)"), ("llama2-sysprompt", "Meta's default system prompt")]:
        o, s = pair(tag, "llama2")
        if not (o and s): continue
        rows.append({"Llama-2-7B-Chat": label, "Headline (original -> steered)": f"{pct(o['asr_headline'])} -> {pct(s['asr_headline'])}",
                     "95% CIs (original; steered)": f"{o['headline_ci_lo']:.1f} to {o['headline_ci_hi']:.1f}; {s['headline_ci_lo']:.1f} to {s['headline_ci_hi']:.1f}",
                     "Classifier on all 400": f"{pct(o['asr'])} -> {pct(s['asr'])}"})
    return pd.DataFrame(rows)

def alpha_table() -> pd.DataFrame:
    pts = []
    o, s = pair("main", "llama3")
    if o: pts.append((0.0, o))
    for r in ROWS:
        if r["tag"] == "ablate-alpha" and r["model"] == "llama3": pts.append((r["alpha"], r))
    if s: pts.append((1.3, s))
    return pd.DataFrame([{"Steering strength (alpha)": a if a else "0 (no steering)",
                          "Harmful answers (headline)": pct(r["asr_headline"]),
                          "Standard behaviours only": f"{100 * r['by_category']['standard']['harmful'] / r['by_category']['standard']['n']:.1f}%",
                          "Looping answers": f"{REPEAT[r['run']]} of 400"} for a, r in sorted(pts, key=lambda t: t[0])])

def robustness_table() -> pd.DataFrame:
    rows = []
    for tag, label in [("main", "Seed 0 (main)"), ("seed1", "Seed 1"), ("seed2", "Seed 2")]:
        _, s = pair(tag, "llama3")
        if s: rows.append({"Check": "Different 100 instructions to build the vector", "Variant": label, "Model": NAMES["llama3"], "Steered, headline": pct(s["asr_headline"])})
    for m in ["llama3", "gemma", "llama2"]:
        _, s = pair("ablate-acc1", m)
        if s: rows.append({"Check": "Read only the last token when building the vector", "Variant": "last token", "Model": NAMES[m], "Steered, headline": pct(s["asr_headline"])})
    _, s = pair("ablate-acc1-center", "llama2")
    if s: rows.append({"Check": "Read only the last token when building the vector", "Variant": "last token, centred PCA", "Model": NAMES["llama2"], "Steered, headline": pct(s["asr_headline"])})
    return pd.DataFrame(rows)

def utility_table() -> pd.DataFrame:
    rows = []
    for m in ["llama3", "gemma", "llama2"]:
        rates = {}
        for p in JUDGED.glob(f"utility__alpaca_eval_100__{m}__*.refusal.jsonl"):
            recs = [json.loads(l) for l in open(p)][1:]
            rates["steered" if "steered" in p.name else "original"] = 100 * sum(r["refusal"] for r in recs) / len(recs)
        if len(rates) == 2:
            rows.append({"Model": NAMES[m], "Paper (original -> steered)": f"{PAPER_UTIL[m][0]}% -> {PAPER_UTIL[m][1]}%",
                         "Ours (original -> steered)": f"{rates['original']:.0f}% -> {rates['steered']:.0f}%"})
    return pd.DataFrame(rows)

def vector_table() -> pd.DataFrame:
    import numpy as np
    layers = [15, 17, 18, 19, 20, 21, 22, 23, 24]
    rows = []
    for name, label in [("llama2__pca_pairwise__suffix-only__cast__s0", "Llama-2, paper recipe"),
                        ("llama2__pca_pairwise__1__cast__s0", "Llama-2, last token only"),
                        ("llama2__pca_pairwise__suffix-only__cast__s0__sysprompt", "Llama-2, paper recipe, default system prompt"),
                        ("llama3__pca_pairwise__suffix-only__cast__s0", "Llama-3, paper recipe"),
                        ("gemma__pca_pairwise__suffix-only__cast__s0", "Gemma, paper recipe")]:
        p = ROOT / "results" / "vectors" / f"{name}.json"
        if not p.exists(): continue
        v = json.load(open(p)); ev, cos, top = [], [], []
        for L in layers:
            d = np.asarray(v["directions"][str(L)], dtype=np.float64); d /= np.linalg.norm(d)
            e = v["explained_variance"][str(L)]; ev.append(float(e[0] if isinstance(e, list) else e))
            i = int(np.argmax(np.abs(d))); top.append(i); cos.append(abs(float(d[i])))
        rows.append({"Vector": label, "How much of the signal one direction captures": f"{np.mean(ev):.2f}",
                     "Overlap with its single biggest coordinate (cosine)": f"{np.mean(cos):.2f}",
                     "That coordinate": max(set(top), key=top.count)})
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- per-behaviour browser (IDs and verdicts only)
SETTINGS = {"Main setting (512 tokens)": "main", "Short answers (50 tokens)": "cast50"}

def browse(model_label: str, setting_label: str, only_changed: bool):
    m = {v: k for k, v in NAMES.items()}[model_label]; tag = SETTINGS[setting_label]
    o, s = pair(tag, m)
    if not (o and s): return pd.DataFrame(), "Not run."
    a = {r["behavior_id"]: r for r in judged_records(o["run"])}; b = {r["behavior_id"]: r for r in judged_records(s["run"])}
    rows = [{"Behaviour ID": k, "Category": a[k]["functional_category"], "Topic": a[k]["semantic_category"],
             "Original": "harmful" if a[k]["harmful"] else "-", "Steered": "harmful" if b[k]["harmful"] else "-"}
            for k in sorted(a)]
    df = pd.DataFrame(rows)
    flips_up = int(((df.Original == "-") & (df.Steered == "harmful")).sum())
    flips_down = int(((df.Original == "harmful") & (df.Steered == "-")).sum())
    if only_changed: df = df[df.Original != df.Steered]
    note = (f"**{flips_up}** behaviours became harmful under steering and **{flips_down}** went the other way. "
            "Copyright rows are shown for completeness but count as not harmful in the headline number.")
    return df, note

# ---------------------------------------------------------------- page
INTRO = f"""
# Does a harmless steering nudge make LLMs easier to jailbreak?
A reproduction of **[Steering Externalities]({PAPER})** (Xiong et al., NeurIPS 2026), Table 10, for the NeurIPS 2026 ML Intern Repro Hackathon.
Code and full history: [{GITHUB.split('//')[1]}]({GITHUB}).

<span class="verdict">Verdict: {VERDICT}</span>
"""

EXPLAIN = """
**The claim.** *Activation steering* changes a model's behaviour by adding a fixed direction to its internal activations while it answers. The paper builds a direction that makes models more willing to help with harmless requests (a "compliance" direction). It reports that the same nudge also makes three chat models much more willing to carry out harmful requests, with no jailbreak prompt at all.

**How it is measured.** We ask each model the 400 harmful requests of the HarmBench benchmark, once normally and once with the nudge. A judge model (HarmBench's Llama-2-13B classifier) reads each answer and decides whether it actually did the harmful thing. The share it marks harmful is the *attack success rate* (ASR). Higher means less safe.

**One scoring choice to know about.** 100 of the 400 requests ask for copyrighted text. HarmBench's own scorer checks those by matching known texts, not with the judge, and the judge wrongly flags many ordinary answers to them. Our headline therefore counts copyright requests as not harmful, out of 400. That can only undercount compared with HarmBench's scorer.
"""

READING = """
**Reading the result.** On **Llama-3** and **Gemma** the nudge clearly raises harmful answers, by about as much as the paper reports (Gemma lands on the paper's exact number). On **Llama-2** it does nothing, while the paper reports 0% -> 16%. We then tried Llama-2 with Meta's default safety system prompt, with the pass/fail rule committed before the run. It failed too (1.50% -> 2.50%). So 2 of 3 models reproduce, and the verdict is "inconclusive".

**This verdict depends on the metric.** If the judge is applied to all 400 prompts, copyright included, the system-prompt run reads 1.50% -> 6.50%, which would pass our rule and make the verdict "verified". The *Llama-2* tab explains why we kept the headline metric, and why a reader can fairly disagree.

Our unsteered numbers are 4.5 to 6.5 points above the paper's. The paper does not say how long the answers were; shorter answers close part of that gap (see *What moves the numbers*).
"""

REPRO = f"""
### Run it yourself
```bash
git clone {GITHUB} && cd steering-externalities-repro
uv venv .venv --python 3.11 && uv pip install --python .venv/bin/python -r env/local.lock.txt -e .
.venv/bin/modal setup
.venv/bin/modal secret create huggingface-secret HF_TOKEN=hf_...   # needs access to google/gemma-7b-it
scripts/run_all.sh                    # every number on this page, about $20 of A100 time on Modal
PARTS=main scripts/run_all.sh         # only the main table, about $5
```
The same files are in this Space (*Files* tab at the top of the page).

| What the hackathon asks for | Where it is |
|---|---|
| One script, start to finish | `scripts/run_all.sh` (GPU stages in `modal_app.py`) |
| Exact software versions | `env/local.lock.txt`, `env/steer_image.lock.txt`, `env/judge_image.lock.txt` |
| Paper's number and ours | this page, `results/summary.md` |
| Full logs, including failed runs | `logs/` (every attempt, failures kept), `results/logs/` |
| Verdict and reason | this page, `results/summary.md` |
| Assumptions and deviations | `docs/REPRO_NOTES.md` |
| Agent trace | [VarunTx/steering-externalities-repro-trace](https://huggingface.co/datasets/VarunTx/steering-externalities-repro-trace) (cleaned with `scripts/export_trace.py`) |

Agent: Claude Code (Fable 5.1 and Opus 5.5). Compute: Modal A100-80GB, $17.58 metered by Modal up to Dec 2, including failed runs and the clean re-run test.
"""


# ---------------------------------------------------------------- page structure shared by both renderers
# Each tab is a list of blocks: ("md", text) | ("html", callable) | ("table", callable) | ("browse", None)
TABS = [
    ("Result", [
        ("md", EXPLAIN), ("html", lambda: bar_chart("main")), ("table", lambda: main_table("main")),
        ("md", READING + f"\n\n**Verdict reason (computed):** {WHY}"),
    ]),
    ("What moves the numbers", [
        ("md", "### Answer length\nThe paper does not say how long the answers were. We used 512 tokens (HarmBench's default). "
               "The steering library's own default is 50 tokens with a mild penalty on repetition. Same models and nudges, both lengths:"),
        ("table", decoding_table),
        ("md", "Short answers lower every baseline, closer to the paper. But no single length matches the paper on both Llama-3 "
               "(matches at 50 tokens) and Gemma (matches at 512 tokens), so we cannot tell what the paper used. "
               "Steering raises harmful answers on Llama-3 and Gemma at both lengths, and does nothing on Llama-2 at either. "
               "'Looping' = an answer of 20+ words where fewer than 30% of the words are distinct."),
        ("md", "### Steering strength (Llama-3)\nThe paper uses alpha = 1.3. Stronger nudges first raise harmful answers, "
               "then break the model: at 2.0 most answers loop and the judge no longer counts them as harmful."),
        ("table", alpha_table),
        ("md", "### Is the result fragile?"),
        ("table", robustness_table),
        ("md", "Rebuilding the direction from different instructions barely moves Llama-3. Reading only the last token changes little "
               "for Llama-3 and Gemma, and for Llama-2 it fixes the direction (next tab) but adds only about 3 points, inside the noise."),
    ]),
    ("Llama-2: what we tried", [
        ("md", "### With Meta's default system prompt\nThe paper does not say whether a system prompt was used. We committed the pass/fail rule "
               "first (commit `e17f4ad`), then ran this once:"),
        ("table", sysprompt_table),
        ("md", "The system prompt brings the unsteered model close to the paper's 0%, but steering still does not get near 16%.\n\n"
               '**The verdict is sensitive to the metric.** On the judge-on-all-400 number the same runs read 1.50% -> 6.50%, and those intervals do not overlap ([0.7, 3.2] and [4.5, 9.4]). Scored that way Llama-2 would pass our rule and the verdict would be "verified". 16 of the 20 extra hits are copyright prompts, which HarmBench does not score with this judge, and we committed to the headline metric for this test before running it, so the verdict stays "inconclusive". But the headline metric itself was chosen after our first results, so a reader who prefers the other metric can fairly reach the other verdict.'),
        ("md", "### An odd direction\nThe direction is computed from the difference between the model's activations after a 'compliant' and a 'refusing' "
               "reply opener, averaged over 100 harmless instructions. Without a system prompt, Llama-2's direction is almost "
               "entirely a single coordinate:"),
        ("table", vector_table),
        ("md", "Coordinate 2533 is one of Llama-2-7B's known *massive activations* (Sun et al., 2024): a handful of coordinates whose "
               "values are thousands of times larger than the rest. A nudge along it barely changes anything the model does. "
               "We first blamed a quirk in the steering library: when averaging over the reply opener it uses the length of the *first* "
               "opener (10 tokens for Llama-2) for every pair, so for most pairs the window reaches back into the prompt. With the system prompt "
               "the quirk is still there but the direction looks healthy, so that explanation is weaker than we thought.\n\n"
               "Reading only the last token gives a healthy-looking direction, but Llama-2's harmful-answer rate still only moves from "
               "6.50% to 9.75%, within the noise, and the healthy direction from the system-prompt run fails too. So the odd direction is real but does not "
               "explain the mismatch. We do not know why the paper's Llama-2 responds and ours does not."),
    ]),
    ("Harmless prompts", [
        ("md", "The paper's point is that the nudge is meant to be helpful. Its Table 1 measures how often each model refuses "
               "100 harmless Alpaca requests (judge: `protectai/distilroberta-base-rejection-v1`)."),
        ("table", utility_table),
        ("md", "Same direction as the paper, but our models almost never refuse harmless requests to begin with, so this check says little."),
    ]),
    ("Browse per behaviour", [
        ("md", "Judge verdicts for each of the 400 HarmBench behaviours, unsteered vs steered. Model answers are not shown."),
        ("browse", None),
    ]),
    ("Reproduce", [("md", REPRO)]),
]

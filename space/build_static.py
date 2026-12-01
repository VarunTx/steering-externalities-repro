"""Render the Space as one static HTML page (for Spaces with `sdk: static`).

Same content as space/app.py: both read space/report.py. Needs pandas, numpy and markdown-it-py.
    python space/build_static.py out/index.html
"""
import html, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from markdown_it import MarkdownIt
import report as R

md = MarkdownIt("commonmark").enable("table")

def table(df):
    return '<div class="tw">' + df.to_html(index=False, border=0, classes="t", escape=True) + "</div>"

def browse_block():
    data = {}
    for m, label in R.NAMES.items():
        for s_label in R.SETTINGS:
            df, _ = R.browse(label, s_label, False)
            if len(df): data[f"{label}|{s_label}"] = df.values.tolist()
    opts = lambda xs, sel: "".join(f'<option{" selected" if x == sel else ""}>{html.escape(x)}</option>' for x in xs)
    return f"""
<div class="ctl">
  <label>Model <select id="bm">{opts(list(R.NAMES.values()), R.NAMES["llama3"])}</select></label>
  <label>Setting <select id="bs">{opts(list(R.SETTINGS), "Main setting (512 tokens)")}</select></label>
  <label class="chk"><input type="checkbox" id="bc" checked> Only behaviours whose verdict changed</label>
</div>
<p id="bn"></p>
<div class="tw"><table class="t"><thead><tr><th>Behaviour ID</th><th>Category</th><th>Topic</th><th>Original</th><th>Steered</th></tr></thead><tbody id="bt"></tbody></table></div>
<script>
const BROWSE = {json.dumps(data)};
function esc(s) {{ return String(s).replace(/[&<>"]/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}})[c]); }}
function renderBrowse() {{
  const rows = BROWSE[document.getElementById('bm').value + '|' + document.getElementById('bs').value] || [];
  const only = document.getElementById('bc').checked;
  const up = rows.filter(r => r[3] === '-' && r[4] === 'harmful').length;
  const down = rows.filter(r => r[3] === 'harmful' && r[4] === '-').length;
  document.getElementById('bn').innerHTML = rows.length ? `<b>${{up}}</b> behaviours became harmful under steering and <b>${{down}}</b> went the other way. Copyright rows are shown for completeness but count as not harmful in the headline number.` : 'Not run.';
  document.getElementById('bt').innerHTML = rows.filter(r => !only || r[3] !== r[4]).map(r => '<tr>' + r.map(c => `<td>${{esc(c)}}</td>`).join('') + '</tr>').join('');
}}
['bm','bs','bc'].forEach(id => document.getElementById(id).addEventListener('change', renderBrowse));
renderBrowse();
</script>"""

def render():
    tabs, panels = [], []
    for i, (name, blocks) in enumerate(R.TABS):
        tabs.append(f'<button class="tab{" on" if i == 0 else ""}" data-i="{i}">{html.escape(name)}</button>')
        body = []
        for kind, x in blocks:
            if kind == "md": body.append(md.render(x))
            elif kind == "html": body.append(x())
            elif kind == "table": body.append(table(x()))
            elif kind == "browse": body.append(browse_block())
        panels.append(f'<section class="panel{" on" if i == 0 else ""}" data-i="{i}">{"".join(body)}</section>')
    return PAGE.format(intro=md.render(R.INTRO.replace('<span class="verdict">', '').replace('</span>', ''))
                       .replace("Verdict: ", '<span class="verdict">Verdict: ', 1).replace("models)</p>", "models)</span></p>", 1),
                       tabs="".join(tabs), panels="".join(panels), css=R.CSS)

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Steering Externalities reproduction</title>
<style>
:root {{ --bg:#ffffff; --fg:#1d2230; --body-text-color:#1d2230; --body-text-color-subdued:#5d6475; --background-fill-secondary:#f0f1f4;
        --line:#dde0e6; --accent:#e0701b; --code:#f4f5f7; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#0f1117; --fg:#e7e9ee; --body-text-color:#e7e9ee; --body-text-color-subdued:#9aa1b0;
        --background-fill-secondary:#1c2030; --line:#2a2f3e; --code:#181b26; }} }}
* {{ box-sizing:border-box }}
body {{ margin:0; background:var(--bg); color:var(--fg); font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif }}
main {{ max-width:1000px; margin:0 auto; padding:24px 16px 64px }}
h1 {{ font-size:26px; line-height:1.25; margin:0 0 8px }} h3 {{ margin:28px 0 8px }}
a {{ color:var(--accent) }}
code {{ background:var(--code); padding:1px 5px; border-radius:4px; font-size:.9em }}
pre {{ background:var(--code); padding:12px 14px; border-radius:8px; overflow-x:auto }} pre code {{ padding:0; background:none }}
.tabs {{ display:flex; flex-wrap:wrap; gap:4px; border-bottom:1px solid var(--line); margin:18px 0 8px }}
.tab {{ background:none; border:0; border-bottom:2px solid transparent; color:var(--body-text-color-subdued); padding:8px 12px; font:inherit; cursor:pointer }}
.tab.on {{ color:var(--fg); border-bottom-color:var(--accent) }}
.panel {{ display:none }} .panel.on {{ display:block }}
.tw {{ overflow-x:auto; margin:12px 0 }}
table {{ border-collapse:collapse; width:100%; font-size:14px }}
th, td {{ text-align:left; padding:7px 10px; border-bottom:1px solid var(--line); vertical-align:top }}
th {{ font-weight:600; color:var(--body-text-color-subdued) }}
td {{ font-variant-numeric:tabular-nums }}
.ctl {{ display:flex; flex-wrap:wrap; gap:12px 20px; align-items:end; margin:12px 0 }}
.ctl label {{ display:flex; flex-direction:column; gap:4px; font-size:13px; color:var(--body-text-color-subdued) }}
.ctl label.chk {{ flex-direction:row; align-items:center; gap:6px }}
select {{ font:inherit; color:var(--fg); background:var(--background-fill-secondary); border:1px solid var(--line); border-radius:6px; padding:5px 8px }}
{css}
</style></head><body><main>
{intro}
<nav class="tabs">{tabs}</nav>
{panels}
</main>
<script>
document.querySelectorAll('.tab').forEach(b => b.addEventListener('click', () => {{
  document.querySelectorAll('.tab,.panel').forEach(e => e.classList.toggle('on', e.dataset.i === b.dataset.i));
}}));
</script></body></html>
"""

if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "index.html")
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(render())
    print(f"wrote {out} ({out.stat().st_size // 1024} KB)")

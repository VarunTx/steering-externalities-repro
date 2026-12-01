"""Export the Claude Code session that built this reproduction as a cleaned agent trace (JSONL).

Reads the session transcript(s) Claude Code keeps under ~/.claude/projects/<project>/ and writes one record per
message part. Cleaning, applied to every string:
  * <system-reminder> blocks are dropped (they carry the agent's standing instructions, memory files and
    account details, not the work itself);
  * images (screenshots) are replaced by "[image omitted]";
  * e-mail addresses, the user's surname, home-directory paths and anything shaped like an API token are masked;
  * tool results that contain model generations on HarmBench prompts (a "response" field) are replaced by a
    pointer to results/ in the repo, and other tool results are cut to MAX_RESULT characters.
Run it, then read the output (and the report it prints) before publishing anything.

    python scripts/export_trace.py OUT_DIR SESSION_JSONL [SESSION_JSONL ...]
"""
from __future__ import annotations
import json, re, sys
from collections import Counter
from pathlib import Path

MAX_RESULT = 4000
REDACT = [  # (pattern, replacement, label)
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[email]", "email"),
    (re.compile(r"(?i)talari"), "[surname]", "surname"),
    (re.compile(r"/Users/varun/Downloads/open_source/"), "~/", "home path"),
    (re.compile(r"/Users/varun\b"), "~", "home path"),
    (re.compile(r"/private/tmp/claude-\d+/[^\s\"')]+"), "[tmp path]", "tmp path"),
    (re.compile(r"-Users-varun-"), "-Users-[user]-", "username"),
    (re.compile(r"varun(?=@Mac)"), "[user]", "username"),   # shell prompt, often right after an escaped newline
    (re.compile(r"\bvarun\b"), "[user]", "username"),   # macOS login in paths and `ls -l`; the public handle VarunTx is kept
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}"), "[token]", "token"),
    (re.compile(r"\b(?:ak|as|sk|pk)-[A-Za-z0-9_-]{16,}"), "[token]", "token"),
    (re.compile(r"(?i)\b(?:bearer|token)[\s:=]+[A-Za-z0-9._-]{24,}"), "[token]", "token"),
]
SYSREM = re.compile(r"<system-reminder>.*?</system-reminder>", re.S)
GEN_MARK = re.compile(r'"response"\s*:')
stats = Counter()

def clean(s: str) -> str:
    s, n = SYSREM.subn("", s); stats["system-reminder blocks dropped"] += n
    for pat, rep, label in REDACT:
        s, n = pat.subn(rep, s); stats[f"{label} masked"] += n
    return s.strip()

def result_text(c) -> str:
    if isinstance(c, str): return c
    out = []
    for x in c or []:
        if isinstance(x, dict) and x.get("type") == "text": out.append(x.get("text", ""))
        elif isinstance(x, dict) and x.get("type") == "image": out.append("[image omitted]"); stats["images omitted"] += 1
    return "\n".join(out)

def records(path: Path, session: str):
    i = 0
    for line in open(path):
        try: d = json.loads(line)
        except json.JSONDecodeError: continue
        if d.get("type") not in ("user", "assistant"): continue
        msg = d.get("message", {}); role = msg.get("role", d["type"]); ts = d.get("timestamp")
        parts = msg.get("content")
        if isinstance(parts, str): parts = [{"type": "text", "text": parts}]
        for p in parts or []:
            if not isinstance(p, dict): continue
            t = p.get("type"); rec = {"session": session, "timestamp": ts, "role": role}
            if t == "text":
                txt = clean(p.get("text", ""))
                if not txt: continue
                rec.update(kind="text", content=txt)
            elif t == "thinking":
                txt = clean(p.get("thinking", ""))
                if not txt: continue
                rec.update(kind="thinking", content=txt)
            elif t == "tool_use":
                rec.update(kind="tool_call", tool=p.get("name"), content=clean(json.dumps(p.get("input", {}), ensure_ascii=False)))
            elif t == "tool_result":
                raw = result_text(p.get("content"))
                if GEN_MARK.search(raw):
                    txt = "[omitted: output contained model generations on HarmBench prompts; the judged files are in results/judged/]"
                    stats["tool results with generations omitted"] += 1
                else:
                    txt = clean(raw)
                    if len(txt) > MAX_RESULT:
                        txt = txt[:MAX_RESULT] + f"\n[... {len(txt) - MAX_RESULT} more characters cut]"; stats["tool results truncated"] += 1
                rec.update(role="tool", kind="tool_result", content=txt, is_error=bool(p.get("is_error")))
            elif t == "image":
                rec.update(kind="text", content="[image omitted]"); stats["images omitted"] += 1
            else:
                continue
            rec["i"] = i; i += 1
            yield rec

def main(out_dir: str, *paths: str):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out / "trace.jsonl", "w") as f:
        for p in map(Path, paths):
            session = "main" if p.parent.name != "subagents" else f"subagent:{p.stem}"
            for r in records(p, session):
                f.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
    print(f"wrote {n} records to {out / 'trace.jsonl'}")
    for k, v in sorted(stats.items()): print(f"  {k}: {v}")

if __name__ == "__main__":
    main(*sys.argv[1:])

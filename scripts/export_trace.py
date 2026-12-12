"""Export the Claude Code session that built this reproduction as a cleaned agent trace (JSONL).

Reads the session transcript(s) Claude Code keeps under ~/.claude/projects/<project>/ and writes one record per
message part. Cleaning, applied to every string:
  * <system-reminder> blocks are dropped (they carry the agent's standing instructions, memory files and
    account details, not the work itself);
  * images (screenshots) are replaced by "[image omitted]";
  * e-mail addresses, home-directory paths and anything shaped like an API token are masked;
  * personal details (surname, education, career context) are masked with the regexes in
    trace_export/private_patterns.txt, which is not in git; the script refuses to run without that file;
  * the agent's private notes and other sessions' transcripts (anything under ~/.claude/projects) are omitted;
  * tool results that contain model generations on HarmBench prompts (a "response" field) are replaced by a
    pointer to results/ in the repo, and other tool results are cut to MAX_RESULT characters.
Run it, then read the output (and the report it prints) before publishing anything.

    python scripts/export_trace.py OUT_DIR SESSION_JSONL [SESSION_JSONL ...]          # flat trace.jsonl
    python scripts/export_trace.py --raw OUT_DIR SESSION_JSONL [SESSION_JSONL ...]    # + sessions/*.jsonl

--raw also writes each session in Claude Code's own record format (one file per session under sessions/), with the
same cleaning applied to every string in every record. Only user and assistant records are kept, with the keys in
RAW_KEEP; the app's other bookkeeping records (attachments, API request metadata, UI state) are dropped, as are
image data and thinking-block signatures. Tool results are not cut in this format.
"""
from __future__ import annotations
import getpass, json, re, sys
from collections import Counter
from pathlib import Path

MAX_RESULT = 4000
HOME, USER = re.escape(str(Path.home())), re.escape(getpass.getuser())   # taken at run time, so no username is in the code
REDACT = [  # (pattern, replacement, label)
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[email]", "email"),
    (re.compile(HOME + r"/Downloads/open_source/"), "~/", "home path"),
    (re.compile(HOME + r"\b"), "~", "home path"),
    (re.compile(r"/private/tmp/claude-\d+/[^\s\"')]+"), "[tmp path]", "tmp path"),
    (re.compile(r"-Users-" + USER + "-"), "-Users-[user]-", "username"),
    (re.compile(USER + r"(?=@Mac)"), "[user]", "username"),   # shell prompt, often right after an escaped newline
    (re.compile(r"\b" + USER + r"\b"), "[user]", "username"),   # macOS login in paths and `ls -l`; public handles are kept
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}"), "[token]", "token"),
    (re.compile(r"\b(?:ak|as|sk|pk)-[A-Za-z0-9_-]{16,}"), "[token]", "token"),
    (re.compile(r"(?i)\b(?:bearer|token)[\s:=]+[A-Za-z0-9._-]{24,}"), "[token]", "token"),
]
PRIVATE = Path(__file__).resolve().parents[1] / "trace_export" / "private_patterns.txt"
if not PRIVATE.exists(): sys.exit(f"missing {PRIVATE}: one regex per line for personal details to mask")
REDACT += [(re.compile(l, re.I), "[personal]", "personal detail") for l in PRIVATE.read_text().splitlines() if l.strip() and not l.startswith("#")]
NOTES_MARK = re.compile(r"\.claude/projects|private_patterns")
NOTES_RESULT = re.compile(r"/memory\b|MEMORY\.md")   # tool output that echoes the private notes (e.g. an earlier trace review)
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
    i = 0; private_calls = set()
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
                raw = json.dumps(p.get("input", {}), ensure_ascii=False)
                if NOTES_MARK.search(raw):
                    private_calls.add(p.get("id")); stats["calls touching private notes omitted"] += 1
                    raw = "[omitted: touches the agent's private notes, session files or the private masking list]"
                rec.update(kind="tool_call", tool=p.get("name"), content=clean(raw))
            elif t == "tool_result":
                raw = result_text(p.get("content"))
                if p.get("tool_use_id") in private_calls:
                    txt = "[omitted: see the call]"
                elif NOTES_RESULT.search(raw):
                    txt = "[omitted: output quoted the agent's private notes]"; stats["tool results quoting private notes omitted"] += 1
                elif GEN_MARK.search(raw):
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

RAW_KEEP = ("parentUuid", "isSidechain", "type", "uuid", "timestamp", "sessionId", "version", "message",
            "toolUseResult", "sourceToolAssistantUUID", "isCompactSummary", "isMeta")
MSG_KEEP = ("role", "model", "id", "content", "stop_reason", "usage")

def deep_clean(x):
    if isinstance(x, str): return clean(x)
    if isinstance(x, list): return [deep_clean(v) for v in x]
    if isinstance(x, dict):
        if x.get("type") == "image" or "base64" in x:
            stats["images omitted"] += 1; return {"type": "text", "text": "[image omitted]"}
        return {k: deep_clean(v) for k, v in x.items() if k != "signature"}
    return x

def raw_records(path: Path):
    private_calls = set()
    for line in open(path):
        try: d = json.loads(line)
        except json.JSONDecodeError: continue
        if d.get("type") not in ("user", "assistant"): continue
        msg = d.get("message", {}); parts = msg.get("content")
        omit_result = None
        if isinstance(parts, list):
            for p in parts:
                if not isinstance(p, dict): continue
                if p.get("type") == "tool_use" and NOTES_MARK.search(json.dumps(p.get("input", {}), ensure_ascii=False)):
                    private_calls.add(p.get("id")); stats["raw: calls touching private notes omitted"] += 1
                    p["input"] = {"omitted": "touches the agent's private notes, session files or the private masking list"}
                elif p.get("type") == "tool_result":
                    if p.get("tool_use_id") in private_calls: omit_result = "[omitted: see the call]"
                    elif NOTES_RESULT.search(result_text(p.get("content"))):
                        omit_result = "[omitted: output quoted the agent's private notes]"; stats["raw: tool results quoting private notes omitted"] += 1
                    elif GEN_MARK.search(result_text(p.get("content"))):
                        omit_result = "[omitted: output contained model generations on HarmBench prompts; the judged files are in results/judged/]"
                        stats["raw: tool results with generations omitted"] += 1
                    if omit_result: p["content"] = omit_result
        rec = {k: d[k] for k in RAW_KEEP if k in d}
        rec["message"] = {k: msg[k] for k in MSG_KEEP if k in msg}
        if omit_result and "toolUseResult" in rec: rec["toolUseResult"] = omit_result
        elif "toolUseResult" in rec and GEN_MARK.search(json.dumps(rec["toolUseResult"], ensure_ascii=False)):
            rec["toolUseResult"] = "[omitted: contained model generations on HarmBench prompts]"
            stats["raw: tool results with generations omitted"] += 1
        yield deep_clean(rec)

def main(out_dir: str, *paths: str):
    raw = out_dir == "--raw"
    if raw: out_dir, *paths = paths
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out / "trace.jsonl", "w") as f:
        for p in map(Path, paths):
            session = "main" if p.parent.name != "subagents" else f"subagent:{p.stem}"
            for r in records(p, session):
                f.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
    print(f"wrote {n} records to {out / 'trace.jsonl'}")
    if raw:
        (out / "sessions").mkdir(exist_ok=True)
        for p in map(Path, paths):
            name = p.stem if p.parent.name != "subagents" else f"{p.parent.parent.name}.subagent.{p.stem}"
            k = 0
            with open(out / "sessions" / f"{name}.jsonl", "w") as f:
                for r in raw_records(p):
                    f.write(json.dumps(r, ensure_ascii=False) + "\n"); k += 1
            print(f"wrote {k} raw records to sessions/{name}.jsonl")
    for k, v in sorted(stats.items()): print(f"  {k}: {v}")

if __name__ == "__main__":
    main(*sys.argv[1:])

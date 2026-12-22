#!/usr/bin/env python3
"""Evaluate the engine on eval/questions.jsonl.

  python eval/run_eval.py [--no-llm] [--model gemma3:4b] [--only clear,ambiguous,hard] [--baseline N]

Per question: the engine is asked cold (no remembered choices). When it
asks a clarifying question, the scripted `reply` answers it. The result is
compared with the gold SQL's rows: every gold column must appear among the
answer's columns with the same values (extra columns such as a name next to
an amount are fine; numbers match to within 0.05).

Reports execution accuracy by type, clarification precision and recall,
the share answered on the fast path, latency by path, peak memory and the
size of the built files. --baseline N also runs N questions through the
model with the whole schema in the prompt, the usual text-to-SQL setup, to
show what the pruned prompt saves.
"""
import argparse
import datetime as dt
import json
import os
import resource
import statistics
import sys
import tempfile
import time
import tracemalloc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from t2s.engine import Engine                     # noqa: E402
from t2s.llm import SYSTEM, build_prompt, extract_sql   # noqa: E402

TODAY = dt.date(2026, 12, 22)


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def col_equal(a, b):
    if len(a) != len(b):
        return False
    if all(_num(x) or x is None for x in a + b):
        sa = sorted(a, key=lambda x: (x is not None, x or 0))
        sb = sorted(b, key=lambda x: (x is not None, x or 0))
        return all((x is None and y is None) or (x is not None and y is not None and abs(x - y) <= max(0.05, 1e-6 * abs(y)))
                   for x, y in zip(sa, sb))
    return sorted(map(str, a)) == sorted(map(str, b))


def same_result(pred_rows, gold_rows):
    if not gold_rows or gold_rows == [(None,)]:
        return not pred_rows or all(all(v in (None, 0, 0.0) for v in r) for r in pred_rows)
    if len(pred_rows) != len(gold_rows):
        return False
    pcols, gcols = list(zip(*pred_rows)), list(zip(*gold_rows))
    used = set()
    for g in gcols:
        hit = next((i for i, p in enumerate(pcols) if i not in used and col_equal(list(p), list(g))), None)
        if hit is None:
            return False
        used.add(hit)
    return True


def tie_ok(pred_rows, gold_sql, db):
    """A top-N whose last places are tied has several right answers. Accept
    the prediction if its rows all appear in the gold result without the
    LIMIT and its ranking values match the gold's."""
    import re
    m = re.search(r"\bLIMIT\s+(\d+)\s*$", gold_sql, re.I)
    if not m or not pred_rows:
        return False
    full = db.run(gold_sql[: m.start()], limit=5000)[1]
    top = full[: int(m.group(1))]
    if len(pred_rows) != len(top):
        return False
    pcols, fcols = list(zip(*pred_rows)), list(zip(*full))
    mapping = []
    for gi, g in enumerate(fcols):
        hit = next((i for i, p in enumerate(pcols) if i not in mapping and
                    all(any((_num(x) and _num(y) and abs(x - y) <= 0.05) or x == y for y in g) for x in p)), None)
        if hit is None:
            return False
        mapping.append(hit)
    rows = {tuple(round(v, 2) if isinstance(v, float) else v for v in r) for r in full}
    for r in pred_rows:
        proj = tuple(round(r[i], 2) if isinstance(r[i], float) else r[i] for i in mapping)
        if proj not in rows:
            return False
    rank = [list(c) for c in zip(*top) if all(_num(v) for v in c)]
    return all(any(col_equal(list(p), rc) for p in pcols) for rc in rank)


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def run(args):
    qs = [json.loads(l) for l in open(os.path.join(ROOT, "eval", args.file)) if l.strip()]
    if args.only:
        keep = set(args.only.split(","))
        qs = [q for q in qs if q["type"] in keep]
    prefs = os.path.join(tempfile.mkdtemp(), "prefs.json")
    tracemalloc.start()
    t0 = time.perf_counter()
    eng = Engine(os.path.join(ROOT, "data"), today=TODAY, use_llm=not args.no_llm, model=args.model, prefs_path=prefs,
                 prompt_mode=args.prompt)
    load_ms = (time.perf_counter() - t0) * 1000
    load_peak = tracemalloc.get_traced_memory()[1]
    gold_db = eng.db
    out = []
    for q in qs:
        eng.forget()
        asked, replies, engine_ms, path, note = [], list(q.get("reply", [])), 0.0, "", ""
        t = time.perf_counter()
        res = eng.ask(q["q"])
        engine_ms += (time.perf_counter() - t) * 1000
        while res.kind == "clarify" and len(asked) < 4:
            asked.append({"ask": res.ask, "options": [o for o, _p in res.options]})
            if not replies:
                note = "asked but no scripted reply"
                break
            r = replies.pop(0)
            if eng._match_option(r) is None:
                note = f"reply {r!r} matched no option"
                break
            t = time.perf_counter()
            res = eng.ask(r)
            engine_ms += (time.perf_counter() - t) * 1000
        gold = gold_db.run(q["gold"], limit=1000)[2 - 1]
        ok = res.kind == "answer" and (same_result(res.rows, gold) or tie_ok(res.rows, q["gold"], gold_db))
        path = res.path or ""
        out.append({"id": q["id"], "type": q["type"], "q": q["q"], "ok": ok, "kind": res.kind, "path": path,
                    "asked": asked, "engine_ms": round(engine_ms, 2), "sql": res.sql, "error": res.error, "note": note,
                    "notes": res.notes, "model": {k: v for k, v in res.timings.items() if k.startswith("model")}})
        mark = "✓" if ok else "✗"
        print(f"{mark} [{q['type'][:5]:5}] {path:12} {engine_ms:9.1f} ms  asks={len(asked)}  {q['q']}"
              + (f"   ({res.error or note})" if not ok and (res.error or note) else ""), flush=True)
    cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return eng, out, {"load_ms": load_ms, "load_peak_mb": load_peak / 2**20, "peak_mb": peak / 2**20,
                      "maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}


def summarize(out, mem):
    s = {}
    for t in ("clear", "ambiguous", "hard", "all"):
        xs = [r for r in out if t == "all" or r["type"] == t]
        if xs:
            s[f"acc_{t}"] = (sum(r["ok"] for r in xs), len(xs))
    asked = [r for r in out if r["asked"]]
    amb = [r for r in out if r["type"] == "ambiguous"]
    s["clarify_recall"] = (sum(1 for r in amb if r["asked"]), len(amb))
    s["clarify_precision"] = (sum(1 for r in asked if r["type"] == "ambiguous"), len(asked))
    s["over_asked"] = [r["q"] for r in asked if r["type"] != "ambiguous"]
    s["fast_share"] = (sum(1 for r in out if r["path"].startswith("fast")), len(out))
    for p in ("fast", "model"):
        ms = [r["engine_ms"] for r in out if r["path"].startswith(p) and r["kind"] == "answer"]
        if ms:
            s[f"{p}_ms"] = {"n": len(ms), "p50": round(pct(ms, 50), 2), "p95": round(pct(ms, 95), 2),
                            "max": round(max(ms), 2)}
    ptoks = [r["model"].get("model_prompt_tokens") for r in out if r["model"].get("model_prompt_tokens")]
    if ptoks:
        s["model_prompt_tokens"] = {"median": statistics.median(ptoks), "max": max(ptoks)}
    s.update({k: round(v, 2) for k, v in mem.items()})
    data = os.path.join(ROOT, "data")
    s["files_kib"] = {f: round(os.path.getsize(os.path.join(data, f)) / 1024, 1)
                      for f in ("erp.sqlite", "catalog.pkl", "index.pkl")}
    return s


def baseline(eng, qs, n, model):
    """The usual setup: the whole schema in the prompt, no linking, no facts."""
    from t2s.llm import Ollama
    lex = eng.idx.lexicon
    tables = [t for t in eng.cat.tables if t not in set(lex.get("exclude_tables", []))]
    o = Ollama(model, timeout=900)
    rows = []
    pick = [q for q in qs if q["type"] == "clear"][: n // 2] + [q for q in qs if q["type"] == "hard"][: n - n // 2]
    for q in pick:
        prompt = build_prompt(eng.cat, tables, set(), [], q["q"], TODAY, [])
        o.ensure()
        import urllib.request
        body = {"model": model, "prompt": prompt, "system": SYSTEM, "stream": False, "keep_alive": "15m",
                "options": {"temperature": 0, "num_ctx": 16384, "num_predict": 320, "num_gpu": 0}}
        t = time.perf_counter()
        req = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as r:
            res = json.loads(r.read())
        wall = time.perf_counter() - t
        sql = extract_sql(res.get("response", ""))
        try:
            got = eng.db.run(sql, limit=1000)[1]
            gold = eng.db.run(q["gold"], limit=1000)[1]
            ok = same_result(got, gold)
        except Exception as e:
            ok, sql = False, f"{sql}  -- {e}"
        rows.append({"q": q["q"], "type": q["type"], "ok": ok, "wall_s": round(wall, 1),
                     "prompt_tokens": res.get("prompt_eval_count"), "sql": sql})
        print(f"  baseline {'✓' if ok else '✗'} {wall:6.1f} s  {res.get('prompt_eval_count')} prompt tokens  {q['q']}",
              flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--model", default="gemma3:4b")
    ap.add_argument("--only")
    ap.add_argument("--prompt", default="pruned", choices=["pruned", "cached"],
                    help="slow-path prompt: linked tables only, or the whole schema as a cached fixed prefix")
    ap.add_argument("--file", default="questions.jsonl", help="questions file in eval/ (heldout.jsonl: written after tuning)")
    ap.add_argument("--baseline", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    eng, out, mem = run(a)
    s = summarize(out, mem)
    print(json.dumps(s, indent=1, ensure_ascii=False))
    res = {"summary": s, "results": out}
    if a.baseline:
        qs = [json.loads(l) for l in open(os.path.join(ROOT, "eval", "questions.jsonl")) if l.strip()]
        res["baseline"] = baseline(eng, qs, a.baseline, a.model)
    tag = "" if a.file == "questions.jsonl" else "_" + a.file.split(".")[0]
    path = a.out or os.path.join(ROOT, "eval", f"results{tag}_{'fast' if a.no_llm else 'full'}.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False, default=str)
    print("wrote", path)
    if eng.model:
        eng.model.stop()


if __name__ == "__main__":
    main()

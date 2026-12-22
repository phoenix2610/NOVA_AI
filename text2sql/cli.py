#!/usr/bin/env python3
"""Ask the factory ERP questions in plain English.

  python cli.py                         interactive
  python cli.py "sales last month"      one question (answer the follow-up on stdin)
  options: --no-llm  --model NAME  --today YYYY-MM-DD  --sql (show SQL)  --no-clarify
  in the prompt:  :forget  (drop remembered choices)   :sql  (toggle SQL)   :quit
"""
import argparse
import datetime as dt
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from t2s.engine import Engine, inr   # noqa: E402


def fmt(v):
    if isinstance(v, float):
        return inr(v) if abs(v) >= 1000 else f"{v:.2f}".rstrip("0").rstrip(".")
    return "" if v is None else str(v)


def table(cols, rows, width=28):
    cells = [[fmt(v)[:width] for v in r] for r in rows]
    w = [max([len(c)] + [len(r[i]) for r in cells]) for i, c in enumerate(cols)]
    num = [all(isinstance(r[i], (int, float)) or r[i] is None for r in rows) for i in range(len(cols))]
    line = lambda vals: "  ".join(v.rjust(w[i]) if num[i] else v.ljust(w[i]) for i, v in enumerate(vals))
    out = [line(cols), "  ".join("─" * x for x in w)] + [line(r) for r in cells]
    return "\n".join(out)


def show(res, show_sql):
    dim, bold, end = "\033[2m", "\033[1m", "\033[0m"
    if not sys.stdout.isatty():
        dim = bold = end = ""
    if res.kind == "clarify":
        print(f"{bold}? {res.ask}{end}")
        for i, (label, preview) in enumerate(res.options, 1):
            print(f"  {i}) {label}" + (f"  {dim}→ {preview}{end}" if preview else ""))
        return
    for n in res.notes:
        print(f"{dim}· {n}{end}")
    if res.kind == "error":
        print(f"✗ {res.error}")
        if res.sql and show_sql:
            print(dim + res.sql + end)
        return
    if show_sql:
        print(dim + res.sql + end)
    if not res.rows:
        print("(no rows)")
    elif len(res.rows) == 1 and len(res.columns) == 1:
        v = res.rows[0][0]
        print(f"{bold}{res.columns[0]}: {'₹' + inr(v) if isinstance(v, float) and abs(v) >= 1000 else fmt(v)}{end}")
    else:
        print(table(res.columns, res.rows[:50]))
        if len(res.rows) > 50 or res.truncated:
            print(f"{dim}… more rows not shown{end}")
    t = res.timings
    extra = f", model {t.get('model_prompt_s', 0) + t.get('model_gen_s', 0):.1f} s" if "model_prompt_s" in t else ""
    print(f"{dim}[{res.path} · {t.get('total_ms', 0):.1f} ms{extra}]{end}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="*")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--model", default="gemma3:4b")
    ap.add_argument("--today", type=dt.date.fromisoformat)
    ap.add_argument("--sql", action="store_true")
    ap.add_argument("--no-clarify", action="store_true")
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    a = ap.parse_args()
    eng = Engine(a.data, today=a.today, use_llm=not a.no_llm, model=a.model, clarify=not a.no_clarify)
    show_sql = a.sql
    if a.question:
        res = eng.ask(" ".join(a.question))
        show(res, show_sql)
        while res.kind == "clarify" and not sys.stdin.isatty():
            line = sys.stdin.readline()
            if not line:
                break
            res = eng.ask(line)
            show(res, show_sql)
        if res.kind == "clarify" and sys.stdin.isatty():
            res = eng.ask(input("> "))
            show(res, show_sql)
        return
    print("Ask about the factory ERP (sample data). :forget  :sql  :quit")
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in (":q", ":quit", ":exit"):
            break
        if line == ":forget":
            eng.forget()
            print("forgot remembered choices")
            continue
        if line == ":sql":
            show_sql = not show_sql
            continue
        show(eng.ask(line), show_sql)


if __name__ == "__main__":
    main()

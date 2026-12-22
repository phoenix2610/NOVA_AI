"""Orchestration: fast path, clarification, slow path, cache.

ask(text) returns a Result of one of three kinds:
  answer    SQL, rows, and the reading in words ("sales" -> invoiced value ...)
  clarify   one question with numbered options; the next ask() may answer it
  error     why nothing could be produced

Clarification asks only when the choice changes the answer. Every guess the
interpreter made is a Slot; each option of each slot is compiled and run
(the database answers in milliseconds), and a slot whose options all return
the same rows is settled silently. Slots are tried one at a time against the
default reading, so k slots with m options cost k x m small queries, not
m^k. Of the slots that matter, the first is asked; one question per turn.

Answers to "what does sales mean" or "how far back is recently" are kept
in prefs.json and never asked again; which "Sharma" was meant is kept only
for the session.
"""
import datetime as dt
import hashlib
import json
import os
import pickle
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field

from .compiler import Compiler, NeedModel
from .index import Index
from .llm import SYSTEM, Examples, ModelError, Ollama, build_cached_prompt, build_prompt, extract_sql, schema_block
from .parse import Interpreter, analyze
from .safety import ReadOnlyDB, Unsafe

CACHE_SIZE = 256
SLOT_ORDER = {"entity": 0, "value": 1, "sense": 2, "agg": 3, "time": 4, "magnitude": 5, "tie": 6}


@dataclass
class Result:
    kind: str                         # answer | clarify | error
    question: str = ""
    sql: str = ""
    columns: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    truncated: bool = False
    notes: list = field(default_factory=list)
    path: str = ""                    # fast | model | cache
    ask: str = ""                     # the clarifying question
    options: list = field(default_factory=list)   # [(label, preview)]
    error: str = ""
    timings: dict = field(default_factory=dict)


def inr(x):
    """₹ grouping the Indian way: 12,34,567."""
    neg, x = x < 0, abs(x)
    s = f"{x:.0f}" if abs(x - round(x)) < 0.005 or x >= 1000 else f"{x:.2f}"
    whole = s.split(".")[0]
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        head = ",".join(re.findall(r"\d{1,2}", head[::-1]))[::-1] if len(head) > 2 else head
        whole = head + "," + tail
    return ("-" if neg else "") + whole + (("." + s.split(".")[1]) if "." in s else "")


class Engine:
    def __init__(self, data_dir, today=None, use_llm=True, model="gemma3:4b", prefs_path=None, clarify=True,
                 timeout_s=3.0, prompt_mode="pruned"):
        self.data_dir = data_dir
        with open(os.path.join(data_dir, "catalog.pkl"), "rb") as f:
            self.cat = pickle.load(f)
        self.idx = Index.load(os.path.join(data_dir, "index.pkl"))
        lex = self.idx.lexicon
        allowed = [t for t in self.cat.tables if t not in set(lex.get("exclude_tables", []))]
        self.db = ReadOnlyDB(os.path.join(data_dir, "erp.sqlite"), allowed, timeout_s=timeout_s)
        self.today = today or dt.date.today()
        self.interp = Interpreter(self.cat, self.idx, self._quantiles)
        self.compiler = Compiler(self.cat)
        self.use_llm = use_llm
        self.model = Ollama(model) if use_llm else None
        self.examples = Examples(os.path.join(data_dir, "examples.jsonl"))
        self.clarify = clarify
        self.prompt_mode = prompt_mode       # pruned: linked tables only | cached: whole schema as a fixed prefix
        self._system_cached = None
        self.prefs_path = prefs_path or os.path.join(data_dir, "prefs.json")
        self.prefs = self._load_prefs()
        self.session = {}
        self.pending = None            # (question, slot, outcomes)
        self._cache = OrderedDict()    # (question, bindings) -> (sql, notes, path)
        self._analyses = OrderedDict()
        self._q = {}

    # -- preferences -------------------------------------------------------------------------
    def _load_prefs(self):
        try:
            with open(self.prefs_path, encoding="utf-8") as f:
                d = json.load(f)
            return {k: (tuple(tuple(x) if isinstance(x, list) else x for x in v) if isinstance(v, list) else v)
                    for k, v in d.items()}
        except (OSError, ValueError):
            return {}

    def _save_prefs(self):
        with open(self.prefs_path, "w", encoding="utf-8") as f:
            json.dump(self.prefs, f, indent=1)

    def forget(self):
        self.prefs, self.session, self.pending = {}, {}, None
        self._cache.clear()
        if os.path.exists(self.prefs_path):
            os.remove(self.prefs_path)

    def _bindings(self):
        return {**self.prefs, **self.session}

    # -- helpers ----------------------------------------------------------------------------
    def _quantiles(self, table, col):
        key = (table, col)
        if key not in self._q:
            vals = [r[0] for r in self.db.db.execute(
                f'SELECT "{col}" FROM "{table}" WHERE "{col}" IS NOT NULL ORDER BY "{col}"')]
            if not vals:
                self._q[key] = None
            else:
                pick = lambda p: vals[min(len(vals) - 1, int(p * len(vals)))]
                self._q[key] = [pick(.5), pick(.75), pick(.9), pick(.25)]
        return self._q[key]

    def _analysis(self, q):
        a = self._analyses.get(q)
        if a is None:
            a = analyze(q, self.idx, self.today, self.cat)
            self._analyses[q] = a
            if len(self._analyses) > CACHE_SIZE:
                self._analyses.popitem(last=False)
        return a

    def _run_hash(self, sql):
        cols, rows, _tr = self.db.run(sql, limit=200)
        norm = [tuple(round(v, 2) if isinstance(v, float) else v for v in r) for r in rows]
        return hashlib.blake2b(repr(norm).encode(), digest_size=8).hexdigest(), cols, rows

    def _preview(self, cols, rows):
        if len(rows) == 1 and len(cols) == 1:
            v = rows[0][0]
            if isinstance(v, float) and abs(v) >= 1000:
                return f"₹{inr(v)}"
            if isinstance(v, float):
                return f"{v:.2f}".rstrip("0").rstrip(".")
            return "nothing" if v is None else str(v)
        if not rows:
            return "no rows"
        first = ", ".join(str(round(v, 2) if isinstance(v, float) else v) for v in rows[0][:3])
        return f"{len(rows)} row{'s' if len(rows) != 1 else ''}, first: {first}"

    def _compile(self, plan):
        sql = self.compiler.compile(plan)
        return sql

    # -- public -----------------------------------------------------------------------------
    def ask(self, text):
        text = text.strip()
        if self.pending:
            choice = self._match_option(text)
            if choice is not None:
                q, slot, _outs = self.pending
                self.pending = None
                (self.prefs if slot.persist else self.session)[slot.key] = choice.value
                if slot.persist:
                    self._save_prefs()
                return self._answer(q)
            self.pending = None
        return self._answer(text)

    def _match_option(self, text):
        q, slot, _outs = self.pending
        t = text.lower().strip().rstrip(".")
        words = {"first": 0, "second": 1, "third": 2, "fourth": 3, "1st": 0, "2nd": 1, "3rd": 2}
        if t.isdigit() and 1 <= int(t) <= len(slot.options):
            return slot.options[int(t) - 1]
        if t in words and words[t] < len(slot.options):
            return slot.options[words[t]]
        if t in ("all", "both", "all of them", "any", "either"):
            return next((o for o in slot.options if o.label.startswith("all ")), None)
        hits = [o for o in slot.options if len(t) >= 3 and re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", o.label.lower())]
        if len(hits) == 1:
            return hits[0]
        return None

    def _answer(self, q):
        t0 = time.perf_counter()
        timings = {}
        bkey = repr(sorted((k, repr(v)) for k, v in self._bindings().items()))
        ck = (q.lower(), bkey, self.today)
        hit = self._cache.get(ck)
        if hit:
            self._cache.move_to_end(ck)
            sql, notes, path = hit
            return self._execute(q, sql, notes, path + "+cache", {"total_ms": 0}, t0)

        a = self._analysis(q)
        timings["analyze_ms"] = (time.perf_counter() - t0) * 1000
        b = self._bindings()
        plan, slots, notes, llm = self.interp.interpret(a, b, self.today)
        timings["interpret_ms"] = (time.perf_counter() - t0) * 1000 - timings["analyze_ms"]

        sql, reason = None, "; ".join(llm)
        if plan is not None and not llm:
            try:
                sql = self._compile(plan)
                for key, alts in self.compiler.tie_points(plan, self.compiler._tables(sql)):
                    from .parse import Option, Slot
                    k = f"tie:{key[0]}:{key[1]}"
                    if k in b:
                        plan.ties[key] = tuple(b[k])
                        sql = self._compile(plan)
                    else:
                        slots.append(Slot(k, "tie", f"{key[0]} links to {key[1]} more than one way. Which link?",
                                          [Option(f"by {e[1] if e[0] == key[0] or e[0] == key[1] else e[3]}", e)
                                           for e in alts], persist=True))
            except NeedModel as e:
                sql, reason = None, str(e)

        # -- clarification: ask only what changes the answer --------------------------------
        open_slots = [s for s in slots if s.key not in b]
        if open_slots and self.clarify:
            if sql is not None:
                live = self._impact(a, b, open_slots)
                timings["impact_ms"] = (time.perf_counter() - t0) * 1000 - sum(timings.values())
                settled = [s for s in open_slots if s.key not in {x.key for x, _o in live}]
                for s in settled:
                    notes.append(f"(didn't ask \"{s.question}\": every option gives the same answer)")
                if live:
                    live.sort(key=lambda x: SLOT_ORDER.get(x[0].kind, 9))
                    slot, outs = live[0]
                    self.pending = (q, slot, outs)
                    return Result("clarify", q, ask=slot.question, notes=notes,
                                  options=[(o.label, outs.get(i, "")) for i, o in enumerate(slot.options)],
                                  timings={**timings, "total_ms": (time.perf_counter() - t0) * 1000}, path="fast")
            else:
                # The options can't be tried cheaply on the slow path. Ask only
                # what the model cannot know: which record a name means, how far
                # back "recently" is, and which measure, unless the question
                # only asks whether rows exist ("never sold").
                existence = any(t.tag == "NEG" for t in a.toks)
                ask = [s for s in open_slots if s.kind in ("entity", "value", "time")
                       or (s.kind == "sense" and not existence)]
                if ask:
                    ask.sort(key=lambda s: SLOT_ORDER.get(s.kind, 9))
                    slot = ask[0]
                    self.pending = (q, slot, {})
                    return Result("clarify", q, ask=slot.question, notes=notes,
                                  options=[(o.label, "") for o in slot.options],
                                  timings={**timings, "total_ms": (time.perf_counter() - t0) * 1000}, path="model")

        if sql is not None:
            self._remember(ck, sql, notes, "fast")
            return self._execute(q, sql, notes, "fast", timings, t0)
        if not self.use_llm:
            return Result("error", q, notes=notes, error=f"not on the fast path ({reason})", path="fast",
                          timings={**timings, "total_ms": (time.perf_counter() - t0) * 1000})
        return self._slow(q, a, plan, notes, reason, timings, t0, ck)

    def _impact(self, a, b, slots):
        """[(slot, {option index: preview})] for the slots whose options
        give different rows."""
        live = []
        for s in slots:
            hashes, outs = set(), {}
            for i, o in enumerate(s.options):
                try:
                    p2, _s2, _n2, llm2 = self.interp.interpret(a, {**b, s.key: o.value}, self.today)
                    if p2 is None or llm2:
                        hashes.add(f"x{i}")
                        continue
                    sql2 = self._compile(p2)
                    h, cols, rows = self._run_hash(sql2)
                    hashes.add(h)
                    outs[i] = self._preview(cols, rows)
                except (NeedModel, Unsafe, Exception) as e:   # an option that can't run differs from one that can
                    hashes.add(f"e{i}:{type(e).__name__}")
            if len(hashes) > 1:
                live.append((s, outs))
        return live

    def _remember(self, ck, sql, notes, path):
        self._cache[ck] = (sql, list(notes), path)
        if len(self._cache) > CACHE_SIZE:
            self._cache.popitem(last=False)

    def _execute(self, q, sql, notes, path, timings, t0):
        t1 = time.perf_counter()
        try:
            cols, rows, tr = self.db.run(sql)
        except Exception as e:
            return Result("error", q, sql=sql, notes=notes, error=f"{type(e).__name__}: {e}", path=path)
        timings["execute_ms"] = (time.perf_counter() - t1) * 1000
        timings["total_ms"] = (time.perf_counter() - t0) * 1000
        return Result("answer", q, sql=sql, columns=cols, rows=rows, truncated=tr, notes=notes, path=path,
                      timings=timings)

    # -- slow path ------------------------------------------------------------------------------
    def prompt_tables(self, a, plan, b):
        cat, lex = self.cat, self.idx.lexicon
        exclude = set(lex.get("exclude_tables", []))
        want = []
        if plan is not None:
            want.append(plan.base)
            for c in plan.where:
                want += sorted(c.tables)
            for s, _al in plan.select + plan.group:
                want += sorted(self.compiler._tables(s))
        for m in a.mentions:
            for e in m.entries:
                if e[0] in ("table", "column", "value") and self.idx.rows.get(e[1]):
                    want.append(e[1])
                elif e[0] == "concept":
                    senses = self.idx.lexicon["concepts"][e[1]]["senses"]
                    chosen = b.get("sense:" + e[1])
                    for s in ([chosen] if chosen else senses[:1]):
                        met = lex["metrics"].get(s, {})
                        want += self.compiler._tables(" ".join(str(met.get(k) or "") for k in ("expr", "date", "where")))
        want = [t for t in dict.fromkeys(want) if t in cat.tables and t not in exclude]
        if not want:
            return []
        out = [want[0]]
        for t in want[1:]:
            p = cat.path(out[0], t)
            if p is None or len(p) > 4:
                continue
            for e in p:
                for x in (e[0], e[2]):
                    if x not in out and x not in exclude:
                        out.append(x)
        # a view and its table: keep both only if both were named
        return out[:7]

    def _facts(self, a, plan, notes):
        facts = []
        for n in notes:
            if n.startswith("(didn't ask"):
                continue
            facts.append(n)
        if plan is not None:
            for c in plan.where:
                facts.append(f"filter: {c.sql}")
            if plan.metric and plan.metric.get("expr") and plan.metric.get("name") != "count":
                facts.append(f"measure: {plan.metric['agg'].upper()}({plan.metric['expr']}) — {plan.metric.get('label', '')}")
        for sp in a.times:
            facts.append(f'"{sp.label}" = from {sp.start.isoformat()} to before {sp.end.isoformat()}')
        for m in a.mentions:
            vals = [e for e in m.entries if e[0] == "value" and self.idx.rows.get(e[1])]
            if vals and len(vals) <= 3:
                facts.append(f'"{m.text}" is ' + " or ".join(f"{e[1]}.{e[2]} = '{e[3]}'" for e in vals))
        return list(dict.fromkeys(facts))

    def _slow(self, q, a, plan, notes, reason, timings, t0, ck):
        tables = self.prompt_tables(a, plan, self._bindings())
        if not tables:
            return Result("error", q, notes=notes, error="I couldn't tell which records this is about. "
                          "Try naming them (customers, invoices, stock, attendance ...).", path="model",
                          timings={**timings, "total_ms": (time.perf_counter() - t0) * 1000})
        skip = set(self.idx.lexicon.get("skip_columns", [])) - {"id"}
        if self.prompt_mode == "cached":
            if self._system_cached is None:
                allowed = [t for t in self.cat.tables if t not in set(self.idx.lexicon.get("exclude_tables", []))]
                self._system_cached = SYSTEM + "\n" + schema_block(self.cat, allowed, skip)
            system, ctx = self._system_cached, 8192
            prompt = build_cached_prompt(self._facts(a, plan, notes) + [f"likely tables: {', '.join(tables)}"],
                                         q, self.today, self.examples.pick(q))
        else:
            system, ctx = SYSTEM, 4096
            prompt = build_prompt(self.cat, tables, skip, self._facts(a, plan, notes), q, self.today,
                                  self.examples.pick(q))
        timings["prompt_tables"] = len(tables)
        try:
            text, st = self.model.generate(prompt, system=system, num_ctx=ctx)
            timings.update({f"model_{k}": v for k, v in st.items()})
            sql = extract_sql(text)
            try:
                sql = self.db.explain(sql)
            except Exception as e:
                fix = prompt + f" {sql}\nThat query fails in SQLite with: {e}\nCorrected SQL:"
                text, st2 = self.model.generate(fix, system=system, num_ctx=ctx)
                timings["model_repair_s"] = st2["prompt_s"] + st2["gen_s"]
                sql = self.db.explain(extract_sql(text))
        except ModelError as e:
            return Result("error", q, notes=notes, error=str(e), path="model")
        except Exception as e:
            return Result("error", q, notes=notes, error=f"the model's SQL did not run: {e}", path="model",
                          sql=sql if isinstance(sql, str) else "")
        notes = notes + [f"written by {self.model.model} because: {reason}"]
        self._remember(ck, sql, notes, "model")
        return self._execute(q, sql, notes, "model", timings, t0)

"""Question -> reading. Two stages, both linear in the question.

analyze(question)   once per question: time spans, rule tags (top-N,
                    comparisons, grouping, aggregation, negation) and the
                    linked phrases from the index. O(L x P) lookups.
interpret(a, b)     cheap, run once per candidate reading: picks a meaning
                    for every phrase given the bindings `b`, and returns the
                    query plan (Plan) plus the choices it had to guess
                    (Slots). The clarification engine calls it again with a
                    slot bound to each option, so trying k options costs k
                    interprets, never a fresh analysis.

Anything the rules cannot place (an unexplained word, a comparison between
two things, a ratio) sets `llm` with the reason, and the engine hands the
question to the model with the facts already resolved here.
"""
import datetime as dt
import re
from dataclasses import dataclass, field

from . import timeparse
from .text import STOP, stem

NUM_UNITS = {"k": 1e3, "thousand": 1e3, "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lacs": 1e5, "l": 1e5,
             "crore": 1e7, "crores": 1e7, "cr": 1e7, "million": 1e6, "mn": 1e6, "m": 1e6}
NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
             "ten": 10, "fifteen": 15, "twenty": 20, "fifty": 50, "hundred": 100}
CMP = [(("more", "than"), ">"), (("greater", "than"), ">"), (("higher", "than"), ">"), (("bigger", "than"), ">"),
       (("larger", "than"), ">"), (("over",), ">"), (("above",), ">"), (("exceeding",), ">"), (("exceeds",), ">"),
       (("exceed",), ">"), (("at", "least"), ">="), (("minimum",), ">="), (("min",), ">="), (("less", "than"), "<"),
       (("lower", "than"), "<"), (("fewer", "than"), "<"), (("below",), "<"), (("under",), "<"), (("at", "most"), "<="),
       (("up", "to"), "<="), (("upto",), "<="), (("maximum",), "<="), (("max",), "<="), (("within",), "<="),
       (("equal", "to"), "="), (("exactly",), "="), (("equals",), "=")]
DESC = {"highest", "largest", "biggest", "most", "maximum", "max", "top", "best", "greatest", "costliest", "richest",
        "longest", "heaviest"}
ASC = {"lowest", "smallest", "least", "minimum", "min", "bottom", "worst", "fewest", "cheapest", "shortest"}
RECENT = {"latest", "newest", "recent", "last"}
OLDEST = {"oldest", "earliest", "first"}
AGG = {("how", "many"): "count", ("number", "of"): "count", ("no", "of"): "count", ("count",): "count",
       ("total", "number", "of"): "count", ("how", "much"): "sum", ("total",): "sum", ("sum",): "sum",
       ("overall",): "sum", ("combined",): "sum", ("altogether",): "sum", ("average",): "avg", ("avg",): "avg",
       ("mean",): "avg", ("typical",): "avg"}
GROUP_BEFORE = {"by", "per", "each", "every", "across", "for each", "for every", "breakdown", "split by", "grouped by"}
ORDER_WORDS = {"sorted", "sort", "ordered", "order", "rank", "ranked", "arranged"}
TIME_UNITS = {"day": "day", "daily": "day", "date": "day", "week": "week", "weekly": "week", "month": "month",
              "monthly": "month", "quarter": "quarter", "quarterly": "quarter", "year": "year", "yearly": "year",
              "annual": "year", "annually": "year"}
NEG = {"not", "no", "without", "except", "excluding", "exclude", "non", "never", "other"}
# Words that need reasoning the rules don't do: hand these to the model.
HARD = {"percentage", "percent", "%", "ratio", "share", "proportion", "growth", "grow", "grew", "vs", "versus",
        "compare", "compared", "comparison", "difference", "increase", "increased", "decrease", "decreased",
        "change", "changed", "median", "cumulative", "running", "rank", "ranking", "both", "neither", "either",
        "only", "same", "again", "repeat", "twice", "than", "ever", "yet", "still", "between"}
AMOUNT_WORDS = {"amount", "value", "worth", "total", "money", "rupee", "rupees", "₹", "inr", "rs"}
# Content-free words people wrap questions in. Not linked, not a reason to fall back.
FILLER = set("""record entry detail info information data report list show give tell find get display fetch which what
who whose where when are have has had do did does done made make we our us they them their there is was were be been
with having got so far till until name names everything something anything item items line lines all row rows
much many number kind type sort please kindly need want know see current currently right now date dates time
wise trend over hai ka ki ke ko se given taken happened recorded logged created""".split()) | STOP


@dataclass
class Tok:
    w: str
    s: str
    a: int
    b: int
    tag: str = ""            # TIME CMP NUM TOPN AGG GROUP NEG ORDER HARD AMOUNT FILL


@dataclass
class Mention:
    i: int
    j: int
    text: str
    entries: list
    fuzzy: bool = False
    neg: bool = False


@dataclass
class Analysis:
    question: str
    toks: list
    times: list
    mentions: list
    cmps: list               # [(pos, op, v1, v2, money)]
    tops: list               # [(pos, n|None, "desc"|"asc"|"recent"|"oldest", explicit_n)]
    aggs: list               # [(pos, kind)]
    groups: list             # [(pos, "before"|"after"|"time", unit)]
    order_by: list           # [pos]  "sorted by X"
    hard: list               # words needing the model
    unexplained: list
    amount_words: list       # positions of "value", "amount" ...
    plural_tables: bool = False


@dataclass
class Option:
    label: str
    value: object


@dataclass
class Slot:
    key: str                 # binding key: "sense:sales", "m:sharma", "vague:recently" ...
    kind: str                # sense | entity | value | time | magnitude | agg | tie
    question: str
    options: list
    persist: bool = False    # remembered across sessions once answered


@dataclass
class Plan:
    base: str
    select: list = field(default_factory=list)      # [(sql, alias)]
    where: list = field(default_factory=list)       # [Cond]
    group: list = field(default_factory=list)       # [(sql, alias)]  shown and grouped
    group_keys: list = field(default_factory=list)  # [sql]  grouped, not shown (ids)
    having: list = field(default_factory=list)      # [sql]
    order: list = field(default_factory=list)       # [(sql, desc)]
    limit: int = 0
    metric: dict = None
    count_distinct: bool = False
    ties: dict = field(default_factory=dict)        # (table_a, table_b) -> chosen edge
    display_joins: list = field(default_factory=list)  # fk tables joined only to show a name
    notes: list = field(default_factory=list)


@dataclass
class Cond:
    sql: str
    tables: set
    positive: str = ""       # for a negated filter: the condition it negates (NOT EXISTS needs it)


# ---------------------------------------------------------------------------------------------
def _norm(q):
    q = q.lower().replace("’", "'").replace("‘", "'")
    q = re.sub(r">=", " at least ", q)
    q = re.sub(r"<=", " at most ", q)
    q = re.sub(r">", " over ", q)
    q = re.sub(r"<", " under ", q)
    q = re.sub(r"(?<=\d),(?=\d)", "", q)              # 50,000 -> 50000 (also 1,00,000)
    q = re.sub(r"(?<=\d)(k|l|cr|lakh|lakhs|crore|crores|m)\b", r" \1", q)   # 50k -> 50 k
    q = re.sub(r"rs\.?\s*(?=\d)", "₹ ", q)
    return q


_TOK = re.compile(r"₹|%|\d+(?:\.\d+)?|[a-z]+(?:'[a-z]+)?")


def _tokens(q):
    out = []
    for m in _TOK.finditer(q.replace("-", " ").replace("_", " ")):
        w = m.group(0)
        if w.endswith("'s"):
            w = w[:-2]
        out.append(Tok(w, stem(w), m.start(), m.end()))
    return out


def _num(tok):
    if re.fullmatch(r"\d+(?:\.\d+)?", tok.w):
        return float(tok.w)
    return NUM_WORDS.get(tok.w)


def _seq(toks, i, words):
    return i + len(words) <= len(toks) and all(toks[i + k].w == w and not toks[i + k].tag
                                                for k, w in enumerate(words))


def _amount_at(toks, i):
    """(value, money, next index) for a number at i: '₹ 1.5 lakh' -> 150000."""
    money = False
    if i < len(toks) and toks[i].w == "₹":
        money, i = True, i + 1
    if i >= len(toks):
        return None
    v = _num(toks[i])
    if v is None:
        return None
    j = i + 1
    if j < len(toks) and toks[j].w in NUM_UNITS and not toks[j].tag:
        v *= NUM_UNITS[toks[j].w]
        money, j = True, j + 1
    if j < len(toks) and toks[j].w in ("rupees", "rupee", "inr", "rs"):
        money, j = True, j + 1
    return v, money, j


def analyze(question, index, today, cat=None):
    q = _norm(question)
    times = timeparse.find(q, today)
    toks = _tokens(q)
    for t in toks:
        if any(s.a <= t.a and t.b <= s.b for s in times):
            t.tag = "TIME"
    a = Analysis(question, toks, times, [], [], [], [], [], [], [], [], [])
    n = len(toks)

    def tag(i, j, name):
        for k in range(i, j):
            toks[k].tag = name

    # comparisons: "more than ₹50k", "between 10 and 20", "at least 5"
    i = 0
    while i < n:
        if toks[i].tag:
            i += 1
            continue
        if toks[i].w == "between":
            x = _amount_at(toks, i + 1)
            if x and x[2] < n and toks[x[2]].w in ("and", "to"):
                y = _amount_at(toks, x[2] + 1)
                if y:
                    a.cmps.append((i, "between", x[0], y[0], x[1] or y[1]))
                    tag(i, y[2], "CMP")
                    i = y[2]
                    continue
        hit = None
        for words, op in CMP:
            if _seq(toks, i, words):
                x = _amount_at(toks, i + len(words))
                if x:
                    hit = (words, op, x)
                    break
        if hit:
            words, op, x = hit
            a.cmps.append((i, op, x[0], None, x[1]))
            tag(i, x[2], "CMP")
            i = x[2]
            continue
        i += 1
    # top-N and superlatives
    for i, t in enumerate(toks):
        if t.tag:
            continue
        nxt = toks[i + 1] if i + 1 < n else None
        if t.w in ("top", "bottom") or t.w in DESC | ASC:
            way = "asc" if t.w in ASC or t.w == "bottom" else "desc"
            if t.w == "most" and nxt and nxt.w in ("recent", "recently"):
                a.tops.append((i, 1, "recent", False))
                tag(i, i + 2, "TOPN")
                continue
            k = _num(nxt) if nxt and not nxt.tag else None
            a.tops.append((i, int(k) if k else None, way, bool(k)))
            tag(i, i + (2 if k else 1), "TOPN")
        elif t.w in RECENT | OLDEST:
            k = _num(nxt) if nxt and not nxt.tag else None
            if t.w in ("last", "first") and not k and not (nxt and index.phrases.get((nxt.s,))):
                continue
            a.tops.append((i, int(k) if k else None, "recent" if t.w in RECENT else "oldest", bool(k)))
            tag(i, i + (2 if k else 1), "TOPN")
        elif _num(t) is not None and nxt and nxt.w in DESC | ASC and not nxt.tag:
            a.tops.append((i, int(_num(t)), "asc" if nxt.w in ASC else "desc", True))
            tag(i, i + 2, "TOPN")
    # aggregation words
    for i in range(n):
        if toks[i].tag:
            continue
        for words, kind in sorted(AGG.items(), key=lambda kv: -len(kv[0])):
            if _seq(toks, i, words):
                a.aggs.append((i, kind))
                tag(i, i + len(words), "AGG")
                break
    # grouping: "by X", "X-wise", "monthly", "sorted by X"
    for i, t in enumerate(toks):
        if t.tag:
            continue
        prev = toks[i - 1].w if i else ""
        nxt = toks[i + 1] if i + 1 < n else None
        if t.w in TIME_UNITS and TIME_UNITS[t.w] and (t.w.endswith("ly") or t.w == "annual"):
            a.groups.append((i, "time", TIME_UNITS[t.w]))
            t.tag = "GROUP"
        elif t.w == "wise" and i:
            a.groups.append((i, "after", None))
            t.tag = "GROUP"
        elif t.w == "by" and prev in ORDER_WORDS and not (i >= 2 and (toks[i - 2].s, toks[i - 1].s) in index.phrases):
            a.order_by.append(i)
            t.tag = "ORDER"
            toks[i - 1].tag = "ORDER"
        elif t.w in ("by", "per", "each", "every", "across") or (t.w == "for" and nxt and nxt.w in ("each", "every")):
            j = i + 1 if t.w != "for" else i + 2
            if j < n and toks[j].w in TIME_UNITS and not toks[j].tag:
                a.groups.append((i, "time", TIME_UNITS[toks[j].w]))
                tag(i, j + 1, "GROUP")
            else:
                a.groups.append((j - 1, "before", None))
                tag(i, j, "GROUP")
        elif t.w in ("month", "week", "day", "year", "quarter") and prev in ("which", "what") :
            a.groups.append((i, "time", TIME_UNITS[t.w]))
            t.tag = "GROUP"
        elif t.w in ("trend", "trends") or (t.w == "over" and nxt and nxt.w == "time"):
            a.groups.append((i, "time", None))
            tag(i, i + (2 if t.w == "over" else 1), "GROUP")
    for i, t in enumerate(toks):
        if t.tag:
            continue
        if t.w in NEG or t.w.endswith("n't"):
            t.tag = "NEG"
        elif t.w not in ("over", "min", "max", "minimum", "maximum", "under", "up", "within") and \
                any(_seq(toks, i, words) for words, _op in CMP if words[0] == t.w):
            phrase = next(w for w, _o in CMP if _seq(toks, i, w))
            t.tag = "HARD"                    # "below reorder level": compares two columns
            a.hard.append(" ".join(phrase))
        elif t.w in HARD:
            t.tag = "HARD"
            a.hard.append(t.w)
        elif t.w in AMOUNT_WORDS:
            a.amount_words.append(i)
    # linking: greedy longest match over the untagged stretches
    words = [t.s for t in toks]
    i = 0
    while i < n:
        if toks[i].tag:
            i += 1
            continue
        j = i
        while j < n and not toks[j].tag:
            j += 1
        for s, e, entries in index.match(words, i, j):
            a.mentions.append(Mention(s, e, " ".join(t.w for t in toks[s:e]), entries))
        i = j
    covered = {k for m in a.mentions for k in range(m.i, m.j)}
    # generic column words ("status", "quantity") are not indexed on their own;
    # they mean a column of a table the question already names
    named = set()
    for m in a.mentions:
        for e in m.entries:
            if e[0] in ("table", "column", "value"):
                named.add(e[1])
            elif e[0] == "concept":
                for sname in index.lexicon["concepts"][e[1]]["senses"]:
                    b = index.lexicon["metrics"].get(sname, {}).get("base")
                    if b:
                        named.add(b)
    skip_cols = set(index.lexicon.get("skip_columns", []))
    for k, t in enumerate(toks):
        if t.tag or k in covered or t.w in FILLER or t.s in FILLER or k in a.amount_words:
            continue
        if t.w.isdigit() and len(t.w) == 4:
            continue
        if cat is not None and named:
            hits = [("column", tn, c.name) for tn in sorted(named) for c in cat.tables[tn].columns.values()
                    if c.name not in skip_cols and c.kind not in ("id", "fk")
                    and (c.name == t.w or "_".join(stem(x) for x in c.name.split("_")) == t.s)]
            if hits:
                a.mentions.append(Mention(k, k + 1, t.w, hits))
                continue
        cands = index.fuzzy(t.s) if len(t.s) >= 4 and t.w.isalpha() and not t.w.endswith(("ed", "ing")) else []
        if cands:
            entries = []
            for _sim, key in cands[:1]:
                entries += index.phrases.get((key,), [])
            a.mentions.append(Mention(k, k + 1, t.w, entries, fuzzy=True))
        else:
            a.unexplained.append(t.w)
    # words that pick a sense of a measure the question names ("wastage loss") are explained
    concepts = {e[1] for m in a.mentions for e in m.entries if e[0] == "concept"}
    if concepts and a.unexplained:
        lex = index.lexicon
        cues = {c for name in concepts for s in lex["concepts"][name]["senses"]
                for c in lex["metrics"].get(s, {}).get("cue", [])}
        cues |= {stem(c) for c in cues}
        a.unexplained = [w for w in a.unexplained if w not in cues and stem(w) not in cues]
    a.mentions.sort(key=lambda m: m.i)
    for m in a.mentions:                         # negation applies to the next phrase
        p = m.i - 1
        while p >= 0 and toks[p].w in STOP and toks[p].w not in NEG and not toks[p].tag:
            p -= 1
        m.neg = p >= 0 and toks[p].tag == "NEG"
    a.plural_tables = any(m.entries and m.entries[0][0] == "table" and toks[m.j - 1].w != toks[m.j - 1].s
                          for m in a.mentions)
    return a


# ---------------------------------------------------------------------------------------------
class Interpreter:
    """Turns an Analysis plus bindings into a Plan. Holds the catalog, index
    and lexicon; stateless between calls."""

    def __init__(self, cat, index, quantiles=None):
        self.cat = cat
        self.idx = index
        self.lex = index.lexicon
        self.metrics = self.lex.get("metrics", {})
        self.concepts = self.lex.get("concepts", {})
        self.defaults = self.lex.get("defaults", {})
        self.quantiles = quantiles            # (table, column) -> [p50, p75, p90]

    # -- helpers --------------------------------------------------------------------------
    def noun(self, t):
        t = self.cat.tables[t].view_of or t
        w = t.replace("_log", "").replace("_", " ")
        return w[:-3] + "y" if w.endswith("ies") else w[:-1] if w.endswith("s") and not w.endswith("ss") else w

    def near(self, a, b):
        return a == b or self.cat.dist.get((a, b), 99) <= 1

    def _meaning(self, e):
        if e[0] == "value":
            return ("v", e[1], e[2])
        if e[0] == "column":
            return ("c", e[1], e[2])
        if e[0] == "table":
            return ("t", e[1])
        if e[0] == "concept":
            return ("k", e[1])
        return ("m", e[1])

    def _tables_of(self, e):
        if e[0] in ("table", "column", "value"):
            return {e[1]}
        if e[0] == "concept":
            return {self.metrics[s]["base"] for s in self.concepts[e[1]]["senses"] if s in self.metrics}
        return set()

    def _label(self, meaning, values=None):
        k = meaning[0]
        if k == "v":
            t, c = meaning[1], meaning[2]
            vs = values or []
            shown = " / ".join(f'"{v}"' for v in vs[:3]) + (" …" if len(vs) > 3 else "")
            if c == self.cat.tables[t].display:
                return f"the {self.noun(t)} {shown}"
            return f"{self.noun(t)} {c.replace('_', ' ')} {shown}"
        if k == "c":
            return f"{self.noun(meaning[1])} {meaning[2].replace('_', ' ')}"
        if k == "t":
            return f"{self.noun(meaning[1])} records"
        if k == "k":
            return f"the measure \"{meaning[1]}\""
        return str(meaning[1])

    def _collapse_views(self, entries):
        """Same column reached through a table and through its view: keep the
        table's (the view is joined in only when a view-only column needs it)."""
        out = []
        for e in entries:
            if e[0] in ("column", "value"):
                v = self.cat.tables.get(e[1])
                if v and v.view_of and any(x[0] == e[0] and x[1] == v.view_of and x[2] == e[2] for x in entries):
                    continue
            out.append(e)
        return out

    # -- main -----------------------------------------------------------------------------
    def interpret(self, a, b, today):
        slots, notes, llm = [], [], []
        if a.hard:
            llm.append("needs reasoning over " + ", ".join(sorted(set(a.hard))))
        if a.unexplained:
            llm.append("unknown words: " + ", ".join(a.unexplained))

        # anchors: tables named without doubt, which settle what other phrases
        # mean. Two passes: phrases settled in the first become anchors too.
        def tables_of_mention(m):
            return set().union(*[self._tables_of(e) for e in m.entries]) if m.entries else set()

        contrib = {}                                  # id(mention) -> tables it settles
        for m in a.mentions:
            ts = tables_of_mention(m)
            if len(ts) == 1 and not m.fuzzy:
                contrib[id(m)] = ts
        has_agg = bool(a.aggs or a.groups or a.tops)

        def ctx_for(m):
            return set().union(*[t for k, t in contrib.items() if k != id(m)] or [set()])

        for _pass in range(2):
            for m in a.mentions:
                entries = self._collapse_views(m.entries)
                if not entries or len(tables_of_mention(m)) == 1:
                    continue
                best = self._rank(m, entries, ctx_for(m))
                ts = {t for e in best for t in self._tables_of(e)}
                if len(ts) == 1:
                    contrib[id(m)] = ts

        items = []
        for m in a.mentions:
            entries = self._collapse_views(m.entries)
            if not entries:
                continue
            tied = self._rank(m, entries, ctx_for(m))
            key = "m:" + m.text
            # a table and a concept measured on that table: same thing, decided by intent
            tbl = [e for e in tied if e[0] == "table"]
            con = [e for e in tied if e[0] == "concept"]
            if tbl and con and all(tbl[0][1] in self._tables_of(c) for c in con):
                tied = con if has_agg or not self._list_intent(a) else tbl
            # a column that is exactly what a measure adds up: same thing
            colm = [e for e in tied if e[0] == "column"]
            if colm and con and all(any(f"{e[1]}.{e[2]}" in self._concept_exprs(c[1]) for c in con) for e in colm):
                tied = con if has_agg or not self._list_intent(a) else colm
            groups = {}
            for e in tied:
                groups.setdefault(self._meaning(e), []).append(e)
            if key in b:
                choice = b[key]
                items.append(self._item_from_choice(m, choice))
                notes.append(f'"{m.text}" → {self._label(choice[0], choice[1])}' if choice[0][0] == "v"
                             else f'"{m.text}" → {self._label(choice[0])}')
                continue
            if len(groups) > 1:
                opts = [Option(self._label(mean, [e[3] for e in es] if mean[0] == "v" else None),
                               (mean, [e[3] for e in es] if mean[0] == "v" else None)) for mean, es in groups.items()]
                slots.append(Slot(key, "entity", f'By "{m.text}", which do you mean?', opts))
                mean, es = next(iter(groups.items()))
            else:
                mean, es = next(iter(groups.items()))
            if mean[0] == "v":
                vals = list(dict.fromkeys(e[3] for e in es))
                exact = [e[3] for e in es if e[4]]
                if exact:
                    vals = exact
                elif len(vals) > 1 and len(groups) == 1:
                    opts = [Option(self._label(mean, [v]), (mean, [v])) for v in vals[:6]]
                    opts.append(Option(f"all {len(vals)} of them", (mean, vals)))
                    slots.append(Slot(key, "value", f'"{m.text}" matches more than one {self.noun(mean[1])}. Which one?', opts))
                    vals = vals[:1]
                items.append(self._item_from_choice(m, (mean, vals)))
            else:
                items.append(self._item_from_choice(m, (mean, None)))
            if m.fuzzy:
                notes.append(f'"{m.text}" read as {self._label(mean, items[-1].get("values"))} (spelling)')

        plan = self._plan(a, b, items, slots, notes, llm, today)
        return plan, slots, notes, llm

    def _rank(self, m, entries, ctx):
        """Entries of a phrase with the best score given the context tables:
        names and measures beat values, exact values beat partial ones, and a
        meaning in (or one join from) a table the question already names wins."""
        def score(e):
            s = {"table": 3, "column": 3, "concept": 3, "magnitude": 3}.get(e[0], 2.5 if (len(e) > 4 and e[4]) else 1.5)
            ts = self._tables_of(e)
            if ts & ctx:
                s += 2
            elif any(self.near(t, o) for t in ts for o in ctx):
                s += 1
            if e[0] == "value" and not self.idx.rows.get(e[1]):
                s -= 2
            if m.fuzzy:
                s -= 1
            return s
        scored = sorted(((score(e), e) for e in entries), key=lambda x: -x[0])
        top = scored[0][0]
        return [e for s, e in scored if s >= top - 1e-9]

    def _concept_exprs(self, name):
        return " ".join(self.metrics[s]["expr"] for s in self.concepts[name]["senses"] if s in self.metrics)

    def _list_intent(self, a):
        return any(t.w in ("list", "show", "display", "entries", "entry", "records", "record", "details") for t in a.toks)

    def _item_from_choice(self, m, choice):
        mean, vals = choice
        k = mean[0]
        it = {"i": m.i, "j": m.j, "text": m.text, "neg": m.neg}
        if k == "v":
            it.update(kind="value", table=mean[1], col=mean[2], values=list(vals))
        elif k == "c":
            it.update(kind="column", table=mean[1], col=mean[2])
        elif k == "t":
            it.update(kind="table", table=mean[1])
        elif k == "k":
            it.update(kind="concept", name=mean[1])
        else:
            it.update(kind="magnitude", level=mean[1])
        return it

    # -- plan -------------------------------------------------------------------------------
    def _plan(self, a, b, items, slots, notes, llm, today):
        cat = self.cat
        toks = a.toks
        concept_items = [it for it in items if it["kind"] == "concept"]
        tables = [it for it in items if it["kind"] == "table"]
        cols = [it for it in items if it["kind"] == "column"]
        vals = [it for it in items if it["kind"] == "value"]
        mags = [it for it in items if it["kind"] == "magnitude"]
        agg = a.aggs[0][1] if a.aggs else None
        agg_pos = a.aggs[0][0] if a.aggs else -1

        # ---- metric -------------------------------------------------------------------
        metric = None
        if concept_items:
            c = concept_items[0]
            senses = [s for s in self.concepts[c["name"]]["senses"] if s in self.metrics]
            key = "sense:" + c["name"]
            if key in b:
                sense = b[key]
                notes.append(f'"{c["text"]}" → {self.metrics[sense]["label"]}')
            elif len(senses) == 1:
                sense = senses[0]
                notes.append(f'"{c["text"]}" → {self.metrics[sense]["label"]}')
            else:
                words = {t.s for t in toks} | {t.w for t in toks}
                cued = [s for s in senses if words & set(self.metrics[s].get("cue", []))]
                if len(cued) == 1:
                    sense = cued[0]
                    notes.append(f'"{c["text"]}" → {self.metrics[sense]["label"]} (from the wording)')
                else:
                    sense = senses[0]
                    slots.append(Slot(key, "sense", f'By "{c["text"]}", which do you mean?',
                                      [Option(self.metrics[s]["label"], s) for s in senses], persist=True))
            metric = dict(self.metrics[sense], name=sense)
            if c["neg"]:
                llm.append(f'"never/no {c["text"]}" asks whether rows exist')
            if len(concept_items) > 1:
                llm.append("more than one measure in one question")

        # ---- grouping targets ---------------------------------------------------------
        group_items, time_unit, order_target = [], None, None
        for pos, how, unit in a.groups:
            if how == "time":
                time_unit = unit or "month"
                continue
            tgt = None
            if how == "before" and any(p == pos + 1 for p, _k in a.aggs):
                order_target = {"kind": "agg"}        # "top suppliers by number of orders": rank by the count
                continue
            if how == "before":
                tgt = next((it for it in items if it["i"] > pos and it["i"] <= pos + 3), None)
                if tgt is None:
                    k = pos + 1
                    while k < len(toks) and toks[k].w in FILLER:
                        k += 1
                    if k < len(toks) and toks[k].w in TIME_UNITS:
                        time_unit = TIME_UNITS[toks[k].w]
                        continue
            else:
                tgt = next((it for it in reversed(items) if it["j"] <= pos and it["j"] >= pos - 2), None)
            if tgt is None:
                llm.append("could not tell what to group by")
                continue
            if tgt["kind"] == "column" and cat.tables[tgt["table"]].columns[tgt["col"]].kind == "date":
                time_unit = "month"
                continue
            if tgt["kind"] == "concept" or (tgt["kind"] == "column" and
                                            cat.tables[tgt["table"]].columns[tgt["col"]].kind == "number"):
                order_target = tgt                     # "top customers by sales": rank, don't group
                continue
            if tgt["kind"] in ("table", "column"):
                group_items.append(tgt)
            elif tgt["kind"] == "value":
                continue                               # "payments made by cheque": a filter, not a breakdown
            else:
                llm.append(f'cannot group by "{tgt["text"]}"')
        used = {id(x) for x in group_items}

        # "which department has the most employees": a superlative over a
        # category column asked with which/what is a ranked count
        if a.tops and not metric and not agg and not group_items:
            for it in cols:
                c = cat.tables[it["table"]].columns[it["col"]]
                if c.kind in ("enum", "text") and it["i"] > 0 and toks[it["i"] - 1].w in ("which", "what"):
                    group_items.append(it)
                    used.add(id(it))
                    agg = "count"
                    break

        # ---- what is counted / summed --------------------------------------------------
        # a breakdown with no measure word: "invoice value by month" adds the
        # value up, "employees by department" counts them
        if (group_items or time_unit) and not metric and not agg:
            nums = [it for it in cols if id(it) not in used
                    and cat.tables[it["table"]].columns[it["col"]].kind == "number"]
            agg, agg_pos = ("sum", nums[0]["i"] - 1) if nums else ("count", -1)
        agg_col = None
        if agg and not metric:
            after = [it for it in cols if it["i"] > agg_pos and id(it) not in used]
            numeric = [it for it in after if cat.tables[it["table"]].columns[it["col"]].kind == "number"]
            if agg in ("sum", "avg") and numeric:
                agg_col = numeric[0]
            elif agg == "count":
                pass
            elif agg == "sum" and not numeric:
                # "total invoices": a count or a ₹ total?
                tgt = next((it for it in tables if it["i"] > agg_pos and id(it) not in used), None)
                if tgt and cat.tables[tgt["table"]].amount:
                    k = "agg:" + tgt["text"]
                    amt = cat.tables[tgt["table"]].amount
                    choice = b.get(k)
                    if choice is None and not a.amount_words:
                        slots.append(Slot(k, "agg", f'"total {tgt["text"]}": count them or add up the amount?',
                                          [Option(f"number of {tgt['text']}", "count"),
                                           Option(f"total {amt.replace('_', ' ')} (₹)", "sum")]))
                        choice = "count"
                    if a.amount_words and choice is None:
                        choice = "sum"
                    if choice == "sum":
                        agg_col = {"table": tgt["table"], "col": amt, "i": tgt["i"], "text": tgt["text"]}
                    else:
                        agg = "count"
                else:
                    agg = "count"
            elif agg == "avg" and not numeric:
                tgt = next((it for it in tables if id(it) not in used), None)
                if tgt and cat.tables[tgt["table"]].amount:
                    agg_col = {"table": tgt["table"], "col": cat.tables[tgt["table"]].amount, "i": tgt["i"], "text": tgt["text"]}
                else:
                    llm.append("average of what?")
        if agg_col:
            group_items = [g for g in group_items if not (g["kind"] == "table" and g["table"] == agg_col["table"])]
        if agg_col and not metric:
            t, c = agg_col["table"], agg_col["col"]
            metric = {"name": f"{agg}_{c}", "label": f"{ {'sum': 'total', 'avg': 'average'}[agg]} {c.replace('_', ' ')}",
                      "base": t, "expr": f"{t}.{c}", "agg": agg, "date": None}

        # implicit grouping: a measure plus a table that isn't the measure's own
        if (metric or agg == "count") and not group_items:
            filt_tables = {it["table"] for it in vals}
            for it in tables:
                tt = it["table"]
                if metric and (tt == metric["base"] or tt in self._metric_tables(metric) and tt not in metric.get("grain", {})):
                    continue
                if agg == "count" and not metric and it["i"] > agg_pos >= 0 and it is next(
                        (x for x in tables if x["i"] > agg_pos), None):
                    continue                          # the thing being counted
                if tt in filt_tables:
                    continue
                if metric or a.tops:
                    group_items.append(it)
                    used.add(id(it))
                    break
        # ---- base table -----------------------------------------------------------------
        count_target = None
        if metric:
            g = group_items[0]["table"] if group_items else None
            gt = cat.tables[g].view_of or g if g else None
            grain = metric.get("grain", {})
            if gt in grain:
                metric = dict(metric, **grain[gt])
            base = metric["base"]
        elif agg == "count":
            count_target = next((it for it in tables if it["i"] > agg_pos and id(it) not in used), None) \
                or next((it for it in tables if id(it) not in used), None)
            base = count_target["table"] if count_target else None
            if base is None:
                cands = [it["table"] for it in vals + cols if id(it) not in used]
                base = cands[0] if cands else None
        else:
            free = [it for it in tables if id(it) not in used]
            base = free[0]["table"] if free else None
            if base is None:
                cands = [it["table"] for it in cols + vals if id(it) not in used]
                base = cands[0] if cands else None
        if base is None:
            llm.append("no table found for the question")
            return None
        # a view that extends the base row for row can stand in for it
        refs = {it["table"] for it in cols + vals + group_items}
        for r in refs:
            v = cat.tables.get(r)
            if v and v.view_of and (v.view_of == base or v.view_of == (cat.tables[base].view_of or "")):
                base = r if v.view_of == base else base
        bview = cat.tables[base]

        def remap(t):
            """A column of the base's own table is read from the base view."""
            if bview.view_of and t == bview.view_of:
                return base
            return t

        plan = Plan(base=base, metric=metric, notes=notes)
        mexpr = None
        if metric:
            mexpr = self._metric_sql(metric, remap)
            for w in metric.get("where", "").split(" AND ") if metric.get("where") else []:
                plan.where.append(Cond(self._remap_sql(w, remap), self._sql_tables(w, remap)))
        elif agg == "count":
            mexpr = "COUNT(*)"

        # ---- filters from values --------------------------------------------------------
        by_col = {}
        for it in vals:
            if id(it) in used:
                continue
            by_col.setdefault((remap(it["table"]), it["col"], it["neg"]), []).extend(it["values"])
        for (t, c, neg), vs in by_col.items():
            vs = list(dict.fromkeys(vs))
            col = f"{t}.{c}"
            pos = f"{col} = {_q(vs[0])}" if len(vs) == 1 else f"{col} IN ({', '.join(_q(v) for v in vs)})"
            neg_sql = f"{col} <> {_q(vs[0])}" if len(vs) == 1 else f"{col} NOT IN ({', '.join(_q(v) for v in vs)})"
            plan.where.append(Cond(neg_sql if neg else pos, {t}, pos if neg else ""))

        # ---- time ---------------------------------------------------------------------
        date_col = None
        dcols = [it for it in cols if cat.tables[it["table"]].columns[it["col"]].kind == "date" and id(it) not in used]
        dcols = [it for it in dcols if remap(it["table"]) == base or cat.tables[base].view_of == it["table"]
                 or (metric and it["table"] in self._metric_tables(metric))]
        if dcols:
            date_col = f"{remap(dcols[0]['table'])}.{dcols[0]['col']}"
        elif metric and metric.get("date"):
            date_col = self._remap_sql(metric["date"], remap)
        elif any(it["neg"] for it in tables if it["table"] != base) and not (bview.date and bview.date != "created_at"):
            nt = next(it["table"] for it in tables if it["neg"] and it["table"] != base)
            if cat.tables[nt].date:
                date_col = f"{nt}.{cat.tables[nt].date}"
        elif bview.date and bview.date != "created_at":
            date_col = f"{base}.{bview.date}"
        else:
            # the base only has a row-creation time: a filtered table with a real
            # business date ("absent yesterday" -> attendance.date) is meant
            for it in vals + cols:
                t = cat.tables[remap(it["table"])]
                if t.date and t.date != "created_at":
                    date_col = f"{remap(it['table'])}.{t.date}"
                    break
            if date_col is None and bview.date:
                date_col = f"{base}.{bview.date}"
        for sp in a.times:
            if date_col is None:
                llm.append(f'no date to apply "{sp.label}" to')
                break
            start, end, label = sp.start, sp.end, sp.label
            if sp.vague:
                key = "vague:" + sp.label
                opts = [("last 7 days", 7), ("last 30 days", 30), ("last 90 days", 90)]
                days = b.get(key)
                if days is None:
                    slots.append(Slot(key, "time", f'How far back is "{sp.label}"?',
                                      [Option(lbl, d) for lbl, d in opts], persist=True))
                    days = self.defaults.get("vague_days", 30)
                start = today - dt.timedelta(days=days - 1)
                label = f"{sp.label} = last {days} days"
            plan.where.append(Cond(f"{date_col} >= '{start.isoformat()}' AND {date_col} < '{end.isoformat()}'",
                                   self._sql_tables(date_col, remap)))
            notes.append(f"{label}: {start.isoformat()} to {(end - dt.timedelta(days=1)).isoformat()}"
                         f" on {date_col}")

        # ---- comparisons --------------------------------------------------------------
        numeric_items = [it for it in cols if cat.tables[it["table"]].columns[it["col"]].kind == "number"]
        for pos, op, v1, v2, money in a.cmps:
            target = None
            before = [it for it in numeric_items + concept_items if it["j"] <= pos and pos - it["j"] <= 4]
            after = [it for it in numeric_items + concept_items if it["i"] >= pos and it["i"] - pos <= 3]
            pick = (before[-1] if before else after[0] if after else None)
            if pick and pick["kind"] == "concept":
                target = "metric"
            elif pick:
                target = f"{remap(pick['table'])}.{pick['col']}"
            elif metric and (group_items or money):
                target = "metric"
            elif bview.amount and (money or v1 >= 1000 or any(abs(w - pos) <= 3 for w in a.amount_words)):
                target = f"{base}.{bview.amount}"
            if target is None:
                llm.append("could not tell what the number compares")
                continue
            val = (f"BETWEEN {_n(v1)} AND {_n(v2)}" if op == "between" else f"{op} {_n(v1)}")
            if target == "metric":
                if not (group_items or time_unit):
                    llm.append("a condition on a total without a breakdown")
                    continue
                plan.having.append(f"{mexpr} {val}")
            else:
                plan.where.append(Cond(f"{target} {val}", self._sql_tables(target, remap)))

        # ---- magnitude words ("big invoices") --------------------------------------------
        for it in mags:
            if a.tops and any(abs(it["i"] - p) <= 2 for p, *_ in a.tops):
                continue                                  # "most expensive" is an ordering
            col = bview.amount
            if not col:
                llm.append(f'"{it["text"]}" has no amount to measure')
                continue
            qs = self.quantiles(base, col) if self.quantiles else None
            if not qs:
                continue
            key = f"mag:{it['text']}:{base}.{col}"
            hi = it["level"] == "high"
            opts = ([Option(f"{col.replace('_', ' ')} above ₹{qs[1]:,.0f} (top 25%)", (">", qs[1])),
                     Option(f"{col.replace('_', ' ')} above ₹{qs[2]:,.0f} (top 10%)", (">", qs[2]))] if hi else
                    [Option(f"{col.replace('_', ' ')} below ₹{qs[0]:,.0f} (bottom half)", ("<", qs[0])),
                     Option(f"{col.replace('_', ' ')} below ₹{qs[3]:,.0f} (bottom 25%)", ("<", qs[3]))])
            choice = b.get(key)
            if choice is None:
                slots.append(Slot(key, "magnitude", f'What counts as "{it["text"]}"?', opts))
                choice = opts[0].value
            plan.where.append(Cond(f"{base}.{col} {choice[0]} {_n(choice[1])}", {base}))
            notes.append(f'"{it["text"]}" = {base}.{col} {choice[0]} {choice[1]:,.0f}')

        # ---- negated tables ("customers with no invoices last month") --------------------
        # The time phrase then belongs to the missing rows, so it moves inside
        # the NOT EXISTS with them.
        for it in tables:
            if it["neg"] and remap(it["table"]) != base:
                nt = remap(it["table"])
                inside = [c for c in plan.where if c.tables == {nt}]
                plan.where = [c for c in plan.where if c not in inside]
                pos = " AND ".join(c.sql for c in inside) or "1 = 1"
                plan.where.append(Cond("", {nt}, pos))
                notes.append(f"{self.noun(base)} with no matching {self.noun(nt)}" +
                             (" in that period" if inside else ""))

        # ---- select, group, order --------------------------------------------------------
        def label_of(t):
            tv = cat.tables[t]
            d = tv.display
            if d and tv.columns[d].kind == "fk":
                ft = tv.columns[d].fk[0]
                plan.display_joins.append((t, d, ft))
                return f"{ft}.{cat.tables[ft].display}", self.noun(ft)
            return f"{t}.{d}", self.noun(t) if d in ("name", "full_name", "title") else d

        for g in group_items:
            gt = remap(g["table"])
            if g["kind"] == "table":
                sql, alias = label_of(gt)
                plan.group.append((sql, alias.replace(" ", "_")))
                if "id" in cat.tables[gt].columns:
                    plan.group_keys.append(f"{gt}.id")
            else:
                plan.group.append((f"{gt}.{g['col']}", g["col"]))
        if time_unit:
            if date_col is None:
                llm.append("a trend needs a date")
            else:
                plan.group.append((_bucket(date_col, time_unit), time_unit))
                notes.append(f"by {time_unit} of {date_col}")

        limit_default = self.defaults.get("list_limit", 50)
        # "which customer ..." asks for one, "top customers" for a list: the
        # number of the thing being ranked decides
        if group_items:
            last = toks[group_items[0]["j"] - 1]
            ranked_plural = last.w != last.s
        else:
            ranked_plural = a.plural_tables
        tops = a.tops
        if mexpr:
            alias = (metric["name"] if metric else "count")
            sel = f"ROUND({mexpr}, 2)" if metric and metric.get("unit") == "₹" else mexpr
            plan.select = list(plan.group) + [(sel, alias)]
            if not metric:
                plan.metric = {"name": "count", "agg": "count", "label": "count"}
            if order_target and not tops:
                plan.order.append((alias, True))
            if tops:
                pos, n, way, explicit = tops[0]
                n = n or (self.defaults.get("top_n", 10) if ranked_plural else 1)
                if way in ("recent", "oldest") and date_col and not group_items:
                    plan.order.append((date_col, way == "recent"))
                else:
                    plan.order.append((alias, way != "asc"))
                plan.limit = n
                if not plan.group:
                    llm.append("'top' without anything to rank")
            elif time_unit:
                plan.order.append((time_unit, False))
            elif plan.group:
                plan.order.append((alias, True))
                plan.limit = 100
        else:
            # plain listing
            sql, alias = label_of(base)
            sel = [(sql, alias.replace(" ", "_"))]
            seen = {sql}

            def add(s, al):
                if s not in seen and len(sel) < 7:
                    seen.add(s)
                    sel.append((s, al))

            for it in cols:
                add(f"{remap(it['table'])}.{it['col']}", it["col"])
            for c in bview.columns.values():
                if c.kind == "fk" and c.not_null and c.name != "tenant_id" and c.fk[0] in cat.tables \
                        and sum(1 for t, _d, _f in plan.display_joins if t == base) < 2 and c.name != bview.display:
                    ft = c.fk[0]
                    if cat.tables[ft].display and cat.tables[ft].columns[cat.tables[ft].display].kind != "fk":
                        plan.display_joins.append((base, c.name, ft))
                        add(f"{ft}.{cat.tables[ft].display}", self.noun(ft).replace(" ", "_"))
            if bview.date and bview.date != "created_at":
                add(f"{base}.{bview.date}", bview.date)
            if bview.amount:
                add(f"{base}.{bview.amount}", bview.amount)
            for c in bview.columns.values():
                if c.kind == "enum" or (c.kind == "number" and c.comment.startswith("derived")):
                    add(f"{base}.{c.name}", c.name)
            for (t, c, _neg) in by_col:
                add(f"{t}.{c}", c)
            plan.select = sel
            if tops:
                pos, n, way, explicit = tops[0]
                n = n or (self.defaults.get("top_n", 10) if ranked_plural else 1)
                if way in ("recent", "oldest"):
                    if not date_col:
                        llm.append("'latest' needs a date")
                    else:
                        plan.order.append((date_col, way == "recent"))
                else:
                    nxt = ([order_target] if order_target and order_target["kind"] == "column" else []) or \
                          [it for it in numeric_items if 0 <= it["i"] - pos <= 3] or \
                          [it for it in numeric_items if 0 <= pos - it["j"] <= 3]
                    if nxt:
                        plan.order.append((f"{remap(nxt[0]['table'])}.{nxt[0]['col']}", way != "asc"))
                    elif bview.amount:
                        plan.order.append((f"{base}.{bview.amount}", way != "asc"))
                    else:
                        llm.append("'top' by what?")
                plan.limit = n
            else:
                if a.order_by:
                    tgt = next((it for it in numeric_items + cols if it["i"] > a.order_by[0]), None)
                    if tgt:
                        plan.order.append((f"{remap(tgt['table'])}.{tgt['col']}", True))
                if not plan.order:
                    if bview.date:
                        plan.order.append((f"{base}.{bview.date}", True))
                    else:
                        plan.order.append((sql, False))
                plan.limit = limit_default
        return plan

    # -- sql bits ----------------------------------------------------------------------------
    def _metric_tables(self, metric):
        return self._sql_tables(" ".join(str(metric.get(k) or "") for k in ("expr", "date", "where")), lambda t: t)

    def _sql_tables(self, sql, remap):
        return {remap(t) for t in re.findall(r"\b([a-z_][a-z0-9_]*)\.[a-z_]", sql or "") if t in self.cat.tables}

    def _remap_sql(self, sql, remap):
        return re.sub(r"\b([a-z_][a-z0-9_]*)\.(?=[a-z_])", lambda m: remap(m.group(1)) + "." if m.group(1) in self.cat.tables
                      else m.group(0), sql)

    def _metric_sql(self, metric, remap):
        agg = metric["agg"].upper()
        expr = metric["expr"]
        if expr == "*":
            return "COUNT(*)"
        return f"{agg}({self._remap_sql(expr, remap)})"


def _q(v):
    return "'" + str(v).replace("'", "''") + "'"


def _n(x):
    return str(int(x)) if float(x).is_integer() else f"{x:.2f}"


def _bucket(col, unit):
    if unit == "day":
        return f"date({col})"
    if unit == "week":
        return f"strftime('%Y-W%W', {col})"
    if unit == "quarter":
        return f"strftime('%Y', {col}) || '-Q' || ((CAST(strftime('%m', {col}) AS INTEGER) + 2) / 3)"
    if unit == "year":
        return f"strftime('%Y', {col})"
    return f"strftime('%Y-%m', {col})"

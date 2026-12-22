"""The linking index: phrase -> what it can mean in this database.

One dictionary keyed by tuples of stemmed words holds every phrase that can
name something: table names and aliases, column names and aliases, business
concepts, and the values stored in short text columns (customer names,
statuses, departments). Matching a question is greedy longest-match over its
words: O(L x P) dictionary probes for L words and longest phrase P (<= 6),
independent of database size.

Space is O(total words in indexed phrases): long free text (notes,
addresses) and high-cardinality columns are never indexed. A character
trigram index over the single-word vocabulary catches typos in
O(trigrams x postings) for the few words nothing else explains.
"""
import json
import pickle
import sqlite3
from collections import Counter, defaultdict

from .text import STOP, ident_words, stems, tokens, trigrams

MAX_PHRASE = 6
MAX_DISTINCT = 3000          # a column with more distinct values is not entity-like
MAX_AVG_LEN = 40             # longer values are prose, not names
MIRROR_SHARE = 0.9           # a column whose values are copies of a parent's names is not indexed
GENERIC_PARTS = set(stems("""traders trader enterprise enterprises industries industry pvt ltd limited and sons co company
solutions solution group the of corporation corp private llp mart store stores works agency agencies house brothers
international india""".split()))
GENERIC_COLUMNS = {"name", "status", "date", "type", "code", "id", "amount", "total", "quantity", "value", "title"}


class Index:
    def __init__(self):
        self.phrases = defaultdict(list)     # tuple(stems) -> [entry]
        self.tri = defaultdict(set)          # trigram -> {single-word key}
        self.lexicon = {}
        self.column_values = {}              # (table, column) -> number of distinct values indexed
        self.rows = {}                       # table -> row count when built
        self.mirrors = {}                    # (table, column) -> (parent table, column) it copies

    # -- building ----------------------------------------------------------------
    def add(self, phrase_words, entry):
        key = tuple(phrase_words)
        if not key or len(key) > MAX_PHRASE:
            return
        lst = self.phrases[key]
        if entry not in lst:
            lst.append(entry)

    def build(self, cat, db_path, lexicon):
        self.lexicon = lexicon
        exclude = set(lexicon.get("exclude_tables", []))
        skip = set(lexicon.get("skip_columns", []))
        aliases = lexicon.get("table_aliases", {})
        col_aliases = lexicon.get("column_aliases", {})
        db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        for t in cat.tables.values():
            try:
                self.rows[t.name] = db.execute(f'SELECT COUNT(*) FROM "{t.name}"').fetchone()[0]
            except sqlite3.Error:
                self.rows[t.name] = 0
        for t in cat.tables.values():
            if t.name in exclude:
                continue
            # tables: their own name and aliases
            words = ident_words(t.name)
            self.add(words, ("table", t.name))
            if t.name.endswith("_log"):                 # wastage_log is also just "wastage"
                self.add(words[:-1], ("table", t.name))
            for a in aliases.get(t.name, []):
                self.add(stems(tokens(a)), ("table", t.name))
            for c in t.columns.values():
                if c.name in skip or c.kind in ("id",):
                    continue
                key = f"{t.name}.{c.name}"
                if c.kind != "fk":
                    w = ident_words(c.name)
                    if len(w) > 1 or c.name not in GENERIC_COLUMNS:
                        self.add(w, ("column", t.name, c.name))
                for a in col_aliases.get(key, []):
                    self.add(stems(tokens(a)), ("column", t.name, c.name))
                # values: enums from the schema, plus short text actually stored.
                # An empty table's values would only lead to empty answers.
                if not self.rows.get(t.name):
                    continue
                vals = list(c.enum or ())
                if c.kind == "text" and not t.view_of:
                    stored = self._distinct(db, t.name, c.name)
                    parent = self._mirror_of(db, cat, t, stored)
                    if parent:
                        self.mirrors[(t.name, c.name)] = parent
                        continue
                    vals += stored
                elif c.kind == "enum" and t.view_of:
                    vals += self._distinct(db, t.name, c.name)
                vals = list(dict.fromkeys(v for v in vals if v))
                if not vals:
                    continue
                self.column_values[(t.name, c.name)] = len(vals)
                df = Counter(w for v in vals for w in set(stems(tokens(v))))
                for v in vals:
                    ws = stems(tokens(v))
                    self.add(ws, ("value", t.name, c.name, v, True))
                    if len(ws) > 1:
                        for w in set(ws):
                            if len(w) >= 3 and w not in GENERIC_PARTS and not w.isdigit() \
                                    and df[w] <= max(2, 0.2 * len(vals)):
                                self.add((w,), ("value", t.name, c.name, v, False))
        for name, spec in lexicon.get("concepts", {}).items():
            for term in spec["terms"]:
                self.add(stems(tokens(term)), ("concept", name))
        for word, level in lexicon.get("magnitude", {}).items():
            self.add(stems(tokens(word)), ("magnitude", level))
        db.close()
        for key in self.phrases:
            if len(key) == 1:
                for g in trigrams(key[0]):
                    self.tri[g].add(key[0])
        self.phrases = dict(self.phrases)
        self.tri = dict(self.tri)
        return self

    @staticmethod
    def _distinct(db, table, col):
        try:
            n, avg = db.execute(f'SELECT COUNT(DISTINCT "{col}"), AVG(LENGTH("{col}")) FROM "{table}"').fetchone()
        except sqlite3.Error:
            return []
        if not n or n > MAX_DISTINCT or (avg or 0) > MAX_AVG_LEN:
            return []
        return [r[0] for r in db.execute(f'SELECT DISTINCT "{col}" FROM "{table}" WHERE "{col}" IS NOT NULL')
                if isinstance(r[0], str)]

    def _mirror_of(self, db, cat, t, values):
        """(parent, column) when `values` are copies of the names in a table
        that `t` points to (invoice_items.product_name copies products.name):
        a question naming a product then means products, joined, not the copy."""
        if not values:
            return None
        mine = set(values)
        for c in t.columns.values():
            if not c.fk or c.fk[0] not in cat.tables:
                continue
            parent = cat.tables[c.fk[0]]
            if not parent.display or parent.columns.get(parent.display, None) is None:
                continue
            theirs = set(self._distinct(db, parent.name, parent.display))
            if theirs and len(mine & theirs) >= MIRROR_SHARE * len(mine):
                return (parent.name, parent.display)
        return None

    # -- lookup ------------------------------------------------------------------
    def match(self, words, start, end):
        """Greedy longest phrases over words[start:end]: [(i, j, entries)]."""
        out, i = [], start
        while i < end:
            for n in range(min(MAX_PHRASE, end - i), 0, -1):
                if n == 1 and words[i] in STOP:
                    continue
                hit = self.phrases.get(tuple(words[i:i + n]))
                if hit:
                    out.append((i, i + n, hit))
                    i += n
                    break
            else:
                i += 1
        return out

    def fuzzy(self, word, min_sim=0.5, limit=3):
        """Single-word keys that look like `word` (typos), by trigram Jaccard."""
        g = trigrams(word)
        cand = Counter()
        for x in g:
            for k in self.tri.get(x, ()):
                cand[k] += 1
        scored = []
        for k, shared in cand.items():
            sim = shared / (len(g) + len(trigrams(k)) - shared)
            if sim >= min_sim and abs(len(k) - len(word)) <= 3:
                scored.append((sim, k))
        scored.sort(reverse=True)
        return scored[:limit]

    # -- storage -----------------------------------------------------------------
    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"phrases": self.phrases, "tri": self.tri, "lexicon": self.lexicon, "rows": self.rows,
                         "column_values": self.column_values, "mirrors": self.mirrors}, f,
                        protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path):
        self = cls()
        with open(path, "rb") as f:
            d = pickle.load(f)
        self.phrases, self.tri, self.lexicon, self.column_values = d["phrases"], d["tri"], d["lexicon"], d["column_values"]
        self.rows, self.mirrors = d["rows"], d["mirrors"]
        return self


def load_lexicon(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

"""Schema catalog and join planner.

The foreign-key graph is small (tens of tables), so every shortest join path
is computed once when the catalog is built (Dijkstra from each table:
O(V (V + E) log V)) and stored as a next-hop table. At query time a join
path is O(path length) to read, and a join tree over k tables is O(k * path).
"""
import heapq
import re
from dataclasses import dataclass, field

# Links every table has, which would make any two tables "two hops apart"
# through a hub and give nonsense joins.
HUB_TABLES = {"tenants"}
# Audit links (created_by, recorded_by ...) are real but rarely what a
# question means, so they cost more than a business link.
AUDIT_TABLES = {"profiles"}
AUDIT_COST = 4

DISPLAY_PREF = ("name", "full_name", "title", "code", "sku", "key", "period", "label")
DATE_AVOID = re.compile(r"(^|_)(due|valid|expected|updated|next|until|purchased|join|last)(_|$)")
ID_LIKE = re.compile(r"(^id$|_id$)")


@dataclass
class Column:
    name: str
    pgtype: str
    comment: str = ""
    not_null: bool = False
    primary: bool = False
    fk: tuple = None           # (table, column)
    enum: tuple = None         # allowed values from CHECK ... IN or an enum type
    kind: str = ""             # id | fk | number | date | bool | enum | text


@dataclass
class Table:
    name: str
    columns: dict = field(default_factory=dict)
    display: str = ""          # the column that names a row: name, invoice_number ...
    date: str = ""             # the date a question about "when" means by default
    amount: str = ""           # the money column "over 50000" means by default
    view_of: str = ""          # for a view: the table it extends row for row


class Catalog:
    def __init__(self):
        self.tables = {}
        self.views = {}
        self.adj = {}          # table -> [(cost, other, (left_t, left_c, right_t, right_c))]
        self.hop = {}          # (a, b) -> (next table, edge)
        self.dist = {}         # (a, b) -> cost
        self.one_to_one = set()  # edges that cannot multiply rows (view.id = table.id)

    # -- derived facts ---------------------------------------------------------
    def finish(self):
        for t in self.tables.values():
            for c in t.columns.values():
                c.kind = _kind(c)
            t.display = _display(t)
            t.date = _date(t)
            t.amount = _amount(t)
        self._graph()
        return self

    def _graph(self):
        self.adj = {n: [] for n in self.tables}
        self.one_to_one = set()
        for t in self.tables.values():
            if t.view_of and t.view_of in self.tables and "id" in t.columns:
                edge = (t.name, "id", t.view_of, "id")
                self.one_to_one.add(edge)
                self.adj[t.name].append((1, t.view_of, edge))
                self.adj[t.view_of].append((1, t.name, edge))
            for c in t.columns.values():
                if not c.fk or c.fk[0] not in self.tables or c.fk[0] in HUB_TABLES or t.name in HUB_TABLES:
                    continue
                other = c.fk[0]
                cost = AUDIT_COST if other in AUDIT_TABLES else 1
                edge = (t.name, c.name, other, c.fk[1])
                self.adj[t.name].append((cost, other, edge))
                self.adj[other].append((cost, t.name, edge))
        self.hop, self.dist = {}, {}
        for src in self.tables:
            best = {src: 0}
            first = {}
            pq = [(0, src, None, None)]
            while pq:
                d, u, via, e0 = heapq.heappop(pq)
                if d > best.get(u, 1e9):
                    continue
                if via is not None:
                    first.setdefault(u, (via, e0))
                for cost, v, edge in sorted(self.adj[u], key=lambda x: (x[0], x[1], x[2])):
                    nd = d + cost
                    if nd < best.get(v, 1e9):
                        best[v] = nd
                        heapq.heappush(pq, (nd, v, v if u == src else via, edge if u == src else e0))
            for v, d in best.items():
                self.dist[(src, v)] = d
            for v, (nxt, edge) in first.items():
                self.hop[(src, v)] = (nxt, edge)

    def add_view(self, name, cols, base, values=None, identity=True):
        """Register a view. `cols` is [(name, pgtype)]. Columns it shares with
        `base` keep their meaning (type, foreign key, enum). With `identity`
        the view has one row per base row and joins to it on id at no fan-out."""
        b = self.tables.get(base)
        t = Table(name=name, view_of=base if (b and identity) else "")
        for cname, pgtype in cols:
            if b and cname in b.columns:
                src = b.columns[cname]
                t.columns[cname] = Column(cname, src.pgtype, src.comment, src.not_null, src.primary, src.fk, src.enum)
            else:
                t.columns[cname] = Column(cname, pgtype, "derived in the ERP's view")
            vals = (values or {}).get(cname)
            if vals and t.columns[cname].enum is None:
                t.columns[cname].enum = tuple(vals)
        self.tables[name] = t
        return t

    def fans_out(self, edge, from_table):
        """True if walking `edge` away from `from_table` can multiply rows
        (from the one side of a foreign key to the many side)."""
        lt, _lc, rt, _rc = edge
        return edge not in self.one_to_one and from_table == rt and lt != rt

    def path(self, a, b):
        """[(edge), ...] from table a to table b, or None if unconnected."""
        if a == b:
            return []
        if (a, b) not in self.hop:
            return None
        out, cur = [], a
        while cur != b:
            nxt, edge = self.hop[(cur, b)]
            out.append(edge)
            cur = nxt
        return out

    def ties(self, a, b):
        """Other foreign keys that link a and b directly, when there is more
        than one (bom_items has two links to products)."""
        return [e for _c, o, e in self.adj.get(a, []) if o == b]

    def join_tree(self, base, needed):
        """Edges that connect `base` to every table in `needed`, by the union
        of shortest paths (a Steiner-tree approximation). O(k * path)."""
        edges, seen = [], set()
        for t in needed:
            if t == base:
                continue
            p = self.path(base, t)
            if p is None:
                return None
            for e in p:
                if e not in seen:
                    seen.add(e)
                    edges.append(e)
        return edges

    # -- prompt text -------------------------------------------------------------
    def describe(self, table, columns=None, max_enum=12):
        """One compact line per table for a model prompt."""
        t = self.tables[table]
        parts = []
        for c in t.columns.values():
            if columns is not None and c.name not in columns:
                continue
            s = c.name
            tag = {"number": "num", "date": "date", "bool": "bool"}.get(c.kind)
            if c.fk:
                s += f"→{c.fk[0]}.{c.fk[1]}"
            elif tag:
                s += f" {tag}"
            if c.enum:
                vals = c.enum[:max_enum]
                s += " {" + "|".join(vals) + ("|…" if len(c.enum) > max_enum else "") + "}"
            if c.comment and len(c.comment) < 60:
                s += f" /*{c.comment}*/"
            parts.append(s)
        return f"{table}(" + ", ".join(parts) + ")"


def _kind(c):
    t = c.pgtype.lower()
    if c.name == "id" or (c.primary and t == "uuid"):
        return "id"
    if c.fk:
        return "fk"
    if c.enum:
        return "enum"
    if re.match(r"(small|big)?int|integer|numeric|decimal|real|double|float|money|serial", t):
        return "number"
    if t.startswith(("timestamp", "date")):
        return "date"
    if t.startswith("time"):
        return "time"
    if t.startswith("bool"):
        return "bool"
    return "text"


def _display(t):
    cols = t.columns
    for p in DISPLAY_PREF:
        if p in cols:
            return p
    for c in cols.values():
        if c.name.endswith("_number") or c.name.endswith("_code"):
            return c.name
    for c in cols.values():
        if c.kind == "text" and c.not_null:
            return c.name
    for c in cols.values():                 # an aggregate view keyed by product_id is named by its product
        if c.kind == "fk" and c.name != "tenant_id":
            return c.name
    return next(iter(cols), "")


def _date(t):
    dates = [c for c in t.columns.values() if c.kind == "date"]
    good = [c for c in dates if not DATE_AVOID.search(c.name) and c.name != "created_at"]
    for c in good:
        if c.name.endswith(("_date", "_on", "_at")) or c.name == "date":
            return c.name
    if good:
        return good[0].name
    return "created_at" if "created_at" in t.columns else (dates[0].name if dates else "")


def _amount(t):
    pref = ("grand_total", "amount", "total", "net_total", "estimated_loss", "est_value", "price", "salary")
    for p in pref:
        if p in t.columns and t.columns[p].kind == "number":
            return p
    return ""

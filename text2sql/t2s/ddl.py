"""Read a folder of Postgres migrations into a Catalog and emit SQLite DDL.

Only what a query needs is kept: tables, columns, types, foreign keys, enum
values (CHECK ... IN (...) and CREATE TYPE ... AS ENUM) and the comments
written beside columns. Functions, policies, grants and DO blocks are
skipped. One pass over the text: O(size of the migrations).
"""
import os
import re

from .catalog import Catalog, Column, Table

_DOLLAR = re.compile(r"\$([A-Za-z_]*)\$.*?\$\1\$", re.S)
_NAME = r'(?:"?[A-Za-z_][A-Za-z0-9_]*"?\.)?"?([A-Za-z_][A-Za-z0-9_]*)"?'
_CREATE_TABLE = re.compile(r"\bcreate\s+table\s+(?:if\s+not\s+exists\s+)?" + _NAME + r"\s*\(", re.I)
_CREATE_TYPE = re.compile(r"\bcreate\s+type\s+" + _NAME + r"\s+as\s+enum\s*\(([^)]*)\)", re.I)
_CREATE_VIEW = re.compile(r"\bcreate\s+(?:or\s+replace\s+)?view\s+" + _NAME + r"(?:\s+with\s*\([^)]*\))?\s+as\s+(select\b.*?);", re.I | re.S)
_ALTER = re.compile(r"\balter\s+table\s+(?:if\s+exists\s+)?(?:only\s+)?" + _NAME + r"\s+(.*?);", re.I | re.S)
_REF = re.compile(r"\breferences\s+" + _NAME + r"\s*(?:\(\s*\"?(\w+)\"?\s*\))?", re.I)
_CHECK_IN = re.compile(r"\bcheck\s*\(\s*\"?(\w+)\"?\s+in\s*\(([^)]*)\)\s*\)", re.I)
_QUOTED = re.compile(r"'((?:[^']|'')*)'")
_TYPE_END = re.compile(r"\s+(?:not\s+null|null|default|primary|references|check|unique|generated|constraint|collate)\b", re.I)
_SKIP_SCHEMAS = ("auth.", "storage.", "extensions.")


def _blank_comments(text):
    """Same text with every -- comment replaced by spaces, so positions in it
    and in the original line up."""
    out = []
    for line in text.split("\n"):
        code, _c = _split_comment(line)
        out.append(code + " " * (len(line) - len(code)))
    return "\n".join(out)


def _split_comment(line):
    """(code, comment) for one line, ignoring -- inside quotes."""
    q = False
    for i, ch in enumerate(line):
        if ch == "'":
            q = not q
        elif not q and line.startswith("--", i):
            return line[:i], line[i + 2:].strip()
    return line, ""


def _balanced(text, start):
    """Index just past the ')' that closes the '(' before `start`."""
    depth, i, q = 1, start, False
    while i < len(text):
        ch = text[i]
        if ch == "'":
            q = not q
        elif not q:
            if text.startswith("--", i):
                j = text.find("\n", i)
                i = len(text) if j < 0 else j
                continue
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return i + 1
        i += 1
    return len(text)


def _items(body):
    """Split a CREATE TABLE body at top-level commas.

    Returns [(item_sql, comment)] where comment is the -- text written on the
    item's own line, after it or after its trailing comma."""
    items, cur, comment = [], [], ""
    depth, q = 0, False
    last_done = None              # index in items of the item just closed on this line
    for line in body.splitlines():
        code, com = _split_comment(line)
        if not code.strip():
            continue              # a comment on its own line describes no single column
        for ch in code:
            if ch == "'":
                q = not q
            if not q:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                elif ch == "," and depth == 0:
                    items.append(["".join(cur).strip(), comment])
                    cur, comment, last_done = [], "", len(items) - 1
                    continue
            cur.append(ch)
        cur.append(" ")
        if com:
            if "".join(cur).strip():
                comment = (comment + " " + com).strip()
            elif last_done is not None:
                items[last_done][1] = (items[last_done][1] + " " + com).strip()
        last_done = None
    if "".join(cur).strip():
        items.append(["".join(cur).strip(), comment])
    return [(a, b) for a, b in items if a]


def _quoted_values(s):
    return tuple(v.replace("''", "'") for v in _QUOTED.findall(s))


def _parse_column(item, comment, enums):
    m = re.match(r'\s*"?(\w+)"?\s+(.*)$', item, re.S)
    if not m:
        return None
    name, rest = m.group(1), m.group(2)
    end = _TYPE_END.search(" " + rest)
    pgtype = (rest[: end.start() - 1] if end else rest).strip().rstrip(",").lower()
    col = Column(name=name, pgtype=pgtype, comment=comment)
    col.not_null = bool(re.search(r"\bnot\s+null\b|\bprimary\s+key\b", rest, re.I))
    col.primary = bool(re.search(r"\bprimary\s+key\b", rest, re.I))
    r = _REF.search(rest)
    if r and not any(rest.lower().split("references", 1)[1].strip().startswith(s) for s in _SKIP_SCHEMAS):
        col.fk = (r.group(1), r.group(2) or "id")
    c = _CHECK_IN.search(rest)
    if c and c.group(1) == name:
        col.enum = _quoted_values(c.group(2))
    base = pgtype.split(".")[-1].strip('"')
    if base in enums:
        col.enum = enums[base]
    return col


def _apply_table_constraint(table, item):
    low = item.lower()
    fk = re.search(r"foreign\s+key\s*\(\s*\"?(\w+)\"?\s*\)\s*" + _REF.pattern, item, re.I)
    if fk:
        col = table.columns.get(fk.group(1))
        if col:
            col.fk = (fk.group(2), fk.group(3) or "id")
    for c in _CHECK_IN.finditer(item):
        col = table.columns.get(c.group(1))
        if col and col.enum is None:
            col.enum = _quoted_values(c.group(2))
    pk = re.search(r"primary\s+key\s*\(([^)]*)\)", low)
    if pk:
        for n in pk.group(1).split(","):
            col = table.columns.get(n.strip().strip('"'))
            if col:
                col.primary = True


def parse_migrations(folder):
    """Catalog of every table the migrations leave behind, in file order."""
    files = sorted(f for f in os.listdir(folder) if f.endswith(".sql"))
    cat = Catalog()
    enums = {}
    views = {}
    for f in files:
        text = _DOLLAR.sub(lambda m: " " * len(m.group(0)), open(os.path.join(folder, f), encoding="utf-8").read())
        bare = _blank_comments(text)
        # Statements are found in document order so an ALTER sees its CREATE.
        events = []
        for rx, kind in ((_CREATE_TYPE, "type"), (_CREATE_TABLE, "table"), (_ALTER, "alter"), (_CREATE_VIEW, "view")):
            for m in rx.finditer(bare):
                events.append((m.start(), kind, m))
        events.sort(key=lambda e: e[0])
        for _pos, kind, m in events:
            if kind == "type":
                enums[m.group(1)] = _quoted_values(m.group(2))
            elif kind == "table":
                name = m.group(1)
                if text[max(0, m.start(1) - 6): m.start(1)].lower().endswith(_SKIP_SCHEMAS):
                    continue
                end = _balanced(text, m.end())
                t = Table(name=name)
                for item, com in _items(text[m.end(): end - 1]):
                    head = item.split(None, 1)[0].lower()
                    if head in ("constraint", "primary", "unique", "foreign", "check", "exclude"):
                        continue
                    col = _parse_column(item, com, enums)
                    if col:
                        t.columns[col.name] = col
                for item, _c in _items(text[m.end(): end - 1]):
                    head = item.split(None, 1)[0].lower()
                    if head in ("constraint", "primary", "unique", "foreign", "check", "exclude"):
                        _apply_table_constraint(t, item)
                cat.tables.setdefault(name, t)
            elif kind == "alter":
                t = cat.tables.get(m.group(1))
                if not t:
                    continue
                body = m.group(2)
                for part in re.split(r",\s*(?=add\s|drop\s|rename\s|alter\s)", body, flags=re.I):
                    a = re.match(r"\s*add\s+(?:column\s+)?(?:if\s+not\s+exists\s+)?(.*)$", part, re.I | re.S)
                    if a and not re.match(r"\s*(constraint|primary|unique|foreign|check)\b", a.group(1), re.I):
                        col = _parse_column(a.group(1), "", enums)
                        if col:
                            t.columns.setdefault(col.name, col)
                        continue
                    if a:
                        _apply_table_constraint(t, a.group(1))
                        continue
                    d = re.match(r"\s*drop\s+(?:column\s+)?(?:if\s+exists\s+)?\"?(\w+)\"?", part, re.I)
                    if d and not re.match(r"\s*drop\s+(constraint|default|not)\b", part, re.I):
                        t.columns.pop(d.group(1), None)
                        continue
                    rn = re.match(r"\s*rename\s+column\s+\"?(\w+)\"?\s+to\s+\"?(\w+)\"?", part, re.I)
                    if rn and rn.group(1) in t.columns:
                        col = t.columns.pop(rn.group(1))
                        col.name = rn.group(2)
                        t.columns[col.name] = col
            elif kind == "view":
                views[m.group(1)] = m.group(2)
    cat.views = views
    cat.finish()
    return cat


_SQLITE_TYPE = [
    (re.compile(r"^(small|big)?int|^integer|^serial|^bigserial"), "INTEGER"),
    (re.compile(r"^(numeric|decimal|real|double|float|money)"), "REAL"),
    (re.compile(r"^bool"), "INTEGER"),
    (re.compile(r"^(date|time|timestamp)"), "TEXT"),
]


def sqlite_type(pgtype):
    t = pgtype.lower()
    if t.endswith("[]") or t.startswith(("json", "jsonb")):
        return "TEXT"
    for rx, out in _SQLITE_TYPE:
        if rx.search(t):
            return out
    return "TEXT"


def sqlite_ddl(cat):
    """CREATE TABLE / INDEX / VIEW statements for a local SQLite copy.

    Every foreign-key and date column gets an index, so joins and date
    filters are index lookups instead of scans."""
    out = []
    for t in cat.tables.values():
        cols = []
        pks = [c.name for c in t.columns.values() if c.primary]
        for c in t.columns.values():
            cols.append(f'"{c.name}" {sqlite_type(c.pgtype)}')
        if pks:
            cols.append("PRIMARY KEY (" + ", ".join(f'"{p}"' for p in pks) + ")")
        out.append(f'CREATE TABLE "{t.name}" (' + ", ".join(cols) + ");")
        for c in t.columns.values():
            if (c.fk or c.kind == "date") and not c.primary:
                out.append(f'CREATE INDEX "ix_{t.name}_{c.name}" ON "{t.name}"("{c.name}");')
    for name, body in getattr(cat, "views", {}).items():
        out.append(f'CREATE VIEW "{name}" AS {sqlite_view_sql(body)};')
    return out


# Postgres idioms in the ERP's views and their SQLite equivalents. Without
# these SQLite would not fail: `current_date - invoice_date` subtracts two
# strings as numbers and quietly returns garbage ages, so this list matters.
_VIEW_FIXES = [
    (re.compile(r"\bpublic\."), ""),
    (re.compile(r"\(\s*current_date\s*-\s*([\w.]+)\s*\)"),
     r"CAST(julianday(date('now','localtime')) - julianday(\1) AS INTEGER)"),
    (re.compile(r"\bnow\(\)\s*-\s*interval\s*'(\d+)\s*days?'", re.I), r"datetime('now','-\1 days')"),
    (re.compile(r"\bbool_or\(", re.I), "max("),
    (re.compile(r"\bbool_and\(", re.I), "min("),
    (re.compile(r"::\s*\w+(\[\])?"), ""),
    (re.compile(r"\bcurrent_date\b"), "date('now','localtime')"),
    (re.compile(r"\bnow\(\)"), "datetime('now')"),
]


def sqlite_view_sql(body):
    for rx, rep in _VIEW_FIXES:
        body = rx.sub(rep, body)
    return body

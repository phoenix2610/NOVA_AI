"""Read-only execution with a time limit.

Three layers, each enough on its own for the common cases:
  1. the connection is opened read-only (mode=ro) with PRAGMA query_only;
  2. the text must be a single SELECT / WITH statement;
  3. an authorizer lets SQLite itself refuse anything but reading the
     allowed tables and calling functions, which also stops ATTACH, PRAGMA
     and writes hidden inside a CTE.
A progress handler aborts any query that runs past the time budget.
"""
import re
import sqlite3
import time

_LEAD = re.compile(r"^\s*(with|select)\b", re.I)
_STRING = re.compile(r"'(?:[^']|'')*'")


class Unsafe(Exception):
    pass


def check_text(sql):
    s = sql.strip().rstrip(";").strip()
    bare = _STRING.sub("''", s)
    if ";" in bare:
        raise Unsafe("more than one statement")
    if not _LEAD.match(bare):
        raise Unsafe("only SELECT queries are allowed")
    if re.search(r"--|/\*", bare):
        s = re.sub(r"--[^\n]*", "", s)
    return s


class ReadOnlyDB:
    def __init__(self, path, allowed_tables, timeout_s=3.0, max_rows=500):
        self.db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
        self.db.execute("PRAGMA query_only = 1")
        self.allowed = set(allowed_tables)
        # the database's own views may read their base tables; a CTE written
        # in a query may not, or "WITH x AS (SELECT * FROM profiles)" would
        # read an excluded table
        kinds = dict(self.db.execute("SELECT name, type FROM sqlite_master WHERE type IN ('table', 'view')"))
        self.stored = set(kinds) | {"sqlite_master", "sqlite_schema"}
        self.views = {n for n, k in kinds.items() if k == "view"} & self.allowed
        self.timeout_s = timeout_s
        self.max_rows = max_rows
        self._deadline = 0.0
        self.db.set_authorizer(self._authorize)
        self.db.set_progress_handler(self._progress, 20000)

    def _authorize(self, action, arg1, arg2, dbname, source):
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ:
            if arg1 in self.allowed or source in self.views:
                return sqlite3.SQLITE_OK
            if arg1 not in self.stored:        # a CTE's own rows, not a table in the file
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_PRAGMA and arg1 in ("table_info", "query_only"):
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    def _progress(self):
        return 1 if time.perf_counter() > self._deadline else 0

    def explain(self, sql):
        """Compile without running: catches unknown columns and syntax errors."""
        s = check_text(sql)
        self._deadline = time.perf_counter() + self.timeout_s
        self.db.execute("EXPLAIN " + s).fetchall()
        return s

    def run(self, sql, limit=None):
        s = check_text(sql)
        self._deadline = time.perf_counter() + self.timeout_s
        cur = self.db.execute(s)
        cols = [d[0] for d in cur.description or []]
        rows = cur.fetchmany((limit or self.max_rows) + 1)
        truncated = len(rows) > (limit or self.max_rows)
        return cols, rows[: (limit or self.max_rows)], truncated

    def close(self):
        self.db.close()

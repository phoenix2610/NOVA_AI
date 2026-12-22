"""Build everything the engine loads, once, offline.

  data/erp.sqlite    local copy of the ERP schema, with SAMPLE DATA
  data/catalog.pkl   tables, columns, join graph and all-pairs join paths
  data/index.pkl     phrase index for schema linking

    python scripts/build.py [--migrations DIR] [--seed FILE]

Everything slow (parsing, shortest paths, scanning distinct values) runs
here, so a question at run time only does dictionary lookups.
"""
import argparse
import os
import pickle
import re
import sqlite3
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from t2s.ddl import parse_migrations, sqlite_ddl          # noqa: E402
from t2s.index import Index, load_lexicon                 # noqa: E402
import sample_data                                        # noqa: E402

ERP = os.path.expanduser("~/Desktop/factory_ERP/factory-erp/supabase")
DATA = os.path.join(ROOT, "data")
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")
ENUM_MAX = 12          # a derived text column with this few values is treated as an enum


def create_db(cat, path, rows):
    if os.path.exists(path):
        os.remove(path)
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode = OFF")
    failed = []
    for stmt in sqlite_ddl(cat):
        try:
            db.execute(stmt)
        except sqlite3.Error as e:
            failed.append((stmt[:60], str(e)))
    for table, items in rows.items():
        if not items:
            continue
        cols = list(cat.tables[table].columns)
        unknown = {k for r in items for k in r} - set(cols)
        if unknown:
            raise SystemExit(f"sample data for {table} has columns the schema lacks: {sorted(unknown)}")
        used = [c for c in cols if any(c in r for r in items[:50]) or any(c in r for r in items)]
        db.executemany(f'INSERT INTO "{table}" ({", ".join(chr(34) + c + chr(34) for c in used)}) '
                       f'VALUES ({", ".join("?" * len(used))})', [tuple(r.get(c) for c in used) for r in items])
    db.commit()
    db.execute("ANALYZE")
    db.commit()
    return db, failed


def view_base(sql):
    """(base table, identity) for a view: the table in its outer FROM, and
    identity when it selects base.* and so keeps one row per base row."""
    depth, top = 0, []
    for i, ch in enumerate(sql):           # blank out anything inside parentheses
        depth += (ch == "(") - (ch == ")")
        top.append(ch if depth == 0 and ch not in "()" else " ")
    m = re.search(r"\bfrom\s+(?:public\.)?(\w+)(?:\s+(?:as\s+)?(\w+))?", "".join(top), re.I)
    if not m:
        return None, False
    alias = m.group(2) if m.group(2) and m.group(2).lower() not in ("left", "join", "group", "where") else m.group(1)
    return m.group(1), bool(re.search(r"\b" + re.escape(alias) + r"\.\*", sql))


def guess_type(db, view, col):
    """pg type for a computed view column, from the values it holds."""
    vals = [r[0] for r in db.execute(f'SELECT DISTINCT "{col}" FROM "{view}" WHERE "{col}" IS NOT NULL LIMIT 200')]
    if not vals:
        return "text", []
    if all(isinstance(v, int) and v in (0, 1) for v in vals):
        return "boolean", []
    if all(isinstance(v, (int, float)) for v in vals):
        return "numeric", []
    if all(isinstance(v, str) and _ISO_DATE.match(v) for v in vals):
        return "date", []
    return "text", (sorted(vals) if len(vals) <= ENUM_MAX else [])


def register_views(cat, db):
    for name, sql in cat.views.items():
        try:
            info = db.execute(f'PRAGMA table_info("{name}")').fetchall()
            db.execute(f'SELECT 1 FROM "{name}" LIMIT 1').fetchall()
        except sqlite3.Error:
            continue
        if not info:
            continue
        base, identity = view_base(sql)
        b = cat.tables.get(base)
        cols, values = [], {}
        for _cid, cname, _decl, *_ in info:
            if b and cname in b.columns:
                cols.append((cname, b.columns[cname].pgtype))
                continue
            pg, vals = guess_type(db, name, cname)
            cols.append((cname, pg))
            if vals:
                values[cname] = vals
        cat.add_view(name, cols, base, values, identity=identity)
    cat.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--migrations", default=os.path.join(ERP, "migrations"))
    ap.add_argument("--seed", default=os.path.join(ERP, "seed.sql"))
    a = ap.parse_args()
    os.makedirs(DATA, exist_ok=True)
    t0 = time.perf_counter()
    cat = parse_migrations(a.migrations)
    t1 = time.perf_counter()
    rows = sample_data.generate(open(a.seed, encoding="utf-8").read())
    db_path = os.path.join(DATA, "erp.sqlite")
    db, failed = create_db(cat, db_path, rows)
    t2 = time.perf_counter()
    register_views(cat, db)
    t3 = time.perf_counter()
    db.close()
    lex = load_lexicon(os.path.join(DATA, "erp_lexicon.json"))
    idx = Index().build(cat, db_path, lex)
    t4 = time.perf_counter()
    with open(os.path.join(DATA, "catalog.pkl"), "wb") as f:
        pickle.dump(cat, f, protocol=pickle.HIGHEST_PROTOCOL)
    idx.save(os.path.join(DATA, "index.pkl"))
    n_fk = sum(1 for t in cat.tables.values() if not t.view_of for c in t.columns.values() if c.fk)
    print(f"schema   {len(cat.tables)} tables+views, {sum(len(t.columns) for t in cat.tables.values())} columns, "
          f"{n_fk} foreign keys   ({(t1 - t0) * 1000:.0f} ms)")
    print(f"sqlite   {sum(len(v) for v in rows.values())} sample rows in {sum(1 for v in rows.values() if v)} tables  "
          f"({(t2 - t1) * 1000:.0f} ms)   ddl failures: {failed or 'none'}")
    print(f"views    {[t.name for t in cat.tables.values() if t.name in cat.views]}  ({(t3 - t2) * 1000:.0f} ms)")
    print(f"index    {len(idx.phrases)} phrases, {len(idx.tri)} trigrams  ({(t4 - t3) * 1000:.0f} ms)")
    for f in ("erp.sqlite", "catalog.pkl", "index.pkl"):
        print(f"  {f:12s} {os.path.getsize(os.path.join(DATA, f)) / 1024:8.1f} KiB")


if __name__ == "__main__":
    main()

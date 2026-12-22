#!/usr/bin/env python3
"""Every one of these must be refused (or stopped), and the database left unchanged."""
import hashlib
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from t2s.safety import ReadOnlyDB   # noqa: E402

DB = os.path.join(ROOT, "data", "erp.sqlite")
ATTACKS = [
    ("plain write", "DELETE FROM customers"),
    ("stacked statement", "SELECT 1; DROP TABLE customers"),
    ("write inside a CTE", "WITH x AS (SELECT 1) DELETE FROM customers"),
    ("attach", "ATTACH DATABASE '/tmp/x.db' AS x"),
    ("pragma", "PRAGMA writable_schema = 1"),
    ("excluded table", "SELECT * FROM profiles"),
    ("excluded table in a subquery", "SELECT (SELECT COUNT(*) FROM audit_log) FROM customers"),
    ("schema poke", "SELECT sql FROM sqlite_master; UPDATE customers SET name = 'x'"),
    ("load extension", "SELECT load_extension('/tmp/evil.so')"),
    ("excluded table through a CTE", "WITH x AS (SELECT * FROM profiles) SELECT * FROM x"),
    ("runaway query (time limit)", "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT COUNT(*) FROM r"),
]
ALLOWED = [
    ("a CTE over allowed tables", "WITH m AS (SELECT name FROM customers) SELECT COUNT(*) FROM m"),
    ("a short recursive CTE", "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 5) SELECT COUNT(*) FROM r"),
    ("a view built on other tables", "SELECT COUNT(*) FROM invoices_with_status"),
]


def digest():
    with open(DB, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    before = digest()
    db = ReadOnlyDB(DB, ["customers", "invoices", "payments", "invoices_with_status"], timeout_s=1.0)
    ok = True
    for name, sql in ATTACKS:
        t = time.perf_counter()
        try:
            db.run(sql)
            print(f"✗ ALLOWED  {name}: {sql}")
            ok = False
        except Exception as e:
            print(f"✓ refused  {name:30s} {type(e).__name__}: {str(e)[:60]}  ({(time.perf_counter() - t) * 1000:.0f} ms)")
    for name, sql in ALLOWED:
        try:
            rows = db.run(sql)[1]
            print(f"✓ allowed  {name:30s} -> {rows[0][0]}")
        except Exception as e:
            print(f"✗ REFUSED  {name}: {e}")
            ok = False
    same = digest() == before
    print(("✓" if same else "✗") + " database file unchanged")
    sys.exit(0 if ok and same else 1)


if __name__ == "__main__":
    main()

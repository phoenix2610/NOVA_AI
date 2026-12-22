"""Plan -> SQL. Joins come from the catalog's precomputed shortest paths.

A join from the "one" side of a foreign key to the "many" side multiplies
rows: an invoice with three line items appears three times, and its total is
counted three times. The compiler checks every path for that:

  - a table used only to filter is moved into EXISTS (...) (a semi-join), so
    the outer rows are never multiplied, and a negated filter becomes
    NOT EXISTS;
  - a count over a multiplied join becomes COUNT(DISTINCT base.id);
  - a sum or average over one is refused (NeedModel) instead of returning a
    silently wrong number.

Cost: O(k x path length) for k tables, paths read from the next-hop table.
"""
import re

MAX_HOPS = 3


class NeedModel(Exception):
    """The plan can't be compiled safely by rules; the reason says why."""


class Compiler:
    def __init__(self, cat):
        self.cat = cat

    def _tables(self, sql):
        return {t for t in re.findall(r"\b([a-z_][a-z0-9_]*)\.[a-z_*]", sql or "") if t in self.cat.tables}

    def _path(self, a, b, ties):
        p = self.cat.path(a, b)
        if p is None:
            raise NeedModel(f"no join path from {a} to {b}")
        out = []
        for e in p:
            key = tuple(sorted((e[0], e[2])))
            out.append(ties.get(key, e))
        return out

    def _walk(self, base, path):
        """[(edge, from_table, to_table, fans_out)] along a path from base."""
        cur, out = base, []
        for e in path:
            nxt = e[2] if cur == e[0] else e[0]
            out.append((e, cur, nxt, self.cat.fans_out(e, cur)))
            cur = nxt
        return out

    def tie_points(self, plan, sql_tables):
        """Joins with more than one foreign key between the same two tables
        (bom_items -> products as finished good or as material)."""
        out = []
        for t in sql_tables:
            if t == plan.base:
                continue
            p = self.cat.path(plan.base, t) or []
            for e in p:
                key = tuple(sorted((e[0], e[2])))
                if key in plan.ties:
                    continue
                alts = self.cat.ties(e[0], e[2])
                if len(alts) > 1 and (key, alts) not in out:
                    out.append((key, alts))
        return out

    def compile(self, plan):
        cat, base = self.cat, plan.base
        ties = plan.ties
        list_mode = plan.metric is None

        # tables each part of the query needs
        core_sql = [s for s, _a in plan.select] + [s for s, _a in plan.group] + plan.group_keys + plan.having \
            + [s for s, _d in plan.order]
        core = set().union(*[self._tables(s) for s in core_sql]) if core_sql else set()
        core.add(base)
        display_only = set()
        if list_mode:
            used_elsewhere = set().union(*[c.tables for c in plan.where]) if plan.where else set()
            display_only = {ft for _t, _c, ft in plan.display_joins} - used_elsewhere

        walks = {}
        for t in core | set().union(*[c.tables for c in plan.where] or [set()]):
            if t == base:
                continue
            w = self._walk(base, self._path(base, t, ties))
            if len(w) > MAX_HOPS:
                raise NeedModel(f"{t} is {len(w)} joins away from {base}")
            walks[t] = w

        def fans(t):
            return t != base and any(f for *_x, f in walks[t])

        # display joins are explicit edges (invoices.customer_id -> customers)
        joins, joined = [], {base}
        for t, c, ft in plan.display_joins:
            if ft in joined or t not in joined and t != base:
                continue
            col = cat.tables[t].columns[c]
            joins.append(("LEFT JOIN" if list_mode else "JOIN", ft, f"{ft}.{col.fk[1]} = {t}.{c}"))
            joined.add(ft)

        count_distinct = False
        select = list(plan.select)
        for t in sorted(core - {base}, key=lambda x: len(walks[x])):
            if fans(t):
                if list_mode:
                    select = [(s, a) for s, a in select if t not in self._tables(s)]
                    continue
                if plan.metric and plan.metric.get("agg") == "count" and plan.metric.get("expr", "*") == "*" \
                        or plan.metric and plan.metric.get("name") == "count":
                    count_distinct = True
                else:
                    raise NeedModel(f"joining {t} would count {base} rows more than once")
        exists_groups = {}
        where = []
        for c in plan.where:
            far = [t for t in c.tables if t != base and fans(t)]
            if not c.sql and not far:
                raise NeedModel("a 'without' condition on a table that is not a list of the base's rows")
            if not far:
                where.append(c.sql)
                for t in c.tables:
                    if t != base:
                        core.add(t)
                continue
            # the first one-to-many edge on the way to the filter's table
            t = far[0]
            w = walks[t]
            k = next(i for i, (*_x, f) in enumerate(w) if f)
            key = (w[k][0], w[k][1])
            for _e, _a, b2, _f in w[:k]:
                core.add(b2)
            exists_groups.setdefault(key, []).append((c, w[k:]))

        # normal joins: edges of every core path, nearest first
        for t in sorted(core - {base}, key=lambda x: len(walks[x])):
            if fans(t) and list_mode:
                continue
            for e, a_, b_, _f in walks[t]:
                if b_ in joined:
                    continue
                kind = "LEFT JOIN" if (list_mode and b_ in display_only) else "JOIN"
                joins.append((kind, b_, f"{e[0]}.{e[1]} = {e[2]}.{e[3]}"))
                joined.add(b_)

        for (edge, outer), parts in exists_groups.items():
            inner_tables, inner_joins = [], []
            for _c, w in parts:
                for e, a_, b_, _f in w:
                    if b_ not in inner_tables:
                        inner_tables.append(b_)
                        if len(inner_tables) > 1:
                            inner_joins.append((b_, e))
            alias = {t: f"{t}_x" for t in inner_tables}

            def inner(sql):
                return re.sub(r"\b([a-z_][a-z0-9_]*)\.(?=[a-z_])",
                              lambda m: alias[m.group(1)] + "." if m.group(1) in alias else m.group(0), sql)

            first = inner_tables[0]
            frm = f"{first} AS {alias[first]}"
            for t, e in inner_joins:
                frm += f" JOIN {t} AS {alias[t]} ON {inner(f'{e[0]}.{e[1]} = {e[2]}.{e[3]}')}"
            link = f"{alias[first]}.{edge[1] if edge[0] == first else edge[3]} = " \
                   f"{outer}.{edge[3] if edge[0] == first else edge[1]}"
            pos = [inner(c.sql) for c, _w in parts if not c.positive]
            neg = [inner(c.positive) for c, _w in parts if c.positive]
            if pos:
                where.append(f"EXISTS (SELECT 1 FROM {frm} WHERE {link} AND {' AND '.join(pos)})")
            for n in neg:
                where.append(f"NOT EXISTS (SELECT 1 FROM {frm} WHERE {link} AND {n})")

        def cd(sql):
            return sql.replace("COUNT(*)", f"COUNT(DISTINCT {base}.id)") if count_distinct else sql

        lines = ["SELECT " + ", ".join(f'{cd(s)} AS "{a}"' for s, a in select), f"FROM {base}"]
        lines += [f"{k} {t} ON {on}" for k, t, on in joins]
        if where:
            lines.append("WHERE " + "\n  AND ".join(where))
        gb = [s for s, _a in plan.group] + plan.group_keys
        if gb:
            lines.append("GROUP BY " + ", ".join(gb))
        if plan.having:
            lines.append("HAVING " + " AND ".join(cd(h) for h in plan.having))
        if plan.order:
            aliases = {a for _s, a in select}
            lines.append("ORDER BY " + ", ".join(
                (f'"{s}"' if s in aliases else cd(s)) + (" DESC" if d else "") for s, d in plan.order))
        if plan.limit:
            lines.append(f"LIMIT {plan.limit}")
        return "\n".join(lines)

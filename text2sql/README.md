# text2sql: plain-English questions over the factory ERP, with a clarification engine

Ask "sales last month" and it asks which "sales" you mean, showing what each
reading would return. Remember the answer, and it never asks again. Ask "how
many employees were absent yesterday" and it answers in about 4 ms without a
model. Only questions the rules can't place (ratios, comparisons, "never")
go to a local model on CPU, with a prompt cut down to the 2–5 tables involved.

```
python scripts/build.py              # once: ERP migrations -> data/erp.sqlite (+ sample data), catalog, index
python cli.py                        # interactive;  :forget  :sql  :quit
python cli.py "top 5 customers by sales this year" --sql
python cli.py --no-llm ...           # rules only, never starts a model
python eval/run_eval.py [--no-llm] [--file heldout.jsonl] [--prompt cached] [--baseline 4]
python eval/test_safety.py           # hostile queries must be refused, the file left unchanged
```

**The data is sample data.** The schema is the real ERP schema (all 23
migrations in `factory-erp/supabase/migrations`, 49 tables, plus 6 views). The
rows are generated (`scripts/sample_data.py`, fixed seed, one tenant, June–Dec
2026). Categories and products come from the ERP's `seed.sql`.

## How a question flows

```
question ──► analyze ──────────────► interpret ──► compile ──► run (read-only SQLite)
             time spans               pick a meaning  joins from     │
             rule tags (top-N,        for each phrase  precomputed    ▼
             ">5 lakh", "by X",       → Plan + Slots   paths; EXISTS  answer
             "how many", "not")              │         for 1→many
             phrase index lookup             ▼
                                     clarification: run every option of every
                                     slot; ask only if the rows differ
             anything the rules can't place ──► model (gemma3:4b, CPU, pruned prompt)
                                                → EXPLAIN check → one repair try
```

| file | what it does |
|---|---|
| `t2s/ddl.py` | Reads Postgres migrations into a catalog (tables, columns, FKs, CHECK/enum values, column comments). Emits SQLite DDL and translates the ERP's views (`current_date - x`, `bool_or`, `interval`). |
| `t2s/catalog.py` | Join graph plus all-pairs shortest join paths. Knows which joins multiply rows. |
| `t2s/index.py` | Phrase index: table/column names, aliases, business terms and stored values → meanings. Trigram index for typos. |
| `t2s/timeparse.py` | "last month", "Q3", "since 1 Dec", "recently" (vague) → date ranges. |
| `t2s/parse.py` | Rules → Plan, and the guesses it made (Slots). |
| `t2s/compiler.py` | Plan → SQL. Semi-joins, COUNT(DISTINCT), refuses double counting. |
| `t2s/engine.py` | Clarification, cache, slow path, preferences. |
| `t2s/llm.py` | Ollama client (starts `ollama serve` if needed, stops it on exit), prompt builder, example picker. |
| `t2s/safety.py` | Read-only connection, SELECT-only check, SQLite authorizer, time limit. |
| `data/erp_lexicon.json` | The only domain-specific file: synonyms and what "sales", "wastage", "production" can mean. The engine runs without it. |

## Time and space, stage by stage

Symbols: L = words in the question; P = longest indexed phrase (6); V, E =
tables and foreign keys (55, 75 after removing the tenant hub); k = tables in
one query; h = join hops (≤ 3); s, m = open slots and options per slot.

### Build (offline, once: ~0.4 s)

| stage | time | space | why it's built this way |
|---|---|---|---|
| parse migrations | O(size of SQL) | O(columns) | One regex pass per statement kind, events sorted by position so an ALTER sees its CREATE. Function bodies (`$$…$$`) are blanked, never parsed. |
| join paths | O(V·(V+E)·log V): Dijkstra from each table | O(V²) next-hop table (2,258 entries) | A query then reads a path in O(h) instead of searching the graph. Storing next hops instead of whole paths saves a factor of V. The tenant hub is removed, otherwise every table would be "two hops" from every other. Audit links (`created_by → profiles`) cost 4. |
| phrase index | O(total words in indexed phrases) | 1,668 phrases, 115 KiB | Only short text columns are indexed (≤ 3,000 distinct values, average ≤ 40 characters): names, statuses, departments, never notes or addresses. Columns that copy a parent's names (`invoice_items.product_name`) are detected by value overlap and skipped, so "office chair" means products, joined, not three copies. Values of empty tables are skipped. |
| trigram index | O(vocabulary × word length) | 1,309 trigrams | Used only for words nothing else explains. |
| SQLite | | 3.9 MB | An index on every foreign key and every date column, plus `ANALYZE`, so joins and date filters are index lookups. |

### Per question

| stage | time | space | notes |
|---|---|---|---|
| normalize + time patterns | O(R·L), R ≈ 15 fixed patterns | O(L) | |
| rule tagging | O(L·K), K = longest rule phrase (3) | O(L) | |
| linking | O(L·P) hash probes | O(mentions) | Greedy longest match. Cost doesn't grow with rows or tables. A 3-word value like "Gupta & Sons" is one probe of a 3-tuple. |
| fuzzy fallback | O(g·postings) per leftover word | O(candidates) | Only for unexplained words of 4+ letters. |
| interpret | O(M·E) per pass, 2 passes | O(M) | M phrases with E meanings each. The first pass settles the unambiguous phrases, which then decide the rest ("sharma" next to "invoices" means a customer, not an employee). |
| compile | O(k·h) | O(k·h) | Paths are read, never searched. |
| clarification | (1 + s·m) interprets and queries | O(s·m) previews | Each slot is varied alone against the default reading: s·m, not m^s. A slot whose options return identical rows is settled without asking. |
| execute | SQLite; filters are equality on stored values | bounded by LIMIT / fetchmany | Values are resolved to exact stored strings at link time, so filters are `= 'Sharma Traders'`, which can use an index, never `LIKE '%sharma%'`. |
| model (slow path only) | prompt tokens ∝ tables linked, not schema size | | See the measurements below. |
| caches | O(1) | 256 SQL + 256 analyses (LRU) | Bindings are part of the cache key. |

### Measured (Ryzen 5 7235HS, CPU only)

Two question sets. `eval/questions.jsonl` (53 questions: 32 clear, 11
ambiguous, 10 hard) was written **while building the engine**, so its scores
are optimistic. `eval/heldout.jsonl` (20) was written after tuning and scored
once untouched (*untuned*). Its misses showed six general flaws, which were
fixed without changing the questions (*after fixes*). Both sets use gold SQL
written by hand. An answer counts as correct if every gold column appears with
the same values (extra columns are allowed, numbers within 0.05, tied top-N
places accepted).

| | main set (53) | held-out (20): untuned → after fixes |
|---|---|---|
| correct, rules only (`--no-llm`) | 46 / 53 | 11 / 20 → 17 / 20 |
| correct, rules + model | **51 / 53** | 15 / 20 → **19 / 20** |
| answered without the model | 46 / 53 | 14 / 20 → 17 / 20 |
| asked when the question was ambiguous (recall) | 11 / 11 | 2 / 2 → 2 / 2 |
| asked only when it was ambiguous (precision) | 11 / 11 | 2 / 4 → 2 / 2 |

| path | median | p95 | notes |
|---|---|---|---|
| fast path, including trying every clarification option | 2.8–4.1 ms | 9–14 ms | analyze + interpret + compile + run |
| model, pruned prompt (median 526 tokens, max 741) | 10.3 s | 20.9 s | median prefill 6.7 s + writing 2.4 s |
| model, whole schema as a cached prefix (~2,900 tokens) | 9.6 s warm | ~50 s first call | see below |
| baseline: whole schema, no linker facts, no examples | 2.5–9 s warm, 56 s cold | | **2 / 4 correct** |

Memory: the whole engine process peaks at 36–40 MB RSS (Python, SQLite,
index, catalog). Loading takes 23 ms and 2.5 MB of Python heap. Built files:
SQLite 3.9 MB (sample data and indexes), catalog 129 KiB, index 115 KiB. The
model itself is Ollama's memory, not counted here.

**Pruned prompt vs a cached whole-schema prefix.** Ollama reuses its cache
when a prompt starts with the same text as the previous one. So the whole
schema sent as a fixed system prompt is read once (about 50 s on this CPU),
and later questions pay only for their own few hundred tokens. I measured
both (`--prompt cached`):

| | pruned (default) | cached whole schema |
|---|---|---|
| accuracy on model questions, main set | 5 / 7 | 6 / 7 |
| held-out model questions | 2 / 3 | 2 / 3 |
| first call | ~10 s | ~50 s |
| later calls, median | 10.3 s | 9.6 s |
| writing the SQL, median | 2.4 s | 4.6 s (each new token attends over ~3k tokens) |
| context held in memory | ~0.5k tokens | ~3k tokens (about 6× the KV cache) |
| SQL that failed to run even after the repair try | 0 | 2 |

When warm, the two are about the same speed: the question-specific part (facts,
two worked examples, the question) is what's left to read either way. The
cached prefix is also fragile. It is lost whenever anything else, Orion for
one, uses gemma3:4b with a different prompt, and the next question pays the
~50 s again. Pruned stays the default.

## The clarification engine

What it can ask about (a *slot*):

| kind | example | options come from | remembered |
|---|---|---|---|
| sense | "sales" | the lexicon: invoiced / collected / units sold | yes (`data/prefs.json`) |
| entity | "cutting": a wastage stage or a department? | phrases that score the same in context | this session |
| value | "sharma": Sharma Traders or Sharma Furnishings? | stored values, plus "all of them" | this session |
| time | "recently" | 7 / 30 / 90 days | yes |
| magnitude | "big invoices" | the data's own percentiles (top 25%, top 10%) | this session |
| agg | "total invoices": how many, or ₹? | count vs sum of the table's amount | this session |
| tie | two foreign keys between the same tables | the FK columns | yes |

Rules:
1. **Ask only when it matters.** Every option of every slot is compiled and run
   (a few milliseconds each), and a slot is asked only if its options give
   different rows. "wastage yesterday" has two senses, but both are empty,
   so it doesn't ask.
2. **One question per turn**, in a fixed order: which record, then which
   measure, then how far back, then thresholds.
3. **Show the consequence.** Each option carries a preview of its answer
   (`invoiced ₹87,48,331 · collected ₹52,82,599 · units 357`), so the choice
   is informed.
4. **Never ask twice.** What a word means is stored across sessions. Which
   record a name meant is kept for the session only.
5. On the slow path options can't be tried cheaply, so it asks only what the
   model can't know (which record, which measure, how far back). It skips
   the measure question when the question only asks whether rows exist
   ("products never sold").

Replies can be a number, "first", a word from the option ("traders"), or
"all"/"both". Anything else is treated as a new question.

## Safety

The connection is read-only (`mode=ro`, `PRAGMA query_only`). The text must be
one SELECT/WITH statement. An SQLite **authorizer** permits reading the
allowed tables and calling functions, and refuses everything else, including
ATTACH, PRAGMA and writes hidden in a CTE. A progress handler stops queries
after 3 s. Model output must also pass `EXPLAIN` before it runs.
`eval/test_safety.py` throws 11 hostile queries at it: writes, stacked
statements, a DELETE inside a CTE, ATTACH, PRAGMA, `load_extension`, excluded
tables read directly, in a subquery or through a CTE, and an endless recursive
query. All are refused. The endless query is stopped by the timer at 1.0 s.
Normal CTEs and the ERP's nested views still work. The local
copy has one tenant. Against the real Supabase database, row-level security
(`tenant_id = auth_tenant_id()`) scopes every query by itself.

## Known limits

- **Verbs the rules don't know** ("did we *win*", "who *bought*", "gst
  *collected*") go to the model. That's correct but takes 7–15 s instead of
  4 ms, and with `--no-llm` such questions are refused.
- **Two measures in one question** ("sales and collections by month"),
  ratios, comparisons between periods, and "more than half of X" always go to
  the model.
- The model misread "customers who have used more than half their credit
  limit" (it took total purchases, not the unpaid balance). On
  "customers who bought office chairs but have not paid anything" its reading
  (unpaid invoices) differs from my gold (no payments at all). That question
  is arguably ambiguous, but it is scored as wrong. On "share of each payment
  mode" it returned fractions instead of percentages, which is also scored as
  wrong.
- One table joined to itself (a BOM's finished good and its materials in one
  query) is not on the fast path. Two foreign keys between the same tables
  are asked about (a *tie* slot) and then use one of them.
- `data/erp_lexicon.json` is hand-written domain knowledge (what "sales" can
  mean, synonyms). The engine runs without it but asks more and links fewer
  words. Semantic linking with embeddings (planned as optional) was not built:
  trigram typo matching plus the model fallback cover it for now.
- "this week" is the calendar week from Monday. "last 30 days" includes today.
  Ages in the views (`days_outstanding`) use the real current date, as in the
  ERP itself.
- All numbers come from sample data and from questions I wrote. Real users
  will phrase things in ways neither set covers. The held-out drop from 19 to
  15 without tuning is a better guide to that than the main set's 51 / 53.

## Hooking into Orion later

`Engine(data_dir).ask(text)` returns a `Result` (`kind` = answer / clarify /
error, plus `rows`, `sql`, `notes`, `ask`, `options`). An Orion route can send
data questions here, speak the `notes` and the first rows, and pass the next
utterance back to `ask()` when `kind == "clarify"`.

"""The slow path: a local model writes the SQL, with a pruned prompt.

Prompt cost is what makes a CPU model slow: gemma3:4b reads about 60
prompt tokens a second here, so the whole ERP schema (~7,000 tokens) would
take two minutes before the first word. The prompt therefore carries only
the tables the linker found plus the tables on the join paths between them
(usually 2-5 tables, 300-700 tokens), the facts already resolved (values,
dates, what "sales" means) so the model needn't guess them, and the two most
similar worked examples. The model runs on CPU only (num_gpu 0).
"""
import atexit
import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request

HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
MODELS_DIR = os.path.expanduser(os.environ.get("T2S_OLLAMA_MODELS", "~/AI/ollama"))

SYSTEM = """You translate questions about a factory ERP into ONE SQLite query.
Rules:
- Output only the SQL, no explanation, no markdown.
- Use only the tables and columns listed. Join on the foreign keys shown (a→b means a references b).
- SQLite dialect: dates are TEXT 'YYYY-MM-DD'; use date(), strftime(), julianday(). No ILIKE, no ::casts, no INTERVAL.
- Use the facts given exactly as written (values, date ranges, meanings).
- Name output columns clearly. Add LIMIT 50 when listing rows."""


class ModelError(Exception):
    pass


class Ollama:
    def __init__(self, model="gemma3:4b", timeout=120):
        self.model = model
        self.timeout = timeout
        self._proc = None

    def _get(self, path):
        with urllib.request.urlopen(HOST + path, timeout=2) as r:
            return json.loads(r.read())

    def ensure(self):
        """Start `ollama serve` if nothing is listening; stopped again at exit."""
        try:
            self._get("/api/version")
            return
        except (urllib.error.URLError, OSError):
            pass
        exe = shutil.which("ollama")
        if not exe:
            raise ModelError("ollama is not installed")
        env = dict(os.environ, OLLAMA_MODELS=MODELS_DIR)
        self._proc = subprocess.Popen([exe, "serve"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                      start_new_session=True)
        atexit.register(self.stop)
        for _ in range(60):
            time.sleep(0.25)
            try:
                self._get("/api/version")
                return
            except (urllib.error.URLError, OSError):
                continue
        raise ModelError("ollama did not start")

    def stop(self):
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None

    def generate(self, prompt, system=SYSTEM, num_predict=320, num_ctx=4096):
        self.ensure()
        body = {"model": self.model, "prompt": prompt, "system": system, "stream": False, "keep_alive": "15m",
                "options": {"temperature": 0, "num_ctx": num_ctx, "num_predict": num_predict, "num_gpu": 0}}
        req = urllib.request.Request(HOST + "/api/generate", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                out = json.loads(r.read())
        except (urllib.error.URLError, OSError) as e:
            raise ModelError(f"model call failed: {e}")
        stats = {"prompt_tokens": out.get("prompt_eval_count", 0), "output_tokens": out.get("eval_count", 0),
                 "prompt_s": out.get("prompt_eval_duration", 0) / 1e9, "gen_s": out.get("eval_duration", 0) / 1e9,
                 "load_s": out.get("load_duration", 0) / 1e9}
        return out.get("response", ""), stats


def extract_sql(text):
    t = re.sub(r"```(?:sql|sqlite)?", "", text, flags=re.I).strip()
    m = re.search(r"\b(with|select)\b", t, re.I)
    if not m:
        return ""
    t = t[m.start():]
    depth, q = 0, False
    for i, ch in enumerate(t):
        if ch == "'":
            q = not q
        elif not q and ch == ";":
            return t[:i].strip()
    return t.strip()


class Examples:
    """Worked examples, picked by word overlap with the question:
    O(examples x words), no embeddings needed for a bank this size."""

    def __init__(self, path):
        self.items = []
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        d = json.loads(line)
                        d["_w"] = set(re.findall(r"[a-z]+", d["q"].lower()))
                        self.items.append(d)

    def pick(self, question, k=2):
        w = set(re.findall(r"[a-z]+", question.lower()))
        scored = sorted(self.items, key=lambda d: -len(w & d["_w"]) / (len(w | d["_w"]) or 1))
        return scored[:k]


def schema_block(cat, tables, columns_skip):
    """The whole allowed schema as one fixed text. Sent as the system prompt
    it is the same prefix on every call, so Ollama's prompt cache reads it
    once and later questions pay only for their own few tokens."""
    lines = ["Tables:"]
    for t in tables:
        cols = [c for c in cat.tables[t].columns if c not in columns_skip or c == "id"]
        lines.append(cat.describe(t, cols))
    return "\n".join(lines)


def build_cached_prompt(facts, question, today, examples):
    lines = [f"Today is {today.isoformat()}."]
    if facts:
        lines.append("Facts:")
        lines += [f"- {f}" for f in facts]
    for ex in examples:
        lines.append(f"Example question: {ex['q']}\nSQL: {ex['sql']}")
    lines.append(f"Question: {question}\nSQL:")
    return "\n".join(lines)


def build_prompt(cat, tables, columns_skip, facts, question, today, examples):
    lines = [f"Today is {today.isoformat()}.", "Tables:"]
    for t in tables:
        cols = [c for c in cat.tables[t].columns if c not in columns_skip or c == "id"]
        lines.append(cat.describe(t, cols))
    if facts:
        lines.append("Facts:")
        lines += [f"- {f}" for f in facts]
    for ex in examples:
        lines.append(f"Example question: {ex['q']}\nSQL: {ex['sql']}")
    lines.append(f"Question: {question}\nSQL:")
    return "\n".join(lines)

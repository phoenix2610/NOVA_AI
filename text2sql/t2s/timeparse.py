"""Time expressions to half-open date ranges [start, end).

Runs before tokenizing, on the lowercased question, so "2026-12-01" or
"last 30 days" stay whole. A fixed list of patterns, each tried once:
O(patterns x length). Vague phrases ("recently") come back marked vague, for
the clarification engine to ask about instead of guessing.
"""
import calendar
import datetime as dt
import re
from dataclasses import dataclass

MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})
MONTHS["sept"] = 9
_MON = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_UNIT = r"(day|week|month|quarter|year)s?"
_NUMWORD = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
            "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "thirty": 30, "ninety": 90, "a": 1}
_N = r"(\d+|" + "|".join(_NUMWORD) + r")"
VAGUE = re.compile(r"\b(recently|recent|lately|of late|these days|nowadays|in the past few (?:days|weeks)|a while ago)\b")


@dataclass
class TimeSpan:
    start: dt.date
    end: dt.date              # exclusive
    label: str
    a: int                    # character span in the question
    b: int
    vague: bool = False


def _month_start(d):
    return d.replace(day=1)


def _add_months(d, n):
    y, m = divmod(d.month - 1 + n, 12)
    return dt.date(d.year + y, m + 1, 1)


def _quarter_start(d):
    return dt.date(d.year, 3 * ((d.month - 1) // 3) + 1, 1)


def _unit_range(unit, today, offset):
    """Calendar unit containing today shifted by `offset` units."""
    if unit == "day":
        s = today + dt.timedelta(days=offset)
        return s, s + dt.timedelta(days=1)
    if unit == "week":
        s = today - dt.timedelta(days=today.weekday()) + dt.timedelta(weeks=offset)
        return s, s + dt.timedelta(weeks=1)
    if unit == "month":
        s = _add_months(_month_start(today), offset)
        return s, _add_months(s, 1)
    if unit == "quarter":
        s = _add_months(_quarter_start(today), 3 * offset)
        return s, _add_months(s, 3)
    s = dt.date(today.year + offset, 1, 1)
    return s, dt.date(s.year + 1, 1, 1)


def _num(s):
    return int(s) if s.isdigit() else _NUMWORD[s]


def _date(day, mon, year, today):
    m = MONTHS[mon[:4] if mon[:4] in MONTHS else mon[:3]]
    y = int(year) if year else (today.year if (m, int(day)) <= (today.month, today.day) else today.year - 1)
    return dt.date(y, m, int(day))


def find(text, today):
    """Every time expression in `text` (lowercased), longest first, without overlaps."""
    t = text.lower()
    found = []

    def add(m, s, e, label, vague=False):
        if any(not (m.end() <= f.a or m.start() >= f.b) for f in found):
            return
        found.append(TimeSpan(s, e, label, m.start(), m.end(), vague))

    for m in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})\s+(?:to|and|until|till|-)\s+(\d{4})-(\d{2})-(\d{2})\b", t):
        s = dt.date(*map(int, m.group(1, 2, 3)))
        e = dt.date(*map(int, m.group(4, 5, 6))) + dt.timedelta(days=1)
        add(m, s, e, f"{s} to {e - dt.timedelta(days=1)}")
    for m in re.finditer(r"\b(?:between|from)\s+" + _MON + r"\s+(?:and|to|till|until)\s+" + _MON + r"(?:\s+(\d{4}))?\b", t):
        y = int(m.group(3)) if m.group(3) else None
        a, b = MONTHS[m.group(1)[:3]], MONTHS[m.group(2)[:3]]
        y2 = y or (today.year if b <= today.month else today.year - 1)
        y1 = y2 if a <= b else y2 - 1
        add(m, dt.date(y1, a, 1), _add_months(dt.date(y2, b, 1), 1), f"{m.group(1)}–{m.group(2)} {y2}")
    for m in re.finditer(r"\b(?:in |during |over |for )?(?:the )?(?:last|past|previous|trailing)\s+" + _N + r"\s+" + _UNIT + r"\b", t):
        n, unit = _num(m.group(1)), m.group(2)
        days = {"day": 1, "week": 7}.get(unit)
        if days:
            s = today - dt.timedelta(days=days * n)
            add(m, s + dt.timedelta(days=1), today + dt.timedelta(days=1), f"last {n} {unit}s")
        else:
            months = n * (12 if unit == "year" else 3 if unit == "quarter" else 1)
            s = _add_months(_month_start(today), -months)
            s = s.replace(day=min(today.day, calendar.monthrange(s.year, s.month)[1]))
            add(m, s + dt.timedelta(days=1), today + dt.timedelta(days=1), f"last {n} {unit}s")
    for m in re.finditer(r"\b(this|current|last|previous|past|next)\s+" + _UNIT + r"\b", t):
        off = {"this": 0, "current": 0, "next": 1}.get(m.group(1), -1)
        s, e = _unit_range(m.group(2), today, off)
        add(m, s, e, f"{m.group(1)} {m.group(2)}")
    for m in re.finditer(r"\b(?:the )?day before yesterday\b", t):
        s = today - dt.timedelta(days=2)
        add(m, s, s + dt.timedelta(days=1), "day before yesterday")
    for m in re.finditer(r"\b(today|yesterday|tomorrow)\b", t):
        s = today + dt.timedelta(days={"today": 0, "yesterday": -1, "tomorrow": 1}[m.group(1)])
        add(m, s, s + dt.timedelta(days=1), m.group(1))
    for m in re.finditer(r"\b(ytd|year to date|mtd|month to date)\b", t):
        s = dt.date(today.year, 1, 1) if m.group(1) in ("ytd", "year to date") else _month_start(today)
        add(m, s, today + dt.timedelta(days=1), m.group(1))
    for m in re.finditer(r"\bq([1-4])(?:\s+(?:of\s+)?(\d{4}))?\b|\b(first|second|third|fourth) quarter(?:\s+(?:of\s+)?(\d{4}))?\b", t):
        q = int(m.group(1)) if m.group(1) else ["first", "second", "third", "fourth"].index(m.group(3)) + 1
        y = int(m.group(2) or m.group(4) or (today.year if 3 * q - 2 <= today.month else today.year - 1))
        s = dt.date(y, 3 * q - 2, 1)
        add(m, s, _add_months(s, 3), f"Q{q} {y}")
    for m in re.finditer(r"\b(?:since|from|after)\s+(\d{4})-(\d{2})-(\d{2})\b", t):
        s = dt.date(*map(int, m.group(1, 2, 3)))
        add(m, s, today + dt.timedelta(days=1), f"since {s}")
    for m in re.finditer(r"\b(?:since|from|after)\s+(\d{1,2})(?:st|nd|rd|th)?\s+" + _MON + r"(?:\s+(\d{4}))?\b", t):
        s = _date(m.group(1), m.group(2), m.group(3), today)
        add(m, s, today + dt.timedelta(days=1), f"since {s}")
    for m in re.finditer(r"\b(?:since|from|after)\s+" + _MON + r"(?:\s+(\d{4}))?\b", t):
        mo = MONTHS[m.group(1)[:3]]
        y = int(m.group(2)) if m.group(2) else (today.year if mo <= today.month else today.year - 1)
        add(m, dt.date(y, mo, 1), today + dt.timedelta(days=1), f"since {m.group(1)} {y}")
    for m in re.finditer(r"\b(?:on\s+)?(\d{4})-(\d{2})-(\d{2})\b", t):
        s = dt.date(*map(int, m.group(1, 2, 3)))
        add(m, s, s + dt.timedelta(days=1), str(s))
    for m in re.finditer(r"\b(?:on\s+)?(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + _MON + r"(?:\s+(\d{4}))?\b", t):
        s = _date(m.group(1), m.group(2), m.group(3), today)
        add(m, s, s + dt.timedelta(days=1), str(s))
    for m in re.finditer(r"\b(?:in |during |for )?(?:the month of )?" + _MON + r"(?:\s+(\d{4}))?\b", t):
        if m.group(1) == "may" and not m.group(2) and not re.match(r"\s*(in|during|for)", m.group(0)):
            continue                      # "may" the verb
        mo = MONTHS[m.group(1)[:3]]
        y = int(m.group(2)) if m.group(2) else (today.year if mo <= today.month else today.year - 1)
        s = dt.date(y, mo, 1)
        add(m, s, _add_months(s, 1), f"{calendar.month_name[mo]} {y}")
    for m in re.finditer(r"\b(?:in |during |for )(\d{4})\b", t):
        y = int(m.group(1))
        if 1990 <= y <= 2100:
            add(m, dt.date(y, 1, 1), dt.date(y + 1, 1, 1), str(y))
    for m in VAGUE.finditer(t):
        add(m, today - dt.timedelta(days=30), today + dt.timedelta(days=1), m.group(1), vague=True)
    found.sort(key=lambda f: f.a)
    return found

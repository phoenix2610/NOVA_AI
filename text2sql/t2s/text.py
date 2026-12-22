"""Tokenizing and stemming shared by the index and the parser.

Both sides must normalize identically, or a phrase indexed as ("purchase",
"order") would never meet a question that says "purchase orders". Linear in
the length of the text.
"""
import re

_WORD = re.compile(r"₹|\d+(?:[.,]\d+)*%?|[a-z]+(?:'[a-z]+)?")
_IRREGULAR = {"people": "person", "men": "man", "women": "woman", "children": "child", "data": "data",
              "staff": "staff", "series": "series", "status": "status", "sales": "sale", "goods": "good",
              "analysis": "analysis", "this": "this", "is": "is", "was": "was", "has": "has", "does": "does",
              "us": "us", "plus": "plus", "less": "less", "its": "its", "his": "his", "bus": "bus"}

STOP = frozenset("""a an the of in on at for to from with and or by is are was were be been being do does did
have has had i me my we our us you your it its this that these those there here what which who whom whose
how much many please show list give get find tell display fetch see let all any some each every per
can could would will should may might just only also as than then so if into about over under up down
any one ones thing things whats what's who's which's ever currently current right now
""".split())


def tokens(text):
    """Lowercased words, numbers and ₹, with "'s" and hyphens split off."""
    t = text.lower().replace("’", "'").replace("-", " ").replace("_", " ")
    out = []
    for w in _WORD.findall(t):
        if w.endswith("'s"):
            w = w[:-2]
        out.append(w)
    return out


def stem(w):
    if w in _IRREGULAR:
        return _IRREGULAR[w]
    if len(w) <= 3 or not w.isalpha():
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("sses"):
        return w[:-2]
    if w.endswith("es") and w[-3] in "sxz" or w.endswith(("ches", "shes")):
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def stems(words):
    return [stem(w) for w in words]


def ident_words(name):
    """Words in an identifier: purchase_orders -> ['purchase', 'order']."""
    return stems([w for w in re.split(r"[_\W]+", name.lower()) if w])


def trigrams(w):
    w = f"  {w} "
    return {w[i:i + 3] for i in range(len(w) - 2)}

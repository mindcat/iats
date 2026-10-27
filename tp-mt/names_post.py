"""Deterministic name handling around the translator (agent_execution_plan_mt_v2.md, 4.4).

  document_glossary  en->tok: capitalized mid-sentence English names in a document, tokiponized
                     once (names/tokiponize.py); "full" for the whole span, "short" for its first word
  enforce            after generation: a capitalized word within edit distance 2 of a glossary form
                     (and not itself one) is rewritten to that form, so a name keeps one spelling
"""

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tp-dataset", "names"))

EN_NAME = re.compile(r"(?<=[a-z,;:] )[A-Z][a-z]+(?: [A-Z][a-z]+)*")
TITLES = {"Mr", "Mrs", "Miss", "Ms", "Dr", "Aunt", "Uncle", "Lady", "Lord", "King", "Queen", "Sir"}


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def document_glossary(english_text, head="jan"):
    """[(english, toki pona surface)] for names in an English document; full names first."""
    import tokiponize
    w = tokiponize.load_weights()
    lower = set(re.findall(r"\b[a-z]+\b", english_text))
    seen, out = set(), []
    for m in EN_NAME.finditer(english_text):
        words = [x for x in m.group().split() if x not in TITLES]
        if not words or any(x.lower() in lower for x in words) or m.group() in seen:
            continue
        seen.add(m.group())
        tok = " ".join(tokiponize.ranked(x, w)[0][0] if tokiponize.ranked(x, w) else x for x in words)
        out.append((" ".join(words), f"{head} {tok}"))
    # a later bare first name ("Dorothy" after "Dorothy Gale") maps to the short form
    full = {en.split()[0]: tok.split()[:2] for en, tok in out if len(en.split()) > 1}
    return [(en, " ".join(full[en]) if en in full else tok) for en, tok in out]


def enforce(text, forms):
    """Rewrite near-miss spellings of glossary names; returns (text, [(old, new)])."""
    words = {w for f in forms for w in f.split() if w[:1].isupper()}
    rewrites = []

    def fix(m):
        word = m.group()
        if word in words or len(word) < 4:
            return word
        best = min(words, key=lambda g: edit_distance(word.lower(), g.lower()), default=None)
        if best and edit_distance(word.lower(), best.lower()) <= 2 and word[0].lower() == best[0].lower():
            rewrites.append((word, best))
            return best
        return word
    return re.sub(r"\b[A-Z][a-z]+\b", fix, text), rewrites

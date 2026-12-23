"""Trusted test set, step 1: candidates (CPU only, reads existing files, writes cache/trusted/).

    .venv/bin/python build_trusted.py

Writes cache/trusted/candidates.jsonl: one row per candidate test item:
  {id, set, source, work, tok, en, refs?, trust, signals{...}, leak}
  set     tatoeba      human Tatoeba test split (en_quality gold), with post2023 flag
          verse        poki_exact Luke 15, verse-id aligned (exact by construction)
          multiref     test_multiref.jsonl (hand-collected references)
          lit_sent     held-out literature sentence beads (the test_lit pool)
          lit_para     held-out literature paragraph beads (new paragraph-level test)
  trust   exact | candidate   (candidate = needs the judge, and for borderline ones a human)
Also cache/trusted/controls.jsonl: shuffled pairs for judge validation (a tok sentence paired with
the English of a nearby bead in the same work: hard negatives), plus the exact items as positives.

Held-out works are build_v2.TEST_WORKS minus poki/ecclesiastes: that translation is a free
abridgement (one-line toki pona against whole English paragraphs; 36/37 pairs scored "bad").
Leak check: a candidate whose normalized tok or en appears inside any cache/v4c train example is
flagged leak=true (kept in the file, excluded from the final set).
"""
import hashlib
import json
import os
import random
import re
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_v2  # noqa: E402  (TEST_WORKS only)
import mt_data  # noqa: E402
from compare import CUTOFF, first_seen  # noqa: E402

ALIGNED = os.path.join(HERE, "..", "tp-dataset", "literature", "aligned")
OUT = os.path.join(HERE, "cache", "trusted")
TRAIN = os.path.join(HERE, "cache", "v4c", "train.jsonl")
EXCLUDE_WORKS = {("poki", "ecclesiastes")}
MIN_SIM = 0.25
SEED = 1123


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[“”\"'‘’]", "", s.lower())).strip()


def iid(*parts):
    return hashlib.sha1("\x1f".join(parts).encode()).hexdigest()[:12]


def lit_rows():
    works = build_v2.TEST_WORKS - EXCLUDE_WORKS
    by_src = defaultdict(set)
    for s, w in works:
        by_src[s].add(w)
    rows = []
    for src, ws in by_src.items():
        for line in open(os.path.join(ALIGNED, f"{src}.jsonl")):
            r = json.loads(line)
            w = r.get("work_tok") or r.get("work")
            if w in ws:
                r["_src"], r["_work"] = src, w
                rows.append(r)
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    scores = {}
    for line in open(os.path.join(HERE, "cache", "pair_scores", "table.jsonl")):
        r = json.loads(line)
        if r["kind"] == "lit":
            scores[(norm(r["tok"]), norm(r["en"]))] = r

    cands = []

    # Tatoeba: human-written English, test split
    first = first_seen()
    for r in mt_data.load_jsonl("parallel.jsonl"):
        if r["split"] == "test" and r["en_quality"] == "gold":
            cands.append({"id": iid("tatoeba", r["tok"], r["en"]), "set": "tatoeba", "source": r["source"], "work": "",
                          "tok": r["tok"], "en": r["en"], "trust": "exact",
                          "signals": {"post2023": first.get(re.sub(r"\s+", " ", r["tok"].strip()), "0000") > CUTOFF}})

    # Multiref
    for r in map(json.loads, open(os.path.join(HERE, "cache", "v4c", "test_multiref.jsonl"))):
        cands.append({"id": iid("multiref", r["tok"]), "set": "multiref", "source": "multiref", "work": "",
                      "tok": r["tok"], "en": r["refs"][0], "refs": r["refs"], "trust": "exact", "signals": {}})

    # Literature
    lit = lit_rows()
    for r in lit:
        src, work, level = r["_src"], r["_work"], r.get("level", "sent")
        sim = float(r.get("sim", 0))
        if src == "poki_exact":
            cands.append({"id": iid("verse", work, str(r.get("verse")), r["tok"]), "set": "verse", "source": src,
                          "work": work, "tok": r["tok"], "en": r["en"], "trust": "exact",
                          "signals": {"chapter": r.get("chapter"), "verse": r.get("verse")}})
            continue
        if sim < MIN_SIM:
            continue
        sc = scores.get((norm(r["tok"]), norm(r["en"])), {})
        sig = {"align_sim": sim, "bead": r.get("bead"), "para_tok": r.get("para_tok"), "para_en": r.get("para_en"),
               "labse": sc.get("labse"), "dual_v1": sc.get("dual_v1"), "len_ratio": sc.get("len_ratio"),
               "auto_flags": sc.get("flags"), "auto_verdict": sc.get("verdict"), "aligner_mt": r.get("mt")}
        cands.append({"id": iid(level, src, work, str(r.get("bead")), r["tok"]),
                      "set": "lit_para" if level == "para" else "lit_sent", "source": src, "work": work,
                      "tok": r["tok"], "en": r["en"], "trust": "candidate", "signals": sig})

    # Leak check against v4c training text (prompt inputs and targets)
    print("leak check against", TRAIN, flush=True)
    train_text = []
    for line in open(TRAIN):
        ex = json.loads(line)
        train_text.append(norm(ex.get("text", "")) + "\n" + norm(ex.get("assistant", "")))
    blob = "\n".join(train_text)
    for c in cands:
        hits = [side for side in ("tok", "en") if len(norm(c[side])) >= 25 and norm(c[side]) in blob]
        c["leak"] = hits

    with open(os.path.join(OUT, "candidates.jsonl"), "w") as f:
        for c in cands:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # Judge validation controls: exact positives + hard shuffled negatives (same work, beads 1-4 away)
    rng = random.Random(SEED)
    ctrl = []
    exact = [c for c in cands if c["trust"] == "exact" and c["set"] in ("tatoeba", "verse")]
    for c in rng.sample(exact, min(120, len(exact))):
        ctrl.append({"id": "pos-" + c["id"], "tok": c["tok"], "en": c["en"], "label": "match", "set": c["set"]})
    by_work = defaultdict(list)
    for c in cands:
        if c["set"] in ("lit_sent", "verse"):
            by_work[(c["source"], c["work"])].append(c)
    negs = []
    for ws in by_work.values():
        for i, c in enumerate(ws):
            j = i + rng.choice([-4, -3, -2, -1, 1, 2, 3, 4])
            if 0 <= j < len(ws) and norm(ws[j]["en"]) != norm(c["en"]):
                negs.append({"id": "neg-" + c["id"], "tok": c["tok"], "en": ws[j]["en"], "label": "mismatch",
                             "set": c["set"]})
    ctrl += rng.sample(negs, min(120, len(negs)))
    # partial controls: true pair with the English cut to its first half or extended by the next bead
    for c in rng.sample([c for c in cands if c["set"] == "verse"], 20):
        ws = by_work[(c["source"], c["work"])]
        k = ws.index(c)
        if k + 1 < len(ws):
            ctrl.append({"id": "ext-" + c["id"], "tok": c["tok"], "en": c["en"] + " " + ws[k + 1]["en"],
                         "label": "partial", "set": "verse"})
    rng.shuffle(ctrl)
    with open(os.path.join(OUT, "controls.jsonl"), "w") as f:
        for c in ctrl:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    from collections import Counter
    print("candidates:", Counter(c["set"] for c in cands))
    print("leaked:", Counter(c["set"] for c in cands if c["leak"]))
    print("post2023 tatoeba:", sum(1 for c in cands if c["set"] == "tatoeba" and c["signals"]["post2023"]))
    print("lit auto verdicts:", Counter((c["set"], c["signals"].get("auto_verdict")) for c in cands
                                       if c["set"].startswith("lit")))
    print("controls:", Counter(c["label"] for c in ctrl))


if __name__ == "__main__":
    main()

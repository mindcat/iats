"""Gender hallucination in tok->en: an output with a gendered English word whose toki pona source has no
gender marker (mije, meli). Sentence-level and without context, any he/she/grandfather there is a guess.

    .venv/bin/python gender_check.py runs/v4c-0.5b-align/ckpt/step-04000/eval_trusted.json [...]
Also reports the same rate for the references (the English originals carry gender the toki pona dropped,
which is exactly what training on them teaches).
"""
import json
import re
import sys

GENDERED = re.compile(r"\b(he|him|his|himself|she|her|hers|herself|man|men|woman|women|boys?|girls?|fathers?|"
                      r"mothers?|dad|mom|mum|sons?|daughters?|brothers?|sisters?|grandfathers?|grandmothers?|"
                      r"grandsons?|granddaughters?|husbands?|wi(fe|ves)|uncles?|aunts?|nephews?|nieces?|kings?|"
                      r"queens?|princes?|princess(es)?|gentlem[ae]n|lad(y|ies)|sir|madam|mr|mrs|miss|ms|"
                      r"boyfriends?|girlfriends?|actress|waitress|businessm[ae]n|policem[ae]n)\b", re.I)
MARKED = re.compile(r"\b(mije|meli)\b")


def rate(pairs):
    """pairs: (tok source, english). Share of unmarked sources whose English is gendered."""
    un = [(t, e) for t, e in pairs if not MARKED.search(t)]
    return sum(bool(GENDERED.search(e)) for _, e in un) / max(1, len(un)), len(un)


def main():
    test = {r["id"]: r for r in map(json.loads, open("cache/trusted/test_trusted.jsonl"))}
    for path in sys.argv[1:]:
        d = json.load(open(path))
        print(path)
        for key, items in d["items"].items():
            if not key.endswith("tok-en"):
                continue
            pairs_h = [(test[i["id"]]["tok"], i["hyp"]) for i in items if i["id"] in test]
            pairs_r = [(test[i["id"]]["tok"], test[i["id"]]["en"]) for i in items if i["id"] in test]
            h, n = rate(pairs_h)
            r, _ = rate(pairs_r)
            print(f"  {key:22s} unmarked sources {n:5d}  gendered output {h:6.1%}  gendered reference {r:6.1%}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Phase 10 X3b part 1 (p10-mech, CPU): singular / plural noun pairs for the vocabulary-breadth test of Mixtral L0E002.

Our SVA pairs use 16 noun lemmas. This builds several hundred common English countable nouns (hand list below, plurals by
rule + an irregular table), keeps those whose singular AND plural are single tokens after a space under the Mixtral-8x7B
tokenizer ('▁' + word), and writes simple-SVA rows: '<s> The {noun}' -> ' is' / ' are' (also ' was' / ' were' and ' has' /
' have' as verb sensitivity). Two rows per noun and verb pair: A = singular (target = singular verb) and A = plural. The
competence filter (margin >= 1 both ways) is applied after the GPU run, from the base margins of the same pass.
Output: results/relp_p10/l0e002/nouns/pairs.jsonl, build.json. Run with the authors'-code env (tokenizers) or any env with
transformers.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOK = "/opt/dlami/nvme/hf/hub/models--mistralai--Mixtral-8x7B-v0.1/snapshots/fc7ac94680e38d7348cfa806e51218e6273104b0"
OUT = ROOT / "results/relp_p10/l0e002/nouns"
SVA_LEMMAS = ["lawyer", "friend", "teacher", "poet", "parent", "author", "senator", "pilot", "surgeon", "farmer", "manager",
              "customer", "officer", "victim", "chef", "dancer", "minister", "architect", "guard", "consultant", "skater",
              "executive", "mechanic", "student", "doctor", "athlete", "banker", "judge", "clerk", "secretary"]
NOUNS = """
man woman child person boy girl baby king queen prince princess father mother brother sister son daughter uncle aunt cousin
husband wife friend neighbor teacher student doctor nurse lawyer judge pilot soldier officer captain farmer worker driver
writer author poet artist singer actor actress dancer player coach manager boss leader member citizen stranger visitor guest
customer client patient victim hero enemy thief priest bishop monk nun knight lord lady chef cook baker butcher waiter
servant guard sailor pirate hunter fisherman scientist engineer doctor surgeon dentist professor scholar senator president
governor mayor minister clerk banker merchant trader seller buyer owner tenant landlord neighbor child kid teenager adult
parent grandparent ancestor partner colleague rival champion winner loser runner rider swimmer climber skater athlete
dog cat horse cow pig sheep goat chicken duck goose bird fish mouse rat rabbit bear wolf fox lion tiger elephant monkey
snake frog turtle whale shark dolphin eagle owl crow insect bee ant spider fly butterfly worm deer camel donkey zebra
giraffe horse puppy kitten animal creature beast dragon monster ghost angel god spirit
house home room door window wall floor roof kitchen garden yard street road bridge city town village country nation state
island mountain hill river lake sea ocean forest tree flower plant leaf seed root branch stone rock field farm park school
church temple castle palace tower building office shop store market bank hotel hospital prison station airport factory
car truck bus train plane ship boat bike bicycle wheel engine machine computer phone camera radio television screen
book letter page word sentence story poem song letter card map picture photo painting film movie show game toy ball
box bag bottle cup glass plate bowl spoon fork knife table chair bed desk lamp clock watch key lock door coin ring
shoe boot hat coat shirt dress jacket glove sock belt button pocket bag basket bucket rope chain wire pipe tube tool
hammer nail screw brick board sign flag symbol line circle square shape color number letter name title label
hand arm leg foot head face eye ear nose mouth tooth lip finger toe knee neck shoulder heart brain bone muscle wing tail
apple orange banana grape lemon potato tomato egg cake cookie sandwich pizza burger meal dish drink
idea plan dream goal problem question answer reason result effect cause method system program project model theory
rule law right duty task job role skill habit choice decision mistake error risk chance threat danger crisis
event party meeting game match race war battle fight attack crime case trial test exam lesson class course
company business firm group team club band army crew family tribe community society government agency council committee
day week month year hour minute moment season century decade night morning evening
star planet moon sun cloud storm wave island valley desert beach coast
pen pencil paper note file folder document report article essay novel magazine newspaper journal
song album guitar piano drum violin instrument
weapon gun sword bomb shield arrow bow
""".split()
IRREG = {"man": "men", "woman": "women", "child": "children", "person": "people", "mouse": "mice", "goose": "geese",
         "tooth": "teeth", "foot": "feet", "fisherman": "fishermen", "knife": "knives", "wife": "wives", "leaf": "leaves",
         "wolf": "wolves", "thief": "thieves", "life": "lives", "shelf": "shelves", "potato": "potatoes", "tomato": "tomatoes",
         "hero": "heroes", "sheep": None, "fish": None, "deer": None, "series": None, "kid": "kids", "photo": "photos",
         "piano": "pianos", "radio": "radios"}


def plural(w):
    if w in IRREG:
        return IRREG[w]
    if w.endswith(("s", "x", "z", "ch", "sh")):
        return w + "es"
    if w.endswith("y") and w[-2] not in "aeiou":
        return w[:-1] + "ies"
    return w + "s"


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK)
    OUT.mkdir(parents=True, exist_ok=True)

    def single(word):
        ids = tok(" " + word, add_special_tokens=False)["input_ids"]
        ids = [i for i in ids if i != tok.convert_tokens_to_ids("▁")]
        return ids[0] if len(ids) == 1 else None

    the = tok("The", add_special_tokens=False)["input_ids"]
    assert the == [415], the
    verbs = {"is_are": (" is", " are"), "was_were": (" was", " were"), "has_have": (" has", " have")}
    vid = {}
    for k, (s, p) in verbs.items():
        sp = tok.convert_tokens_to_ids("▁")
        a = [i for i in tok(s, add_special_tokens=False)["input_ids"] if i != sp]
        b = [i for i in tok(p, add_special_tokens=False)["input_ids"] if i != sp]
        assert len(a) == 1 and len(b) == 1, (s, a, p, b)
        vid[k] = (a[0], b[0])
    seen, rows, dropped = set(), [], []
    for w in NOUNS:
        if w in seen:
            continue
        seen.add(w)
        pl = plural(w)
        if pl is None:
            dropped.append((w, "no distinct plural"))
            continue
        si, pi = single(w), single(pl)
        if si is None or pi is None:
            dropped.append((w, "multi-token" + (" singular" if si is None else "") + (" plural" if pi is None else "")))
            continue
        for vk, (vs, vp) in vid.items():
            for case in ("singular", "plural"):
                a_ids = [1, 415, si] if case == "singular" else [1, 415, pi]
                b_ids = [1, 415, pi] if case == "singular" else [1, 415, si]
                tgt, foil = (vs, vp) if case == "singular" else (vp, vs)
                rows.append(dict(noun=w, plural=pl, verbs=vk, case=case, row_id=f"{w}:{vk}:{case}", input_ids=a_ids,
                                 reference_ids=b_ids, target_id=tgt, foil_id=foil, changed_positions=[2],
                                 in_sva=w in SVA_LEMMAS))
    with open(OUT / "pairs.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    nouns = sorted({r["noun"] for r in rows})
    json.dump(dict(candidates=len(seen), kept_nouns=len(nouns), rows=len(rows), verbs={k: list(v) for k, v in vid.items()},
                   dropped=dropped, kept=nouns, sva_lemmas_kept=[w for w in nouns if w in SVA_LEMMAS]),
              open(OUT / "build.json", "w"), indent=1)
    print(f"{len(seen)} candidate nouns, {len(nouns)} kept (single token in both forms), {len(rows)} rows")


if __name__ == "__main__":
    main()

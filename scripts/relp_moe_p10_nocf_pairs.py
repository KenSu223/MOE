"""Phase 10 X7 part c (p10-gran): PAIRED versions of two routing-literature behaviours (docs/lit/moe_specialisation.md 1.2.2),
as stage-3 / step-4 manifests for scripts/relp_moe_p8_run3.py.

Tasks (one token differs between the two prompts; the answer is one token and differs):
  b2_lang   output language: 'The English word "sun" in Spanish is "sol". The English word "{w}" in {French|German} is "'
            -> first token of the French / German translation (one-shot example in a third language; ~190 common nouns, word list
            in this file). Changed token = the language name; roles: subject = the language name, final = the opening quote.
  b3_arith  one operand: few-shot '1+2=3\\n5-4=1\\n2+6=8\\n' + '{a}{op}{b}=' vs '{a}{op}{b2}=' -> the single-digit result
            (addition and subtraction, operands and results 0-9). Changed token = the second operand; final = '='.
Commands:
  build     (CPU) candidates per model with the pinned tokenizer: boundary-safe single-token answers, equal lengths, exactly one changed
            position, target != foil -> data/relp_p10/nocf/paired/<model>/candidates_<task>.jsonl (both directions of every pair).
  scan      (GPU) clean margin logit(target) - logit(foil) of every candidate row -> results/relp_p10/nocf/paired/<model>/scan.parquet
  manifest  (CPU) competence filter (margin >= 1 in both directions, as Phase 3 / 6), seed-12 group shuffle, discovery <= 100 pairs,
            held-out <= 80 pairs split as the Phase-9 step-4 manifests (calibration first: >= min(15, max(2, held // 4)) pairs and
            4 rows of one length; the rest halved into validation / test by group) -> data/relp_p10/nocf/paired/<model>_<task>_v1/."""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "data/relp_p10/nocf/paired"
TOK = {"qwen3": "data/relp_sva/tokenizer_qwen3", "mixtral": "data/relp_sva/tokenizer_mixtral", "olmoe": "data/relp_sva/tokenizer"}
PINNED = {m: ROOT / f"data/relp_p9/{m}_l_ioi_v1/manifest.json" for m in TOK}
TASKS = ("b2_lang", "b3_arith")
# English noun, French, German (one-word translations; pairs the model does not know are removed by the competence filter)
WORDS = """house maison Haus|dog chien Hund|cat chat Katze|tree arbre Baum|water eau Wasser|book livre Buch|car voiture Auto|city ville Stadt
|bread pain Brot|milk lait Milch|window fenêtre Fenster|door porte Tür|chair chaise Stuhl|school école Schule|friend ami Freund
|mother mère Mutter|father père Vater|brother frère Bruder|sister sœur Schwester|child enfant Kind|woman femme Frau|man homme Mann
|day jour Tag|night nuit Nacht|moon lune Mond|star étoile Stern|sea mer Meer|river rivière Fluss|mountain montagne Berg
|forest forêt Wald|flower fleur Blume|bird oiseau Vogel|fish poisson Fisch|horse cheval Pferd|cow vache Kuh|apple pomme Apfel
|cheese fromage Käse|egg œuf Ei|meat viande Fleisch|wine vin Wein|beer bière Bier|key clé Schlüssel|money argent Geld|time temps Zeit
|year année Jahr|week semaine Woche|hour heure Stunde|head tête Kopf|hand main Hand|foot pied Fuß|eye œil Auge|heart cœur Herz
|mouth bouche Mund|nose nez Nase|ear oreille Ohr|street rue Straße|church église Kirche|garden jardin Garten|kitchen cuisine Küche
|bed lit Bett|room chambre Zimmer|wall mur Wand|roof toit Dach|train train Zug|ship navire Schiff|boat bateau Boot|plane avion Flugzeug
|bridge pont Brücke|island île Insel|village village Dorf|country pays Land|world monde Welt|language langue Sprache|word mot Wort
|letter lettre Brief|newspaper journal Zeitung|question question Frage|answer réponse Antwort|work travail Arbeit|game jeu Spiel
|song chanson Lied|music musique Musik|picture image Bild|color couleur Farbe|snow neige Schnee|rain pluie Regen|wind vent Wind
|fire feu Feuer|stone pierre Stein|gold or Gold|iron fer Eisen|glass verre Glas|paper papier Papier|shoe chaussure Schuh
|shirt chemise Hemd|hat chapeau Hut|dress robe Kleid|spoon cuillère Löffel|knife couteau Messer|fork fourchette Gabel
|plate assiette Teller|bottle bouteille Flasche|box boîte Kiste|bag sac Tasche|pen stylo Stift|clock horloge Uhr|doctor médecin Arzt
|teacher professeur Lehrer|king roi König|queen reine Königin|war guerre Krieg|peace paix Frieden|love amour Liebe|death mort Tod
|life vie Leben|dream rêve Traum|morning matin Morgen|evening soir Abend|spring printemps Frühling|summer été Sommer|winter hiver Winter
|autumn automne Herbst|salt sel Salz|sugar sucre Zucker|butter beurre Butter|soup soupe Suppe|chicken poulet Huhn|pig cochon Schwein
|sheep mouton Schaf|mouse souris Maus|wolf loup Wolf|bear ours Bär|bee abeille Biene|leaf feuille Blatt|grass herbe Gras|field champ Feld
|sky ciel Himmel|cloud nuage Wolke|earth terre Erde|ice glace Eis|light lumière Licht|shadow ombre Schatten|voice voix Stimme
|name nom Name|face visage Gesicht|tooth dent Zahn|blood sang Blut|bone os Knochen|skin peau Haut|arm bras Arm|leg jambe Bein
|knee genou Knie|shoulder épaule Schulter|neck cou Hals|back dos Rücken|hospital hôpital Krankenhaus|library bibliothèque Bibliothek
|market marché Markt|shop magasin Laden|office bureau Büro|factory usine Fabrik|farm ferme Bauernhof|castle château Schloss
|tower tour Turm|ring bague Ring|mirror miroir Spiegel|candle bougie Kerze|coat manteau Mantel|boy garçon Junge|girl fille Mädchen
|baby bébé Baby|uncle oncle Onkel|husband mari Ehemann|neighbor voisin Nachbar|enemy ennemi Feind|truth vérité Wahrheit
|lie mensonge Lüge|story histoire Geschichte|holiday vacances Urlaub|birthday anniversaire Geburtstag|gift cadeau Geschenk
|meal repas Mahlzeit|dinner dîner Abendessen|fruit fruit Obst|vegetable légume Gemüse|potato pomme Kartoffel|onion oignon Zwiebel
|garlic ail Knoblauch|rice riz Reis|tea thé Tee|coffee café Kaffee|juice jus Saft|honey miel Honig|nut noix Nuss|corner coin Ecke
|side côté Seite|end fin Ende|beginning début Anfang|middle milieu Mitte|north nord Norden|south sud Süden|east est Osten|west ouest Westen"""
LANG_TMPL = 'The English word "sun" in Spanish is "sol". The English word "{w}" in {L} is "'
ARITH_SHOTS = "1+2=3\n5-4=1\n2+6=8\n"


def tok_of(model):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(ROOT / TOK[model]))


def first_token(tok, prefix, answer):
    """Token that follows the prefix when prefix + answer is tokenised; None if the prefix tokens are not a prefix of it."""
    p = tok(prefix)["input_ids"]
    f = tok(prefix + answer)["input_ids"]
    if f[:len(p)] != p or len(f) <= len(p):
        return None, p
    return f[len(p)], p


def pair_rows(task, gid, case, pa, pb, ans_a, ans_b, tok, special):
    ta, ia = first_token(tok, pa, ans_a)
    tb, ib = first_token(tok, pb, ans_b)
    if ta is None or tb is None or ta == tb or len(ia) != len(ib):
        return None
    diff = [i for i, (x, y) in enumerate(zip(ia, ib)) if x != y]
    if len(diff) != 1:
        return None
    s, T = diff[0], len(ia)
    mask = [1 if x in special else 0 for x in ia]
    rows = []
    for d, (ci, ri, t, f, cp, rp, ca, ra) in enumerate(((ia, ib, ta, tb, pa, pb, ans_a, ans_b), (ib, ia, tb, ta, pb, pa, ans_b, ans_a))):
        rows.append({"clean_prefix": cp, "patch_prefix": rp, "clean_answer": ca, "patch_answer": ra, "case": case,
                     "row_id": f"{task}:{gid}:{'A>B' if d == 0 else 'B>A'}", "group_id": gid, "input_ids": ci, "reference_ids": ri,
                     "target_id": t, "foil_id": f, "special_tokens_mask": mask, "changed_positions": [s], "subject_positions": [s],
                     "roles": {"subject": s, "final": T - 1}, "task": task, "pair_id": gid, "direction": d})
    return rows


def build(models):
    for model in models:
        tok = tok_of(model)
        special = set(tok.all_special_ids)
        out = OUT / model
        out.mkdir(parents=True, exist_ok=True)
        stats = {}
        # b2_lang
        rows, n_items = [], 0
        for ent in WORDS.replace("\n", "").split("|"):
            w, fr, de = ent.split()
            n_items += 1
            r = pair_rows("b2_lang", f"w_{w}", "fr|de", LANG_TMPL.format(w=w, L="French"), LANG_TMPL.format(w=w, L="German"),
                          fr + '"', de + '"', tok, special)
            if r:
                rows += r
        stats["b2_lang"] = dict(items=n_items, pairs=len(rows) // 2)
        with open(out / "candidates_b2_lang.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        # b3_arith: second operand swapped, results single digits, both directions; addition and subtraction
        rows, n_items = [], 0
        for op in "+-":
            for a in range(10):
                res = (lambda b: a + b) if op == "+" else (lambda b: a - b)
                bs = [b for b in range(10) if 0 <= res(b) <= 9]
                for i, b in enumerate(bs):
                    for b2 in bs[i + 1:]:
                        n_items += 1
                        gid = f"{'add' if op == '+' else 'sub'}_{a}_{b}_{b2}"
                        r = pair_rows("b3_arith", gid, "add" if op == "+" else "sub", f"{ARITH_SHOTS}{a}{op}{b}=",
                                      f"{ARITH_SHOTS}{a}{op}{b2}=", str(res(b)), str(res(b2)), tok, special)
                        if r:
                            rows += r
        stats["b3_arith"] = dict(items=n_items, pairs=len(rows) // 2)
        with open(out / "candidates_b3_arith.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        json.dump(stats, open(out / "build.json", "w"), indent=1)
        print(model, stats, flush=True)


def scan(model, model_dir):
    import pandas as pd
    import torch
    from moetrace.relp_moe_stream import Group, StreamRelP, forward_pass
    m = StreamRelP(str(Path(model_dir).resolve()), device="cuda", dtype=torch.bfloat16)
    rows = []
    for task in TASKS:
        rows += [json.loads(x) for x in open(OUT / model / f"candidates_{task}.jsonl")]
    by_len = {}
    for i, r in enumerate(rows):
        by_len.setdefault(len(r["input_ids"]), []).append(i)
    groups = [Group(f"T{T}", torch.tensor([rows[i]["input_ids"] for i in idx]), [rows[i]["target_id"] for i in idx],
                    [rows[i]["foil_id"] for i in idx]) for T, idx in by_len.items()]
    forward_pass(m, groups)
    margin = {}
    for (T, idx), g in zip(by_len.items(), groups):
        for j, i in enumerate(idx):
            margin[i] = float(g.delta[j])
    out = ROOT / f"results/relp_p10/nocf/paired/{model}"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dict(row_id=r["row_id"], task=r["task"], group_id=r["group_id"], case=r["case"], T=len(r["input_ids"]),
                       margin=margin[i]) for i, r in enumerate(rows)]).to_parquet(out / "scan.parquet", index=False)
    json.dump({"status": "complete", "rows": len(rows), "command": sys.argv, "model_dir": str(model_dir)}, open(out / "run_meta.json", "w"))
    print("scan done", len(rows), flush=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def manifest(models, n_disc=100, n_held=80):
    import pandas as pd
    for model in models:
        sc = pd.read_parquet(ROOT / f"results/relp_p10/nocf/paired/{model}/scan.parquet")
        ok_groups = set(sc.groupby("group_id").margin.min().loc[lambda s: s >= 1].index)
        pin = json.loads(PINNED[model].read_text())
        for task in TASKS:
            rows = [json.loads(x) for x in open(OUT / model / f"candidates_{task}.jsonl")]
            mg = dict(zip(sc.row_id, sc.margin))
            for r in rows:
                r["scan_margin_clean"] = mg[r["row_id"]]
            groups = sorted({r["group_id"] for r in rows if r["group_id"] in ok_groups})
            n_cand = len({r["group_id"] for r in rows})
            random.Random(12).shuffle(groups)
            nd = min(n_disc, int(round(len(groups) * 0.55)))
            disc_g, held_g = groups[:nd], groups[nd:nd + n_held]
            by_g = {}
            for r in rows:
                by_g.setdefault(r["group_id"], []).append(r)
            # calibration: modal length first (4 rows of one length for run3's verify), then until >= target pairs
            lens = pd.Series([len(by_g[g][0]["input_ids"]) for g in held_g], index=held_g)
            modal = int(lens.mode().iloc[0]) if len(lens) else 0
            need = min(15, max(2, len(held_g) // 4))
            first = [g for g in held_g if lens[g] == modal][:2]
            cal_g = first + [g for g in held_g if g not in first][:max(0, need - len(first))]
            rest = [g for g in held_g if g not in cal_g]
            half = len(rest) // 2
            splits = {"discovery": disc_g, "calibration": cal_g, "validation": rest[:half], "test": rest[half:]}
            d = OUT / f"{model}_{task}_v1"
            (d / task).mkdir(parents=True, exist_ok=True)
            files, audit = {}, {}
            for sp, gs in splits.items():
                rs = [r for g in gs for r in by_g[g]]
                p = d / task / f"{sp}.jsonl"
                with open(p, "w") as f:
                    for r in rs:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                files[sp] = sha(p)
                audit[sp] = dict(rows=len(rs), pairs=len(gs), lengths=pd.Series([len(r["input_ids"]) for r in rs]).value_counts().sort_index().to_dict(),
                                 cases=pd.Series([r["case"] for r in rs]).value_counts().to_dict())
            meta = {"schema": 1, "profile": "p10_paired", "seed": 12, "model": pin["model"], "tokenizer_sha256": pin["tokenizer_sha256"],
                    "source_revision": "scripts/relp_moe_p10_nocf_pairs.py (templates in the script)",
                    "tokenization": "raw prefix, add_special_tokens=True, no chat template, no padding",
                    "roles": {"subject": "the changed token (language name / second operand)", "final": "last token"},
                    "prepare_script_sha256": sha(__file__),
                    "tasks": {task: {"task": task, "files_sha256": files, "audit": audit,
                                     "funnel": dict(candidate_pairs=n_cand, margin_pairs=len(groups)),
                                     "competence": "logit(target) - logit(foil) >= 1 on both prompts of the pair",
                                     "split_rule": "groups shuffled with random.Random(12); discovery = first min(100, 55 %); held-out = next <= 80; "
                                                   "calibration = 2 groups of the modal length + more until min(15, max(2, held // 4)); rest halved"}}}
            json.dump(meta, open(d / "manifest.json", "w"), indent=1, ensure_ascii=False)
            print(model, task, dict(candidates=n_cand, margin=len(groups)), {k: v["pairs"] for k, v in audit.items()}, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("build", "scan", "manifest"))
    ap.add_argument("--models", nargs="+", default=["qwen3", "mixtral", "olmoe"])
    ap.add_argument("--model-dir")
    a = ap.parse_args()
    if a.command == "build":
        build(a.models)
    elif a.command == "scan":
        scan(a.models[0], a.model_dir)
    else:
        manifest(a.models)


if __name__ == "__main__":
    main()

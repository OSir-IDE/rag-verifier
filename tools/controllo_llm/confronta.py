"""Confronta le risposte con le etichette di costruzione. Stampa solo aggregati.
Uso: confronta.py items.jsonl cartella_per_codex chiave.json disaccordi.csv
Il CSV si crea la prima volta; Orfeo scrive in 'errore' si/no, poi si rilancia per i totali confermati."""
import csv, hashlib, io, json, sys
from collections import Counter
from pathlib import Path

items, out, key, dis = map(Path, sys.argv[1:5])
raw = items.read_bytes(); K = json.loads(key.read_text(encoding="utf-8"))
if hashlib.sha256(raw).hexdigest() != K["sha256_items"]:
    raise SystemExit("items.jsonl è cambiato dopo la preparazione.")
R = {r["id"]: r for r in map(json.loads, filter(str.strip, raw.decode("utf-8-sig").splitlines()))}
LAB = {"entailment", "contradiction", "neutral", "conflict"}


def load(name, ids, ok):
    f = out / name
    if not ids:
        return []
    rows = [json.loads(l) for l in f.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    if sorted(r["n"] for r in rows) != list(range(1, len(ids) + 1)):
        raise SystemExit(f"{name}: risposte mancanti, doppie o in più ({len(rows)} su {len(ids)}).")
    if bad := [r["n"] for r in rows if not ok(r)]:
        raise SystemExit(f"{name}: risposte non valide ai casi {bad}")
    return sorted(rows, key=lambda r: r["n"])


A = load("answers_cases.jsonl", K["cases"], lambda r: r.get("label") in LAB and isinstance(r.get("well_formed"), bool))
B = load("answers_paraphrases.jsonl", K["paraphrases"], lambda r: isinstance(r.get("same_meaning"), bool))
D, tab = [], Counter()
for r, i in zip(A, K["cases"]):
    x = R[i]; diff = r["label"] != x["etichetta"]
    tab[(x["gruppo"], "disaccordi" if diff else "accordi")] += 1
    tab["mal formati"] += not r["well_formed"]
    if diff or not r["well_formed"]:
        D.append(["caso" if diff else "mal_formato", i, x["etichetta"], r["label"], r["well_formed"], r.get("reason", ""), x["claim"], "\n".join(x["pool"]), ""])
for r, i in zip(B, K["paraphrases"]):
    if not r["same_meaning"]:
        x = R[i]
        D.append(["parafrasi", i, "stesso significato", "significato diverso", "", r.get("reason", ""), x["claim"], R[x["parafrasi_di"]]["claim"], ""])
ids = {(d[0], d[1]) for d in D}
verdict = {}
if dis.exists():
    # Excel può salvare in cp1252, usare la virgola come separatore e togliere gli zeri iniziali agli id
    data = dis.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")
    norm = lambda tipo, i: (tipo, i.strip().lstrip("0"))
    orig = {norm(*k): k for k in ids}
    sep = ";" if ";" in text.split("\n", 1)[0] else ","
    rows = list(csv.DictReader(io.StringIO(text, newline=""), delimiter=sep))
    if len(orig) != len(ids) or len(rows) != len(ids) or {norm(r["tipo"], r["id"]) for r in rows} != set(orig):
        raise SystemExit("Il CSV dei disaccordi non corrisponde alle risposte attuali.")
    verdict = {orig[norm(r["tipo"], r["id"])]: r["errore"].strip().lower() for r in rows}
    if strani := sorted({v for v in verdict.values()} - {"", "si", "sì", "no"}):
        raise SystemExit(f"Colonna 'errore': valori non ammessi {strani}. Usa si, no o lascia vuoto.")
else:
    with open(dis, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["tipo", "id", "etichetta_costruzione", "risposta_llm", "ben_formato", "motivo_llm", "claim", "evidenze_o_originale", "errore"])
        w.writerows(D)
for g in sorted({k[0] for k in tab if isinstance(k, tuple)}):
    print(f"{g}: accordi {tab[(g, 'accordi')]}, disaccordi {tab[(g, 'disaccordi')]}")
print(f"frasi mal formate: {tab['mal formati']} (riportate a parte: il 10% del §7.3 riguarda solo le etichette)")
nel = [i for i in K["cases"] if R[i]["gruppo"] == "in_scope"]
for nome, tipo, n, ammessi in (("caso", "caso", len(A), None), ("caso in_scope", "caso", len(nel), set(nel)), ("parafrasi", "parafrasi", len(B), None)):
    if n:
        S = [k for k in ids if k[0] == tipo and (ammessi is None or k[1] in ammessi)]
        no = sum(verdict.get(k) == "no" for k in S); si = sum(verdict.get(k) in ("si", "sì") for k in S)
        e = len(S) - no  # un disaccordo non rivisto conta come errore
        print(f"{nome}: {n} totali, {len(S)} da rivedere, confermati {si}, respinti {no}, non rivisti {len(S)-si-no} -> errori {e}/{n} = {e/n:.1%} ({'OLTRE' if e > .1*n else 'entro'} il 10%)")

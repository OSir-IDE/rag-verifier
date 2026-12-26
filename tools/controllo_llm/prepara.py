"""Prepara i casi alla cieca. Uso: prepara.py items.jsonl cartella_per_codex chiave.json [--seed N]"""
import argparse, hashlib, json, random, shutil
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("items"); p.add_argument("out"); p.add_argument("key"); p.add_argument("--seed", type=int, default=20261226)
a = p.parse_args()
out, key = Path(a.out), Path(a.key)
if key.exists() or (out.exists() and any(out.iterdir())):
    raise SystemExit("Uscita già presente: non sovrascrivo.")
if out.resolve() in key.resolve().parents:
    raise SystemExit("La chiave non può stare nella cartella di Codex.")
raw = Path(a.items).read_bytes()
rows = [json.loads(l) for l in raw.decode("utf-8-sig").splitlines() if l.strip()]
by_id = {r["id"]: r for r in rows}
assert len(by_id) == len(rows), "id duplicati"
para = [r for r in rows if r["parafrasi_di"] or r["gruppo"] == "paraphrased"]
base = [r for r in rows if not (r["parafrasi_di"] or r["gruppo"] == "paraphrased")]
rng = random.Random(a.seed)
rng.shuffle(base); rng.shuffle(para)
dump = lambda f, L: (out / f).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in L), encoding="utf-8")
out.mkdir(parents=True, exist_ok=True); key.parent.mkdir(parents=True, exist_ok=True)
dump("cases.jsonl", [{"n": n, "claim": r["claim"], "evidence": r["pool"]} for n, r in enumerate(base, 1)])
dump("paraphrases.jsonl", [{"n": n, "original": by_id[r["parafrasi_di"]]["claim"], "paraphrase": r["claim"]} for n, r in enumerate(para, 1)])
shutil.copy(Path(__file__).with_name("ISTRUZIONI.md"), out / "ISTRUZIONI.md")
key.write_text(json.dumps({"seed": a.seed, "sha256_items": hashlib.sha256(raw).hexdigest(),
    "sha256_istruzioni": hashlib.sha256((out / "ISTRUZIONI.md").read_bytes()).hexdigest(),
    "cases": [r["id"] for r in base], "paraphrases": [r["id"] for r in para]}, indent=1), encoding="utf-8")
print(f"casi: {len(base)}, parafrasi: {len(para)}")

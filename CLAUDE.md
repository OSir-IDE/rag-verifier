# rag_verifier — istruzioni per Claude Code

Pacchetto Python di Orfeo che verifica affermazioni (claim) contro evidenze recuperate (RAG) e assegna una relazione:
entailment / contradiction / neutral / conflict. Progetto personale di Orfeo, nato dagli argomenti del corso LUISS "AI Frontiers: Large Language Models".
Lingua: italiano con Orfeo (risposte, commenti, commit); README e docstring in inglese.

## Architettura (da verificare, non da dare per scontata)

- `ranker.py`: CrossEncoder che ordina le evidenze.
- `qwen_relation.py`, `relation.py`, `parsing.py`: relazione affidata a Qwen2.5-7B (4 bit, richiede CUDA) con parsing dell'output.
- `symbolic.py`: confronto simbolico su "ancore" (punteggi X/Y, intervalli k, KiB, token, polarità). Solo inglese.
  (`symbolic_hardened.py` rimosso in 93dac5a, resta in git su e046cd1.)
- `pipeline.py`: orchestrazione. `diagnostics.py`: diagnostica. `models.py`: strutture dati.
- Test: `test_rag_verifier_core.py`, `test_rag_verifier_topk.py`, `test_rag_verifier_v1.py`.

## Compito 1 — audit (solo lettura, niente modifiche)

Produci un rapporto `AUDIT.md` che risponda, con riferimenti a file e righe:
1. Il codice fa quello che dice il README e la docstring di `pipeline.py`? Elenca le differenze.
2. Come vengono combinati ranker, Qwen e confronto simbolico? Quando vince l'uno e quando l'altro? Dove nasce l'etichetta `conflict`?
3. Ci sono regole costruite su esempi specifici (valori scritti nel codice, soglie tarate su pochi casi)? Segnalale come rischio di overfitting.
4. Ci sono percorsi assoluti, dati personali o dipendenze dalla macchina di Orfeo?
5. Quali parti non sono coperte dai test? I test passano? (`python -m pytest -q`, un modello alla volta)
6. Limiti noti da confermare o smentire: copre solo claim con ancore specifiche, solo inglese, inversione dei ruoli non rilevata.

Il rapporto non deve giudicare i risultati: deve dire cosa è dimostrato dal codice e cosa no.

## Compito 2 — miglioramenti (AUDIT.md approvato; un passo alla volta, fermati dopo ciascuno e aspetta il via di Orfeo)

Ordine di lavoro, un commit per modifica coerente, ogni correzione con un test che prima la riproduce:
1. **Test veri. FATTO** (commit 860124f, a260f6f, 582dee6, 690dbd3): import pigro, test del nucleo con `assert`, test della pipeline
   con verificatore finto, test GPU marcati `gpu` e saltati di default.
2. **Bug dimostrati dall'audit (§6.4). FATTO** (commit 93c2e90, 78bbdb4, 2a5d29d, 53f8521, e5cffd5, 93564f2, fce3f4e),
   uno per commit: polarità per sottostringa, valori multipli nell'evidenza,
   `mask_anchor` che solleva `ValueError`, "networking" mascherato, date lette come punteggi, "not fully available".
   Per ogni bug: prima un test che descrive il comportamento corretto e fallisce (`xfail(strict=True)`), poi la correzione
   che toglie l'`xfail`. Nessun test deve cristallizzare un comportamento sbagliato.
3. **`symbolic_hardened.py`. FATTO** (commit af32b00, 93dac5a): Opzione A: rimosso symbolic_hardened.py dopo replay
   descrittivo post-holdout (45 righe, solo top-1 per claim, 0 discordanze tra v0.1, attuale e hardened). Non copre le
   evidenze in posizione 2-3 né l'aggregazione per claim. Il legame con la configurazione HIST originale non è
   ricostruibile dal codice.
4. **Pacchetto e riproducibilità. FATTO** (commit ec8c8d6, 9a8f8c8, 6280c90, fbda444): `pyproject.toml`, versione unica
   0.2.0 in `rag_verifier.__version__`, `revision` fissate in `rag_verifier/config.py`, README onesto (limiti: solo ancore,
   solo inglese; nessun numero attribuito a questo codice finché non è riprodotto).
5. **Valutazione**: ablazione ranker / Qwen / simbolico e nuovo insieme di test mai visto (vedi regole sui risultati).

Versioni: il tag `v0.1` (e046cd1) è lo snapshot a cui si riferiscono i risultati sperimentali; il tag `v0.2.0` (fbda444)
marca il codice corretto. **Versione corrente del codice congelato: v0.2.1** (tag locale su 5eb1fe7, emendamento 8). I
risultati sperimentali riguardano solo v0.1 e non sono riprodotti né con v0.2.0 né con v0.2.1.

Comandi di test: `python -m pytest -q` è sicuro (430 test senza GPU; i 7 test `gpu` sono esclusi da `addopts`).
I test GPU (`-m gpu`) solo su richiesta di Orfeo, dopo aver controllato che il C1 non stia girando e che Ollama non occupi la VRAM.

## Stato del lavoro (2026-10-21)

- **Compito 2, passi 1-4: fatti.**
- **Passo 5: in corso.** `PREREGISTRATION_EVAL.md` con gli emendamenti 1-9 e il registro dei file dell'holdout.
- **Fatti nel passo 5:** registro dei file dell'holdout (267db74); moduli di analisi ed esecuzione (7af0bc2, 3d6727b,
  9c6d9ed, fe6832f); allocazione proporzionale agli strati (c5ffa47, emendamento 6); prova del prompt di Qwen diretto
  sul pilota, 1 revisione su 3, prompt congelato a a4ba5b2 (emendamento 7); prova di A1, A3 e A4 sul pilota
  (`dev_runs\pilot_rev1`); correzione del parser per i conteggi di token con suffisso K/M/B/T (b9a432e, v0.2.1,
  emendamento 8); prova delle parafrasi con Mistral sul pilota (`dev_runs\pilot_para`), con il backend corretto in
  337b5cf e il controllo sulla sequenza delle quantità in 046186a (emendamento 9).
- **Attenzione:** gli item di `dev_runs\pilot` e `dev_runs\pilot_rev1` precedono la correzione c5ffa47 e non hanno
  claim neutral nell'ambito; `dev_runs\pilot_c5ffa47` è rigenerato con c5ffa47. Le prove sul pilota sono state fatte
  con v0.2.0, prima della correzione del parser.
- **L'holdout è fissato ma nessun claim esiste.** Nessuno deve leggere o stampare i testi di `data\holdout`.
- **Decisioni sul piano di `tools/run_eval.py`:** due caricamenti separati di Qwen per A1 e A2; `max_new_tokens` = 32
  per A2; bootstrap a cluster per documento solo descrittivo; output grezzi di A2 salvati in `data\holdout\results\`.
- **Passi che restano**, in ordine:
  1. registro del congelamento (tag, seed, impronte);
  2. generazione dell'holdout;
  3. controllo a campione;
  4. esecuzione;
  5. analisi.
- **Esecuzione dal tag congelato.** Le braccia si lanciano da `git checkout eval-freeze-1`, non da `main`: dopo il
  congelamento `main` ha commit solo di documentazione (18550f5, 6c9bdc4) e `run_eval.py` registra HEAD nell'identità
  del run.
- **Bug `score-contradiction` rimandato (decisione di Orfeo, 2026-12-02).** Il filtro di relazione di Qwen scarta
  l'evidenza che contraddice (falso `neutral`, test `xfail`). Non si corregge prima della valutazione: v0.2.1 si valuta
  così com'è; la correzione (prompt congelati in `qwen_relation.py` o regola del filtro) diventa v0.3, con un nuovo
  holdout.

## Regole sui risultati (non negoziabili)

1. **Holdout.** Risultati ufficiali (dalla storia del progetto, da confermare nel codice e nei file, non da dare per scontati):
   due holdout distinti da 45 claim ciascuno. Exp11: pipeline 09C+10B congelata prima di Exp11, 37/45 (Qwen diretto: 44/45).
   Exp13: architettura "HIST" (12D) congelata prima di Exp13, 42/45 (Qwen diretto: 37/45; 5 casi discordanti a 0, McNemar esatto p = 0,0625,
   non significativo). Un audit cieco (Exp14C) riduce il vantaggio da 5 casi a 1; senza la regola di rescue ("strict") HIST fa 35/45.
   I confronti Exp14A-R2 su Exp13 sono post-holdout e descrittivi. I dati sono sintetici e progettati dalla stessa persona
   (rischio di designer leakage). `A_V2`, corretto dopo aver visto Exp13, è development. Tutto il resto è development.
   **Non citare mai 37/45 o 42/45 senza baseline, intervalli di confidenza e questi limiti.**
2. **Mai misurare un miglioramento sull'holdout esistente.** Per valutare le modifiche serve un insieme nuovo, mai visto.
   Orfeo non ha annotatori: proponi come costruirlo (documenti nuovi, etichette dalla costruzione stessa, controlli a campione
   fatti da Orfeo) e distingui sempre development, holdout vero e post-holdout.
3. Meglio nessun numero che un numero falso: se un risultato non è riproducibile, dillo.
4. Orfeo mette in discussione le scelte metodologiche: spiega il perché, mostra alternative e numeri, non imporre.

## Risorse e confini

- **Non toccare mai** la cartella dello studio C1 (`AI-Frontiers-Lab`, protocol/, audit/, results/): è congelata e preregistrata.
- Usa solo il venv di questa cartella; niente `pip install` altrove.
- GPU: RTX 5070 Laptop 8 GB. Un modello alla volta. Non lanciare run mentre sono in corso quelli del C1 (chiedi a Orfeo).
- **Mai leggere, stampare o committare** `.env`, token, chiavi, `checkpoints/`, `snapshots/`, dataset di terzi (RefNLI, AmbiFC, VitaminC).
- Windows/PowerShell: niente comandi bash. Prima di ogni modifica ai file chiedi conferma.

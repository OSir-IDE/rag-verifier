# rag_verifier — istruzioni per Claude Code

Pacchetto Python di Orfeo che verifica affermazioni (claim) contro evidenze recuperate (RAG) e assegna una relazione:
entailment / contradiction / neutral / conflict. Nato per il corso LUISS "AI Frontiers: Large Language Models".
Lingua: italiano con Orfeo (risposte, commenti, commit); README e docstring in inglese.

## Architettura (da verificare, non da dare per scontata)

- `ranker.py`: CrossEncoder che ordina le evidenze.
- `qwen_relation.py`, `relation.py`, `parsing.py`: relazione affidata a Qwen2.5-7B (4 bit, richiede CUDA) con parsing dell'output.
- `symbolic.py`, `symbolic_hardened.py`: confronto simbolico su "ancore" (punteggi X/Y, intervalli k, KiB, token, polarità). Solo inglese.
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

## Compito 2 — miglioramenti (solo dopo l'approvazione dell'audit)

Proponi un elenco ordinato per impatto e rischio; non implementare nulla senza il via di Orfeo. Una modifica alla volta,
un commit per modifica coerente, test verdi.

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

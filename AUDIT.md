# AUDIT — rag_verifier (snapshot `e046cd1`, "v0.1")

Data: 2026-10-20. Audit in sola lettura: nessun file di codice modificato, nessun pacchetto installato, nessun modello caricato.

> **Aggiornamento (Compito 2, passo 3).** `rag_verifier/symbolic_hardened.py` è stato rimosso dal repository: resta
> l'unica implementazione `symbolic.py`. I riferimenti a quel file in questo rapporto (§1.2 punto 2, §3.1, §5.3, §6.4)
> descrivono lo snapshot `e046cd1`, dove il file è ancora leggibile (`git show e046cd1:rag_verifier/symbolic_hardened.py`).
> Il replay descrittivo post-holdout (`tools/replay_symbolic.py`, 45 righe a livello di evidenza) non ha mostrato
> discordanze tra v0.1, l'implementazione attuale e hardened. Il legame con la configurazione HIST originale resta
> non ricostruibile dal codice (§1.2 punto 9).

## Metodo e cosa è stato eseguito

- Letti per intero: tutti i moduli in `rag_verifier/`, i tre file in `tests/`, `pytest.ini`, `.gitignore`,
  `requirements_snapshot.txt`, `.claude/settings.json`. **Non** letti: `.env` (vietato).
- **Eseguito** (unica esecuzione di codice): uno script di prova fuori dal repository che carica *solo* i moduli
  puri `parsing.py`, `symbolic.py`, `symbolic_hardened.py`, `models.py`, `pipeline.py` senza passare da
  `rag_verifier/__init__.py` (quindi senza torch/transformers), con un `relation_verifier` finto e scriptato al posto
  di Qwen. Interprete: `.venv\Scripts\python.exe -B` (nessun `__pycache__` scritto; `git status` pulito dopo).
  I risultati sono marcati **[eseguito]** sotto. Tutto il resto è **[da lettura]**: dedotto dal codice, non eseguito.
- **Non eseguito**: `pytest`, e i casi di `test_rag_verifier_core.py` (tentativo di eseguirli fuori da pytest
  bloccato dal sistema di permessi; servirà il via di Orfeo, vedi §5).

Legenda di affidabilità: **dimostrato** = segue dal codice (o da un'esecuzione riportata); **non dimostrabile qui** =
richiede dati, risultati o esecuzioni che non sono in questo repository.

---

## 1. Il codice fa quello che dicono README e docstring di `pipeline.py`?

### 1.0 Il README non esiste
Il repository non contiene alcun README (`git ls-files` elenca solo `CLAUDE.md`, `pytest.ini`, `.gitignore`,
`requirements_snapshot.txt`, il pacchetto e i test). Il confronto è quindi possibile solo con le docstring.

### 1.1 Cosa corrisponde (dimostrato)
| Affermazione della docstring (`pipeline.py:15-49`) | Codice |
|---|---|
| ranking delle evidenze, poi verifica indipendente delle Top-k | `pipeline.py:837-925` (rank → slice `[:k]` → `verify_evidence` per riga) |
| solo entailment → entailment; solo contradiction → contradiction | `pipeline.py:464-568`, `575-679` |
| entailment + contradiction → conflict | `pipeline.py:306-457` |
| nessuna evidenza decisiva → neutral | `pipeline.py:686-783` |
| il CrossEncoder è un ranker, non decide | lo score serve solo a ordinare (`ranker.py:93-100`) e viene copiato in `retrieval_score`; nessuna soglia (`ranker.py:10-14`) |

### 1.2 Differenze e omissioni (dimostrate)
1. **Cancello sulle ancore non documentato.** Se il claim non contiene un'ancora riconosciuta, ogni evidenza riceve
   `neutral` *prima* di chiamare Qwen (`pipeline.py:98-118`). La docstring non lo dice. A livello aggregato la causa
   sparisce: lo stadio diventa `topk_no_decisive_evidence`, e `unsupported_anchor_type` resta solo dentro
   `metadata["evidence_results"]` **[eseguito: P12]**.
2. **Il simbolico usato è quello "non hardened".** `pipeline.py:8-10` importa `symbolic.symbolic_verdict`;
   `symbolic_hardened.py` non è importato né da `pipeline.py` né da `__init__.py` (`__init__.py:1-59`). Le sue
   protezioni (confini di parola `symbolic_hardened.py:82-94`, polarità con sovrapposizioni `592-647`,
   *fail-closed* su valori multipli `785-822`, confronto su `evidence_span` `703-716`) **non sono attive**.
3. **Lo `slot_span` di Qwen non viene usato.** Qwen lo produce e lo valida (`qwen_relation.py:567-646`), ma
   `pipeline.py:144-151` confronta i valori sull'intera frase di evidenza. Il parametro `evidence_span` di
   `symbolic_hardened.symbolic_verdict` (`symbolic_hardened.py:670`) fa pensare a un collegamento previsto e mai fatto.
4. **`confidence` è sempre `None`.** `QwenRelationVerifier` restituisce sempre `confidence=None`
   (`qwen_relation.py:1280`, `1429`); l'aggregato la azzera di nuovo (`pipeline.py:369`, `735`). Il campo in
   `models.py:25` non porta informazione.
5. **Nel `conflict`, `relation_match=True` è scritto a mano** (`pipeline.py:343-344`), non derivato dalle righe.
6. **Il primo verdetto vince sulle righe neutral, ma la docstring non dice come si pesano le evidenze:** non si
   pesano. Un'entailment e due contradiction danno `conflict` come due a uno; lo score del ranker non entra
   nella decisione (`pipeline.py:270-310`).
7. **Versioni incoerenti.** La docstring dice "V1.1" (`pipeline.py:18`), `__version__ = "0.4.0"` (`__init__.py:52`),
   il commit dice "v0.1", e `test_rag_verifier_v1.py` è scritto per un'interfaccia V1 non più compatibile (§5.3).
8. **Riferimenti a componenti inesistenti.** `relation.py:25-26` cita un backend futuro `JevRelationVerifier`, che non
   esiste nel repository.
9. **"Frozen" senza alcun meccanismo.** `qwen_relation.py:22-24` ("FROZEN PROMPTS") e `qwen_relation.py:260-262`
   ("Frozen … derived from the Exp12D / Exp13B development architecture") non sono garantiti da hash, versione o test.
   **Non dimostrabile qui** che questo codice sia identico all'architettura congelata prima di Exp13 (CLAUDE.md la
   chiama "HIST (12D)"; la docstring cita anche "Exp13B"). In particolare non si sa se HIST usasse `symbolic.py` o
   `symbolic_hardened.py`.
10. **Effetti collaterali non documentati.** Nei rami entailment e contradiction l'oggetto per riga viene mutato
    (`pipeline.py:483-492`, `594-603`) prima di serializzare `evidence_results`. Per questo la riga primaria in
    `evidence_results` riporta `decision_stage="topk_entailment"` invece di `symbolic_match`, e la diagnostica perde
    lo stadio originale **[eseguito: P13]**.
11. **Ramo morto.** `pipeline.py:786-802` (`no_verified_evidence`) non è raggiungibile: `ranking` non vuoto e `k ≥ 1`
    garantiscono almeno una riga (`pipeline.py:846-887`).

---

## 2. Come si combinano ranker, Qwen e confronto simbolico

### 2.1 Flusso per una singola evidenza (`pipeline.verify_evidence`, `pipeline.py:92-202`)
```
claim ─► extract_anchor(claim)                         parsing.py:82-279
          └─ None ─► neutral "unsupported_anchor_type"  (Qwen NON chiamato)
          └─ ancora ─► mask_anchor → claim con <ANCHOR>  parsing.py:282-322
                     ─► Qwen.verify(masked_claim, evidence, kind)  → relation_match
                     ─► symbolic_verdict(claim, evidence, relation_match)
```

### 2.2 Dentro `QwenRelationVerifier.verify` (`qwen_relation.py:1213-1459`)
| Passo | Righe | Logica |
|---|---|---|
| B: slot semantico (LLM, sempre chiamato) | 1224-1235 | `slot_present` + `slot_span` verificato come sottostringa |
| candidato deterministico (regex) | 1242-1259 | ci sono valori dello stesso tipo d'ancora nell'evidenza? |
| `current_slot` | 1262-1268 | `deterministic_candidate OR B.slot_present` |
| uscita anticipata | 1272-1304 | se `current_slot` è falso: `relation_match=False`, nessun'altra chiamata LLM |
| decomposizione rigida (LLM) | 1311-1322 | soggetto/attributo, `same_subject`, `same_attribute` |
| compatibilità soft (LLM, riceve la decomposizione) | 1329-1343 | subject ∈ {same, compatible} AND attribute ∈ {same, paraphrase} |
| D | 1350-1356 | `current_slot AND soft.relation_match` |
| **rescue** | 1363-1373 | `current_slot AND B.slot_present AND decomposition.same_subject` |
| **E = relation_match** | 1376-1380 | `D OR rescue` |
| `label` | 1389-1419 | solo diagnostica, non influenza la decisione |

Fatti che seguono dal codice (dimostrati):
- **`same_attribute` e `relation_match` della decomposizione rigida non entrano mai nella decisione.** Della
  decomposizione conta solo `same_subject`, e solo dentro il rescue.
- **Il rescue scavalca il rifiuto soft**, anche quando il soft dice `attribute_compatibility="different"`: basta che
  B veda uno slot e che la decomposizione dica "stesso soggetto". Secondo CLAUDE.md, senza questa regola ("strict")
  HIST fa 35/45 invece di 42/45. **Non dimostrabile qui**: nel repository non ci sono né il codice "strict" né i dati.
- **Il regex può superare il "no slot" di B**: se l'evidenza contiene un valore dello stesso tipo, si passa comunque a
  decomposizione e soft (1262-1268).
- **Fallback in caso di JSON non valido**: dopo `max_attempts=3` tentativi falliti, B → `slot_present=False`
  (743-758), decomposizione → tutto `False` (936-966), soft → `uncertain/insufficient` (1182-1206). Gli errori di
  parsing spingono quindi verso `neutral`.
- Costo: da 1 a 3 chiamate LLM per evidenza, ognuna fino a 3 tentativi; con `top_k=3` fino a 27 generazioni per claim.

### 2.3 Decisione simbolica (`symbolic.py:14-156`)
1. `relation_match` falso → `neutral` / `relation_abstain` (71-90)
2. nessun valore estraibile dall'evidenza → `neutral` / `relation_match_but_no_value` (93-114)
3. `target_value in evidence_values` → `entailment` (117-136)
4. altrimenti → `contradiction` (139-156)

### 2.4 Chi vince e quando
- **Ranker**: decide solo *quali* k frasi vengono verificate e quale diventa l'evidenza "primaria". Se il numero di
  evidenze è ≤ k, il ranker **non può cambiare il verdetto**: è il caso di tutti i test end-to-end (3 evidenze,
  `top_k=3`; vedi §5). Senza ranker conta l'ordine di input (`pipeline.py:225-244`) **[eseguito: P14]**.
- **Qwen**: ha solo un **veto**. Può trasformare tutto in `neutral`, ma non sceglie mai tra entailment e
  contradiction.
- **Regex/simbolico**: decide tra entailment e contradiction e può forzare `neutral` se il valore non è in un formato
  riconosciuto (es. `72KB` invece di `72 KiB`) **[eseguito: P3]**.
- **Aggregazione**: conta solo la presenza di almeno un'entailment e/o una contradiction tra le Top-k; le righe
  neutral vengono ignorate.

### 2.5 Dove nasce `conflict`
**Solo** in `pipeline._aggregate`, `pipeline.py:306-310`: almeno una riga `entailment` e almeno una `contradiction`
tra le Top-k. Né Qwen né il simbolico producono `conflict`. Conseguenze dimostrate:
- un singolo falso positivo di relazione su una frase con un valore diverso basta a trasformare una contradiction
  corretta in `conflict`. Con un verificatore di relazione che accetta tutto, il caso 2 dei test GPU ("7 out of 10
  tasks required browser interaction") dà `conflict` invece di `contradiction` **[eseguito: P11]**;
- aumentando `top_k` cresce la probabilità meccanica di `conflict`;
- l'evidenza primaria del conflict è quella con il rango migliore tra le decisive (`pipeline.py:312-328`).

---

## 3. Regole costruite su esempi specifici (rischio di overfitting)

Il fatto che una regola *sia* sovradattata non è dimostrabile senza la storia degli esperimenti. Qui si segnala ciò
che nel codice ha la forma di una regola tarata su pochi casi.

| # | Dove | Cosa | Perché è un rischio |
|---|---|---|---|
| 3.1 | `parsing.py:19-39` (duplicato in `symbolic_hardened.py:19-39`) | 8 frasi negative e 7 positive scritte a mano: `"successfully selected"`, `"fully available"`, `"was usable"`… | vocabolario chiuso che rispecchia il dominio sintetico (kernel/percorsi CUDA "usable"); qualsiasi altra formulazione → nessuna ancora o polarità sbagliata |
| 3.2 | `parsing.py:93-233` | solo 5 tipi d'ancora: punteggio X/Y, intervallo `Nk to Mk`, **KiB** (non KB/MB/GiB), `N tokens`, polarità | unità e formati coincidono con quelli dei casi sintetici (es. "72 KiB per shard") |
| 3.3 | `parsing.py:4-16`, regex `95-97` | numeri in lettere solo da zero a ten | "eleven out of twenty" non è un punteggio |
| 3.4 | `parsing.py:93-279` | ordine di priorità fisso score > k_range > KiB > token > polarità; per i token si prende l'**ultima** occorrenza (213-215), per gli altri la prima | scelta arbitraria non documentata; con più quantità nel claim se ne verifica una sola **[eseguito: P5, P9]** |
| 3.5 | `qwen_relation.py:1363-1380` | regola di rescue | regola che scavalca il giudizio soft; secondo CLAUDE.md vale 7 casi su 45 sull'holdout Exp13 (non verificabile qui). È la candidata più ovvia a un adattamento ai dati di sviluppo |
| 3.6 | `qwen_relation.py:47-68` | esempi nel prompt B: "benchmark score vs numero di domande", "kernel usable vs esiste" | coincidono con i casi dei test e del dominio sintetico (rischio di designer leakage nel prompt) |
| 3.7 | `qwen_relation.py:213-219` | "same hardware family is not enough", "same benchmark domain is not enough" | clausole scritte per tipi di errore specifici del dominio |
| 3.8 | `pipeline.py:56` | `top_k=3` di default | nessuna giustificazione nel codice; i test usano sempre esattamente 3 evidenze |
| 3.9 | `qwen_relation.py:703`, `897`, `1112`; `283` | `max_new_tokens` 120/220, `max_attempts=3` | parametri operativi, rischio basso |

Nota positiva (dimostrata): nessuna soglia numerica sul CrossEncoder (`ranker.py:13-14`) e decodifica greedy
(`qwen_relation.py:472`), che rende i passi LLM deterministici a parità di pesi, librerie e hardware.

---

## 4. Percorsi assoluti, dati personali, dipendenze dalla macchina

**Percorsi assoluti / dati personali nel codice versionato: nessuno trovato.** La ricerca di `C:\`, `/home/`,
`/Users/`, nome utente, email, `token=`, `api_key`, `HF_TOKEN` nei file tracciati restituisce solo `CLAUDE.md` e la
regola di esclusione di `.env` (`.gitignore:3`, `.claude/settings.json:1`).

**Dipendenze dalla macchina e dall'ambiente (dimostrate):**
1. **CUDA obbligatoria e GPU 0 fissa**: `qwen_relation.py:283`, `286-291`; 4 bit NF4 con compute bf16
   (`324-335`), che richiede una GPU con supporto bf16 e `bitsandbytes` funzionante.
2. **Soglia VRAM 5,6 GiB nei test** (`test_rag_verifier_topk.py:47`, `test_rag_verifier_v1.py:47`), tarata sulla GPU
   da 8 GB. I messaggi d'errore presuppongono Jupyter ("Restart kernel", `%run …`, `test_rag_verifier_topk.py:49-53`).
3. **Modelli scaricati da Hugging Face senza `revision`**: `Qwen/Qwen2.5-7B-Instruct` (`qwen_relation.py:274-276`,
   `338-364`) e `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (`ranker.py:18-21`). Se l'upstream cambia, cambiano i
   risultati, ed è un rischio diretto per la riproducibilità.
4. **`requirements_snapshot.txt`** è un `pip freeze` della macchina: `torch==2.14.0+cu130` (wheel CUDA 13
   specifica), include Jupyter/ipykernel e **non include `pytest`**. Non c'è `pyproject.toml` né `setup.py`: il
   pacchetto non è installabile e i test dipendono da `pythonpath = .` (`pytest.ini:2`).
5. **Il venv del progetto è incompleto** (fuori da git, ma conta per l'esecuzione): `.venv\Lib\site-packages`
   contiene solo una parte dello snapshot (da `mpmath` in poi in ordine alfabetico: mancano `torch`, `transformers`,
   `sentence-transformers`, `numpy`, `pytest`…). `.venv\pyvenv.cfg` mostra che il venv è stato creato dall'interprete
   di un altro progetto (`health-agent\.venv`), con Python 3.14.4.
6. **Import pesante**: `import rag_verifier` importa sempre torch, transformers e sentence-transformers
   (`__init__.py:20-26`), anche per usare solo `parsing`/`symbolic`. Oggi nel venv fallisce con `ModuleNotFoundError`
   (da lettura + elenco dei pacchetti).

---

## 5. Copertura dei test e se passano

### 5.1 I test passano? — **Non dimostrato.** Motivi concreti:
1. Nel venv del progetto **non ci sono `pytest`, `torch`, `transformers` né `sentence-transformers`** (§4.5):
   `python -m pytest -q` fallirebbe subito con `No module named pytest`. Installare è vietato in questo audit.
2. **Nessun file definisce funzioni `test_*`.** Tutto il codice è a livello di modulo. Pytest lo eseguirebbe alla
   *collection*, poi riporterebbe "no tests ran" (exit code 5). Un fallimento comparirebbe come errore di
   collection, non come test fallito.
3. **`python -m pytest -q` caricherebbe Qwen sulla GPU già durante la collection**, due volte in sequenza
   (`test_rag_verifier_topk.py:76-78`, poi `test_rag_verifier_v1.py:77-79`). Il comando indicato in CLAUDE.md quindi
   **non** è "un modello alla volta" in senso controllato. Per il solo nucleo deterministico servirebbe
   `python -m pytest -q tests/test_rag_verifier_core.py`, e anche quello importa torch tramite `__init__.py`.
4. **I test GPU non possono fallire sul verdetto**: `test_rag_verifier_topk.py` e `test_rag_verifier_v1.py`
   stampano PASS/FAIL ma non hanno `assert` (`topk:437-490`, `v1:361-414`).
5. **`test_rag_verifier_v1.py` va in crash proprio quando il caso 3 passa.** La riga 304-308 legge
   `result.metadata["relation_metadata"]`, ma l'aggregato `neutral` (`pipeline.py:737-782`) non ha quella chiave →
   `KeyError` **[eseguito: P10, la chiave è assente nell'aggregato neutral]**. Il file è scritto per l'interfaccia V1
   a evidenza singola.

Quanto a `test_rag_verifier_core.py`: da lettura, i suoi 7 casi sono coerenti con la logica di `symbolic.py`, ma
**non li ho eseguiti** (bloccato dai permessi). Serve il via di Orfeo, con un ambiente completo, per dire che passano.

### 5.2 Cosa è coperto (da lettura)
- `symbolic.symbolic_verdict`: rami `relation_abstain`, `symbolic_match`, `symbolic_mismatch` (`test_core:12-190`).
- `parsing.extract_anchor` / `comparable_values`: tipi KiB, score, k_range, polarità (solo claim negativo), token.
- `parsing.mask_anchor`: un solo caso (KiB, `test_core:303-335`).
- Pipeline end-to-end: 4 casi (topk) + 3 casi (v1), tutti varianti delle stesse due frasi ("72 KiB per shard",
  "7 out of 10"), senza assert.

### 5.3 Cosa NON è coperto
| Parte | Riferimento |
|---|---|
| `symbolic_hardened.py` intero | — |
| `diagnostics.py` intero (incluso il ramo praticamente irraggiungibile `relation_rejected_unspecified`, `diagnostics.py:145`) | — |
| ramo `relation_match_but_no_value` e `unsupported_anchor_type` del simbolico | `symbolic.py:40-57`, `93-114` |
| pipeline senza ranker, evidenze vuote, validazione di `top_k`, `no_ranked_evidence` | `pipeline.py:59-70`, `225-244`, `821-878` |
| claim senza ancora attraverso la pipeline | `pipeline.py:103-118` |
| fallimento di `mask_anchor` (eccezione non gestita) | `parsing.py:303-309` |
| parsing/validazione JSON di Qwen e cicli di repair: sono metodi statici testabili **senza GPU** | `qwen_relation.py:500-646`, `765-839`, `973-1042` |
| logica D / rescue / E, isolabile con un `_generate` finto | `qwen_relation.py:1350-1380` |
| effetto del ranker sul verdetto (sempre n = k = 3 nei test) | `pipeline.py:880-887` |
| `CrossEncoderRanker` isolato, `models.to_dict` | `ranker.py`, `models.py` |

---

## 6. Limiti noti: confermati o smentiti

### 6.1 "Copre solo claim con ancore specifiche" — **Confermato.**
Senza ancora: `neutral` senza consultare Qwen (`pipeline.py:103-118`). Con ancora, conta solo il **primo** tipo per
priorità (§3.4) e il valore deve essere scritto in un formato riconosciuto dalla regex, altrimenti `neutral`
(`symbolic.py:93-114`) **[eseguito: P3, `72KB` → neutral]**.

### 6.2 "Solo inglese" — **Confermato, con una precisazione.**
Polarità, numeri in lettere, `out of`, `to`, `tokens` sono solo in inglese (`parsing.py:4-39`, `93-233`); i prompt di
Qwen sono in inglese. Però le ancore simboliche (`7/10`, `72 KiB`, `2k–5k`) sono indipendenti dalla lingua:
`"L'agente ha ottenuto 7/10."` produce un'ancora, mentre `"7 su 10"` e `"non era utilizzabile"` no
**[eseguito: P6]**. Il ranker è multilingue (`ranker.py:6-8`). Come si comporta Qwen su claim non inglesi non è
testato e **non è dimostrabile qui**.

### 6.3 "Inversione dei ruoli non rilevata" — **Né confermato né smentito dal codice.**
Il simbolico non ha nozione di ruoli: confronta solo valori (`symbolic.py:117`). Il claim mascherato conserva
soggetti e ruoli, quindi l'unica difesa possibile è il giudizio di Qwen su soggetto/attributo (decomposizione + soft).
Il rescue usa solo `same_subject` (`qwen_relation.py:1363-1373`): un'inversione con lo stesso soggetto superficiale
passerebbe se B vede uno slot. Non esiste un test di inversione dei ruoli; serve un esperimento.

### 6.4 Altri limiti trovati durante l'audit (dimostrati)
| Limite | Riferimento | Evidenza |
|---|---|---|
| **Polarità per sottostringa**: claim "was working" contro evidenza "was not working" → `entailment` (`"working"` è contenuto in `"not working"`) | `parsing.py:483-504`, `symbolic.py:117` | **[eseguito: P1]**; la versione hardened dà correttamente `contradiction` |
| **Basta che il valore compaia tra più valori**: evidenza con 5/10 e 7/10 → `entailment` per il claim 7/10 | `symbolic.py:117` | **[eseguito: P2]**; la versione hardened dà `neutral` (`ambiguous_multiple_values`) |
| **Mascheramento nel punto sbagliato**: "networking" contiene "working" → `"The net<ANCHOR> path succeeded."` | `parsing.py:261-276`, `292-300` | **[eseguito: P7]** |
| **Crash con spazi irregolari nell'ancora**: `extract_anchor` normalizza gli spazi, `mask_anchor` cerca nel testo originale → `ValueError` non gestito che interrompe `verify` | `parsing.py:84-86`, `292-309` | **[eseguito: P8]** |
| **Date e frazioni lette come punteggi**: "on 3/4 … scored 7 out of 10" → ancora `(3, 4)` | `parsing.py:93-125` | **[eseguito: P5]** |
| **Negazioni parziali**: "not fully available" → `positive` | `parsing.py:19-39` | **[eseguito: P4]** |

---

## Cosa è dimostrato e cosa no (sintesi per i risultati del progetto)

- **Dimostrato dal codice**: la struttura descritta in §2, il punto in cui nasce `conflict`, le regole elencate in §3
  e i difetti in §6.4.
- **Non dimostrabile in questo repository**: i risultati di holdout citati in CLAUDE.md (Exp11, Exp13, Exp14C,
  "strict" 35/45). Il repository non contiene dati (`data/` è in `.gitignore:6`), risultati, script degli
  esperimenti, la configurazione congelata o un suo hash. Non c'è nemmeno modo di stabilire se il codice attuale
  coincide con l'architettura valutata sugli holdout (§1.2 punto 9). Per questo l'audit non riporta e non valuta
  alcun numero di accuratezza.
- **Non verificato**: che i test passino (§5.1).

# Preregistrazione — valutazione di rag_verifier v0.2.0 (BOZZA)

> **Nota del 2026-12-26 (aggiunta dopo la valutazione).** La valutazione è conclusa: gli emendamenti datati e i risultati
> sono in fondo al documento. Il testo che segue, compreso lo "Stato", è quello originale e non è stato modificato.

Stato: **bozza da approvare**. Diventa vincolante quando Orfeo la approva e viene committata; da quel momento ogni
modifica è un emendamento datato in fondo al documento, con il motivo, e va fatta **prima** di generare l'insieme
holdout. Nessun dato di questo insieme esiste ancora.

## 1. Obiettivo

Stimare, su un insieme nuovo e mai visto, costruito da documenti reali pubblici:

1. l'accuratezza della pipeline v0.2.0 (tag `v0.2.0`, revision dei modelli in `rag_verifier/config.py`) sui claim
   **nel suo ambito**, cioè con una delle quattro ancore numeriche (punteggio X/Y, intervallo k, KiB, token). La
   polarità è trattata a parte (§4.2);
2. il contributo di ciascun componente (ranker, filtro di relazione Qwen, confronto simbolico) con un'ablazione;
3. il comportamento sui claim **fuori ambito**, sui claim **parafrasati** e sulla **polarità**, riportato a parte e mai
   sommato al punto 1.

Non è un obiettivo confrontare questi numeri con i risultati storici di v0.1: insiemi, codice e costruzione sono diversi.

## 2. Development, holdout vero, post-holdout

| Categoria | Cosa contiene | Uso consentito |
|---|---|---|
| **Development** | tutto ciò che esiste oggi (insiemi sintetici storici, fixture dei test, `A_V2`, replay), più il **pilota di fattibilità** (§4.4), generato con lo stesso generatore da documenti **diversi** da quelli dell'holdout | debug del generatore e degli script, scrittura dei prompt di Qwen diretto e del parafrasatore, stima della resa; nessun numero riportato come risultato |
| **Holdout vero** | l'insieme nuovo descritto in §4, generato **dopo** il congelamento (§7) | una sola esecuzione per braccio; nessuna modifica a codice, prompt, soglie o generatore dopo averlo visto |
| **Post-holdout** | qualsiasi analisi fatta dopo aver visto i risultati dell'holdout | solo descrittiva; ogni modifica che ne deriva produce una nuova versione, che richiede un nuovo holdout |

**Regola procedurale.**
- L'holdout viene generato da Orfeo nella cartella `data/`, ed è Orfeo a eseguire le braccia e l'analisi.
- Claude scrive e testa generatore e script solo su dati di development, non legge `data/` e riceve solo aggregati:
  conteggi, metriche, intervalli, numero di casi discordanti.
- Nessuno guarda claim, evidenze o etichette dell'holdout prima delle esecuzioni, tranne il controllo a campione di
  Orfeo in §7.3, che avviene **prima** di eseguire qualsiasi braccio.

## 3. Ipotesi

Tutte bilaterali: i risultati storici di v0.1 non giustificano una direzione attesa.

- **H1 (primaria, confermativa).** Sui claim nell'ambito, l'accuratezza a 4 etichette della pipeline (A1) differisce
  da quella di Qwen diretto (A2).
- **H2 (secondaria).** Il filtro di relazione cambia l'accuratezza: A1 contro A3.
- **H3 (secondaria).** La selezione del ranker cambia l'accuratezza in assenza del filtro: A3 contro A4.
- **H4 (descrittiva).** Tasso di verdetti decisivi sbagliati: tra i claim con etichetta `neutral` (denominatore), la
  quota classificata `entailment`, `contradiction` o `conflict`, per A1 e A2.
  - È dichiarata descrittiva per bassa potenza: i claim neutral sono circa il 30% dell'insieme.
  - Si riportano tassi, intervalli di Wilson e casi discordanti, senza test confermativo.

Un risultato non significativo **non** sarà presentato come equivalenza.

## 4. Struttura del nuovo insieme

### 4.1 Documenti sorgente

- **Tipi**: release notes, documentazione tecnica e model card, in inglese.
- **Licenza permissiva verificata per ogni file** (es. MIT, Apache-2.0, BSD, CC BY); se manca o non è chiara, il file è
  escluso.
- **Data**: pubblicati dal 2025-01-01 in poi.
- **Varietà**: almeno 3 organizzazioni diverse e almeno 20 documenti.
- **Esclusi**: dataset di terzi (RefNLI, AmbiFC, VitaminC e simili), documenti usati in development o nel pilota,
  qualsiasi materiale del C1.
- **La lista concreta la fissa Orfeo prima di vedere i claim.** Per ogni documento si salvano URL, data di accesso,
  licenza e SHA-256 del testo.

### 4.2 Unità e strati

Unità di analisi: il claim, con un pool fisso di **5 evidenze** (così il ranker con `top_k=3` deve davvero scegliere).
Al massimo **15 claim per documento**, contando tutti gli strati.

**Strati nell'ambito**, che concorrono a n e al test primario. Le ancore sono solo quelle numeriche: punteggio,
intervallo k, KiB, token.

| Strato | Costruzione | Etichetta |
|---|---|---|
| Entailment | claim = frase sorgente E (valore invariato); E nel pool | `entailment` |
| Contradiction | claim = E con il valore dell'ancora cambiato da un operatore controllato (§8); E nel pool | `contradiction` |
| Neutral, soggetto sbagliato | claim = E con il soggetto sostituito da un altro soggetto dello stesso documento; nel pool nessuna frase su quel soggetto con un valore dello stesso tipo | `neutral` |
| Neutral, slot assente | claim = E; E **rimossa** dal pool, restano frasi sullo stesso argomento senza il valore | `neutral` |
| Conflict | claim = E; nel pool E e una copia E′ con valore diverso (evidenza **sintetica** inserita) | `conflict` |

Il resto del pool: distrattori dello stesso documento, scelti con il seed, preferendo frasi con un valore dello stesso
tipo ma un soggetto diverso (negativi difficili).

**Strati separati**, che **non** entrano in n né nel test primario e sono analizzati ciascuno a parte:

| Strato | Costruzione | Dimensione |
|---|---|---|
| **Fuori ambito** | frasi con quantità non coperte dalle ancore (percentuali, MB/GB, date, latenze in ms, nomi), stesse costruzioni | ≥ 50 |
| **Parafrasato** | claim degli strati nell'ambito riscritti da **Mistral-7B-Instruct-v0.3**, un modello diverso da Qwen, con etichetta ereditata | ≥ 50 |
| **Polarità (sintetico)** | frasi di stato reali, con la polarità invertita da coppie di frasi derivate dalla stessa lista del codice; l'insieme è quindi circolare per costruzione | tutte quelle prodotte, riportate con la loro numerosità |

**Strato parafrasato:**
- la revision del modello e il prompt si fissano al congelamento; decodifica greedy;
- **controllo automatico**: il valore dell'ancora, letto dal rilevatore del generatore, deve restare identico; se cambia
  o sparisce, il claim viene escluso e il motivo registrato;
- **controllo manuale di Orfeo su 20 claim** estratti con il seed, per verificare che il senso non sia cambiato.

### 4.3 Dimensione

- **Nell'ambito**: n si decide al congelamento in base alla resa del pilota (§4.4): **300 se possibile, altrimenti
  150**. Gli strati sono bilanciati per etichetta (con n = 300, indicativamente 70 entailment, 70 contradiction,
  50 + 50 neutral, 60 conflict; con n = 150 la metà).
- Con il massimo di 15 claim per documento, n = 300 richiede più di 20 documenti nella lista, dato che i claim degli
  strati separati occupano parte dei 15.
- Per tipo di ancora si riportano i conteggi reali. Se un tipo ha meno di 10 claim, i suoi risultati sono solo
  descrittivi. Anche la scarsità è un risultato, perché misura la copertura.
- **Cosa permettono 150 e 300** (calcolo, non stima):
  - intervallo al 95% su un'accuratezza intorno all'80%: circa ±6,4 punti con n = 150, ±4,5 con n = 300;
  - McNemar esatto bilaterale: con 22 casi discordanti serve uno sbilanciamento di almeno 17 a 5 per p < 0,05.

### 4.4 Pilota di fattibilità (development)

- Si esegue sui documenti del pilota, scelti con gli stessi criteri di §4.1 ma **diversi** da quelli dell'holdout.
- Si contano le **frasi candidate per tipo di ancora** (punteggio, intervallo k, KiB, token, polarità, fuori ambito) e
  la resa per documento dopo i controlli automatici.
- Dalla resa media si stima n_proiettato = resa per documento × documenti nella lista dell'holdout, tenendo conto del
  massimo di 15 claim per documento.
- **Regola decisa ora**:
  1. se n_proiettato ≥ 300 → n = 300;
  2. se 150 ≤ n_proiettato < 300 → n = 150;
  3. se n_proiettato < 150 → Orfeo può estendere **una volta** la lista dei documenti, con gli stessi criteri e prima di
     vedere i claim, poi si ricalcola. Se resta sotto 150, l'holdout non si costruisce e si riporta che le quattro
     ancore numeriche sono troppo rare nelle fonti scelte. Anche questo è un risultato.
- I conteggi del pilota si riportano come development, insieme alla decisione presa.

## 5. Braccia dell'ablazione

Tutte sugli stessi claim e sugli stessi pool, con le revision dei modelli in `config.py` e decodifica greedy.

| Braccio | Ranker | Filtro di relazione | Confronto simbolico | Note |
|---|---|---|---|---|
| **A1 pipeline** | CrossEncoder, top-3 | Qwen (`QwenRelationVerifier`) | sì | v0.2.0 così com'è |
| **A2 Qwen diretto** | CrossEncoder, top-3 | — | — | Qwen2.5-7B riceve claim e le 3 evidenze e risponde con una delle 4 etichette; prompt nuovo, scritto e provato solo sul pilota, congelato in §7 |
| **A3 senza filtro Qwen (ranker + simbolico)** | CrossEncoder, top-3 | nessuno (`relation_match` sempre vero) | sì | misura cosa fa la selezione del ranker senza Qwen |
| **A4 solo simbolico** | nessuno (tutte e 5 le evidenze) | nessuno | sì | misura il confronto simbolico da solo |

**Output di Qwen diretto.**
- Una sola generazione per claim, senza tentativi ripetuti.
- L'etichetta si estrae con una regola fissata al congelamento: un oggetto JSON con una delle 4 etichette, oppure
  l'etichetta come parola isolata.
- Ogni output **non interpretabile** conta come **errore** e il loro numero viene riportato.

Riferimenti senza test statistico: classe maggioritaria e "sempre neutral".

## 6. Metriche e test statistici

- **Primaria**: accuratezza a **4 etichette** sui claim nell'ambito; confronto A1 contro A2 con **McNemar esatto
  appaiato**, bilaterale, α = 0,05. È l'unico test confermativo, per un'ipotesi di superiorità bilaterale; nessun test
  di non inferiorità.
- **Secondarie** (H2, H3): McNemar esatto appaiato, con correzione di Holm sulle due.
- **H4**: descrittiva (§3).
- **Intervalli di confidenza**:
  - Wilson al 95% per ogni accuratezza e per i tassi di H4;
  - per le differenze appaiate, bootstrap a cluster per documento (10 000 ricampionamenti, seed fissato), come
    controllo di sensibilità sulla dipendenza tra claim dello stesso documento.
- **3 etichette (solo descrittiva)**: la stessa analisi con `conflict` accorpato a `contradiction`.
- **Descrittive**: matrice di confusione, precisione/recall per classe, macro-F1, risultati per strato, per operatore e
  per tipo di ancora.
- **Strati separati**, ciascuno descrittivo:
  - fuori ambito: copertura, cioè la quota di `neutral` della pipeline, attesa vicino al 100% per costruzione; etichette
    di Qwen diretto;
  - parafrasato: accuratezza per braccio, confrontata descrittivamente con gli stessi claim non parafrasati;
  - polarità: accuratezza per braccio, con la nota sulla circolarità.
- Ogni braccio viene riportato con tutte le metriche, qualunque sia il risultato.

## 7. Criteri decisi in anticipo

### 7.1 Cosa si congela prima di generare l'holdout

Commit e tag dedicati che contengono:
- il codice del pacchetto (`v0.2.0`, oppure una `v0.2.x` se servono correzioni trovate sul pilota);
- il generatore (§8) e gli script di esecuzione e analisi;
- il prompt di Qwen diretto e la regola di estrazione dell'etichetta;
- il prompt del parafrasatore e la revision di Mistral-7B-Instruct-v0.3;
- la lista dei documenti (fissata da Orfeo), il seed, n (§4.4) e gli strati;
- questo documento.

All'atto della generazione si salvano lo SHA-256 dei file dell'holdout e il manifest (§8).

### 7.2 Regole di decisione

- "La pipeline è migliore di Qwen diretto" **solo se** il McNemar primario dà p < 0,05 e la differenza è a favore di A1.
  Simmetricamente per il contrario.
- Altrimenti il risultato è "**differenza non dimostrata**", riportato con intervallo di confidenza e numero di casi
  discordanti.

### 7.3 Controllo di qualità ed esclusioni

- Esclusioni **solo** per controlli automatici definiti prima:
  - frase non trovata;
  - operatore non applicabile;
  - valore perturbato uguale all'originale;
  - pool con meno di 5 evidenze;
  - per lo strato parafrasato, valore dell'ancora cambiato.
- **Controllo a campione stratificato da parte di Orfeo**, prima di eseguire qualsiasi braccio:
  - almeno 5 claim per ogni combinazione di strato e operatore, estratti con il seed, più i 20 claim parafrasati di
    §4.2;
  - si verifica che l'etichetta di costruzione sia corretta.
- Se più del 10% del campione è sbagliato:
  - si corregge il generatore e si rigenera **una sola volta**, con un seed nuovo (nessun braccio è stato ancora
    eseguito);
  - se anche dopo la rigenerazione il campione supera il 10% di errori, l'holdout non si esegue e si riporta il motivo.
- Il numero di errori trovati va comunque riportato.
- Dopo la prima esecuzione nessuna esclusione aggiuntiva, nessuna rigenerazione, nessuna modifica.

### 7.4 Esecuzione

- Esecuzione e analisi le fa Orfeo (§2).
- Un'esecuzione per braccio, un modello alla volta sulla GPU (Qwen, Mistral e CrossEncoder mai insieme), mai in
  contemporanea con i run del C1.
- Si registrano ambiente (versioni da `requirements_snapshot`), revision e tempi.

## 8. Generatore di perturbazioni riproducibile

- **Input**: la lista congelata dei documenti (testo salvato, SHA-256 verificato), il seed e la configurazione degli
  strati.
- **Indipendenza dal codice valutato**: frasi candidate e tipo di quantità si riconoscono con un rilevatore proprio del
  generatore, **non** con `parsing.py`; altrimenti l'insieme conterrebbe solo i formati che la pipeline già riconosce.
  L'unica eccezione dichiarata è lo strato di polarità, separato proprio per questo (§4.2).
- **Operatori** (con `random.Random(seed)`, mai con la casualità globale):
  - punteggio X/Y: cambia X restando in [0, Y], diverso dall'originale;
  - intervallo k: sposta uno o entrambi gli estremi di un passo scelto da un insieme fisso;
  - KiB e token: moltiplica per un fattore da un insieme fisso (es. ×0,5, ×2, ×1,5), arrotondando al formato originale;
  - polarità (solo strato separato): scambia la frase positiva con una negativa della coppia, e viceversa;
  - soggetto sbagliato: sostituisce il sintagma soggetto con un altro dello stesso documento (il caso più fragile: lo
    copre il controllo a campione);
  - conflict: inserisce nel pool la copia E′ prodotta dall'operatore di contradiction;
  - parafrasi: Mistral-7B-Instruct-v0.3 con prompt e revision fissati, decodifica greedy, poi il controllo automatico
    sul valore dell'ancora.
- **Massimo 15 claim per documento**, applicato con il seed.
- **Output**:
  - JSONL con `id`, `doc_id`, `strato`, `tipo_ancora`, `operatore`, `etichetta`, `claim`, il pool già mescolato con il
    seed e la posizione della frase sorgente;
  - un manifest con seed, hash git del generatore, hash dei documenti, revision dei modelli usati e SHA-256 dei file
    prodotti.
- **Riproducibilità verificata da un test**: stesso seed e stessi documenti producono file identici byte per byte;
  seed diversi producono file diversi. Il test usa solo documenti di development. Il passo di parafrasi è
  deterministico solo a parità di modello, revision e hardware, e questo va dichiarato.

## 9. Limiti noti di questo disegno

- **Artefatti di costruzione**: negli strati nell'ambito claim ed evidenza differiscono spesso per un solo valore, e
  questo può favorire la pipeline. Lo strato parafrasato serve a misurarlo in parte, ma è analizzato a parte e le sue
  etichette sono meno certe.
- **Nessun annotatore**: le etichette vengono dalla costruzione, il controllo umano è a campione e lo fa la stessa
  persona che ha progettato il sistema.
- **Evidenza sintetica nel conflict**: E′ è generata, non reale.
- **Polarità circolare**: per questo è uno strato separato e fuori da n.
- **Solo inglese**, come il sistema.
- **Dipendenza tra claim dello stesso documento**: limitata dal massimo di 15 claim per documento e gestita con il
  bootstrap a cluster, non eliminata.
- **H4 a bassa potenza**: solo descrittiva.

## 10. Decisioni prese (Orfeo, 2026-10-20)

1. A3 resta com'è, rinominata "A3 senza filtro Qwen (ranker + simbolico)".
2. Fonti: release notes, documentazione e model card con licenza permissiva verificata per file, dal 2025-01, almeno 3
   organizzazioni, almeno 20 documenti, massimo 15 claim per documento; la lista concreta la fissa Orfeo prima di
   vedere i claim.
3. n deciso al congelamento in base alla resa del pilota: 300 se possibile, altrimenti 150 (regola in §4.4).
4. Superiorità bilaterale, niente non inferiorità.
5. Strato parafrasato sì, ≥ 50 claim, analizzato a parte, parafrasatore Mistral-7B-Instruct-v0.3, controllo
   automatico del valore dell'ancora e controllo manuale su 20.
6. Si riportano 4 etichette (primaria) e 3 etichette (solo descrittiva).

Aggiunte: pilota di fattibilità con regola sulla resa (§4.4); polarità come strato sintetico separato (§4.2); controllo
a campione stratificato con al massimo una rigenerazione (§7.3); H4 descrittiva con denominatore = claim neutral (§3);
output non interpretabili di Qwen diretto contati come errore (§5); regola procedurale su `data/` (§2).

**Da fissare al congelamento**: lista dei documenti, prompt di Qwen diretto, prompt e revision del parafrasatore, seed.

## Emendamenti

### Emendamento 1 — 2026-10-21, prima di qualsiasi holdout

- **Cosa cambia**: il rilevatore del generatore (`evalgen/detector.py`), e con lui l'operatore di scala
  (`evalgen/operators.py`), riconosce nei conteggi di token anche i suffissi di grandezza **B** (10⁹) e **T** (10¹²),
  oltre a K e M già presenti: per esempio "50B tokens", "3.9T tokens", "5T tokens". Convenzione invariata:
  K = 1.000.
- **Perché**: il pilota di fattibilità (§4.4) sui documenti di development in `dev_docs/` (9 documenti, circa 6.500
  frasi) mostrava quantità di token con suffisso B o T non riconosciute. Una diagnosi riga per riga ha trovato 19
  quantità con suffisso su 10 righe: 6 righe perse dal rilevatore, 2 righe di tabella markdown, 2 già candidate.
- **Quando e su quali dati**: modifica fatta e verificata solo su dati di development, **prima** di generare o vedere
  qualsiasi holdout. La lista dei documenti dell'holdout non è stata letta.
- **Cosa non cambia**: ipotesi, strati, quote, regole di decisione, analisi e soglie. Le righe di tabella markdown
  restano escluse dalla divisione in frasi: contengono più quantità per riga e non sono frasi con soggetto.
- **Effetto atteso**: piccolo. Le nuove candidate sono poche e in parte frammenti senza soggetto ("50B tokens"),
  che il controllo a campione (§7.3) dovrà valutare.
- **Commit**: c5fb719.

### Emendamento 2 — 2026-10-21, prima di scaricare altri documenti

Questo emendamento è committato **prima** di scaricare qualsiasi documento nuovo, sia per l'holdout sia per il pilota.

1. **Motivo.** Dopo l'emendamento 1, il pilota di fattibilità (§4.4) sui documenti di development in `dev_docs/` dà
   una resa di **2,7 claim per documento sulle model card** (3 documenti: 2, 3, 3) e di **0,3 sulle note di rilascio**
   (6 documenti: 1, 0, 1, 0, 0, 0). Con le fonti miste di §4.1 n_proiettato resta molto sotto 150.
2. **Fonte dell'holdout.** Sostituisce i tipi di documento di §4.1. Solo **model card di Hugging Face** (il README del
   repository del modello) che rispettano tutte le condizioni seguenti, verificate sui metadati del repository:
   - licenza dichiarata `apache-2.0` oppure `mit`;
   - repository creato dal 2025-01-01 in poi;
   - **escluse le versioni quantizzate**: repository con metadati o nome che indicano una quantizzazione (GGUF, AWQ,
     GPTQ, bitsandbytes/bnb, EXL2, MLX, "4bit", "8bit") oppure dichiarati come quantizzazione di un altro modello;
   - **esclusa la famiglia Qwen**: repository dell'autore `Qwen` e repository il cui modello di base (`base_model` nei
     metadati) è un modello Qwen. Qwen è il modello valutato, quindi i testi sui modelli Qwen sono esclusi.

   Restano validi gli altri criteri di §4.1 (almeno 3 organizzazioni, almeno 20 documenti, verifica della licenza file
   per file, SHA-256 salvato) e il massimo di 15 claim per documento (§4.2).
3. **Selezione per regola, nessuna scelta a mano.**
   - **Elenco fisso di 10 autori dell'holdout** (organizzazioni Hugging Face): `mistralai`, `openai`, `zai-org`,
     `microsoft`, `allenai`, `baidu`, `MiniMaxAI`, `internlm`, `XiaomiMiMo`, `ByteDance-Seed`.
   - Per ogni autore, fra i modelli che rispettano il punto 2, si prendono **al massimo 6 modelli in ordine di numero
     di download** (in caso di parità, ordine alfabetico dell'id del repository).
   - **Esclusi i modelli già presenti in `dev_docs/`** (oggi `allenai/OLMo-2-0425-1B`, `allenai/OLMo-2-0325-32B`,
     `microsoft/Phi-4-mini-instruct`): si passa al modello successivo nello stesso ordine.
   - L'elenco dei candidati con i conteggi dei download e la data della loro lettura viene salvato una volta sola,
     prima di scaricare i testi, perché i conteggi cambiano nel tempo. Per ogni model card si registra il commit del
     repository letto. La lista concreta dei modelli usati viene salvata nel manifest al momento della generazione.
   - Nessuna sostituzione a mano. Se un modello non si può scaricare, lo si registra come escluso con il motivo e si
     passa al successivo nello stesso ordine.
4. **Pilota di sviluppo.** Si ripete con autori **diversi** da quelli dell'holdout: `ibm-granite`, `HuggingFaceTB`,
   `deepseek-ai`, al massimo 4 modelli ciascuno, con le stesse condizioni e la stessa regola dei punti 2 e 3. I
   documenti attuali di `dev_docs/` restano development e non entrano nell'holdout.
5. **Numero di documenti dell'holdout di partenza: 60**, il massimo raggiungibile con 10 autori e al massimo 6 modelli
   ciascuno. È il valore da passare al pilota (`--holdout-documents 60`). Se alcuni autori hanno meno di 6 modelli
   idonei, il numero reale di documenti sarà minore e verrà registrato nel manifest.
6. **Limiti dichiarati.**
   - L'insieme sarà **dominato dai conteggi di token**: punteggi e KiB sono quasi assenti nelle model card, e
     l'intervallo k non compare. I risultati per tipo di ancora saranno in gran parte solo descrittivi (§4.3).
   - I risultati varranno **solo per questo tipo di documento** (model card di Hugging Face in inglese) e non per testi
     tecnici in generale.
   - La resa di 2,7 per documento è stimata su 3 model card, due della stessa famiglia (OLMo-2): è una stima fragile,
     e la decisione su n la prende il nuovo pilota del punto 4, non questo numero.
   - **Sovrapposizione di autori tra development e holdout**: `allenai` e `microsoft` hanno model card in `dev_docs/`
     e sono anche nell'elenco dell'holdout. Le model card dello stesso autore seguono spesso lo stesso modello di
     testo, e alcune scelte di development (i suffissi B e T dell'emendamento 1) sono nate proprio dalle model card
     OLMo-2 di `allenai`: le model card di questi due autori nell'holdout possono quindi somigliare a testi già visti
     durante lo sviluppo. I risultati vanno riportati anche per autore, per rendere visibile questo effetto.
7. **Estensione unica.** Questo emendamento **consuma l'estensione concessa una sola volta** dalla regola del §4.4
   (passo 3). Se il nuovo pilota darà n_proiettato < 150, l'holdout non si costruisce e si riporta che le ancore
   numeriche sono troppo rare anche nelle model card. Il pilota si lancia quindi con `--extension-used`.

### Emendamento 3 — 2026-10-21 — DEVIAZIONE dalla regola del §4.4

**Questo emendamento è una deviazione dichiarata dalla preregistrazione, non un emendamento previsto da essa.** La
regola del §4.4 (passo 3), dopo l'estensione consumata dall'emendamento 2, prescrive di non costruire l'holdout. Qui si
decide di costruirlo comunque, con uno stato dell'analisi diverso. La decisione è presa **dopo** aver visto il
risultato del pilota (dati di development) e **prima** di qualsiasi generazione dell'holdout: nessun claim, evidenza o
etichetta dell'holdout è stato visto. È committato prima di qualsiasi generazione.

1. **Risultato primario: il pilota.** Il risultato del pilota di fattibilità si riporta come risultato primario dello
   studio, non come passo preliminare.
   - Configurazione: `tools/pilot_feasibility.py dev_docs --holdout-documents 60 --extension-used
     --exclude-organizations vllm-project huggingface` (commit 86a7035).
   - Documenti nel calcolo: 15 model card (`allenai` 2, `microsoft` 1, `ibm-granite` 4, `HuggingFaceTB` 4,
     `deepseek-ai` 4), circa 980 frasi.
   - Copertura per tipo di ancora: **20 frasi candidate nell'ambito su circa 980**. Di queste, 16 sono conteggi di
     token e 4 punteggi; KiB, intervallo k e polarità sono a 0. Fuori ambito: 20 (9 percentuali, 7 date,
     4 dimensioni). Scartate per più quantità nella stessa frase: 7.
   - Resa dopo i controlli automatici: 1,33 claim per documento in media (9 documenti su 15 danno 0, il massimo è
     6). n_proiettato = 80 per 60 documenti di holdout. Escludendo anche `allenai` e `microsoft`, autori
     dell'holdout: 12 documenti, resa 1,00, n_proiettato 60.
2. **L'holdout si costruisce comunque**, con le fonti e la selezione dell'emendamento 2 (10 autori, al massimo 6
   model card ciascuno, fino a 60 documenti), e con **il n che la resa permette**, stimato tra 60 e 80 claim
   nell'ambito.
   - Regola operativa: il generatore si lancia con le quote del §4.3 per n = 150 come tetto. Si accetta la quota
     mancante (`SHORTFALL`) e si riportano i conteggi ottenuti per strato, senza rigenerare per avvicinarsi a un
     numero.
   - Il controllo a campione (§7.3) resta invariato, compresa la regola di al massimo una rigenerazione.
3. **Lo stato dell'analisi diventa DESCRITTIVO.**
   - Nessuna ipotesi confermativa e nessuna formulazione del tipo "A è migliore di B".
   - Si riportano: accuratezza di ogni braccio con intervallo di Wilson al 95%, matrice di confusione, risultati per
     autore e per tipo di ancora, numero di casi discordanti per coppia di braccia.
   - Il McNemar esatto appaiato si riporta solo come descrizione, senza soglia di significatività e senza correzione
     per confronti multipli.
   - Le regole di decisione del §7.2 e la gerarchia primaria/secondarie del §6 non si applicano più.
4. **H1–H4 (§3) declassate a domande esplorative.** Restano come domande a cui l'analisi descrittiva risponde in parte,
   non come ipotesi da confermare o respingere.
5. **Limiti.**
   - **n ridotto** (60–80 claim nell'ambito attesi, cioè circa 12–16 per strato): intervalli di confidenza ampi.
     Con n = 80 e un'accuratezza osservata dell'80%, l'intervallo di Wilson al 95% va da circa 70% a 87%.
   - **Resa concentrata in pochi documenti**: nel pilota 9 documenti su 15 non danno claim e uno ne dà 6. I claim
     dell'holdout verranno probabilmente da pochi documenti e pochi autori, quindi non sono indipendenti.
   - **Solo token e punteggi**: KiB, intervallo k e polarità sono assenti o quasi; i risultati non dicono nulla sulle
     altre ancore.
   - **Sovrapposizione di autori** `allenai` e `microsoft` tra development e holdout (emendamento 2, punto 6).
   - **Deviazione decisa dopo aver visto il pilota**: anche se l'holdout non è stato visto, la scelta di procedere
     dipende da un risultato di development. Va riportata insieme ai risultati.
6. **Strato parafrasato** (deroga al minimo di 50 del §4.2). Le parafrasi si accettano quante se ne ottengono dopo il
   controllo automatico del valore dell'ancora, e il loro numero si riporta. Nessuna rigenerazione per raggiungere 50.
   Sotto 20 parafrasi accettate, lo strato si riporta solo come osservazione qualitativa, senza accuratezze.

Restano invariati: §2 (development, holdout vero, post-holdout), §5 (braccia), §7.1 (congelamento), §7.3 (controllo di
qualità), §7.4 (esecuzione), §8 (generatore), la regola procedurale su `data/` e i limiti già dichiarati.

### Emendamento 4 — 2026-10-21, prima del congelamento

Fissa il prompt e la regola di estrazione del braccio A2 (Qwen diretto), che il §5 rimandava al congelamento.

- **Prompt**: il testo `DIRECT_PROMPT` di `evalgen/direct_prompt.py` al commit 7715db7 (SHA-256 del testo:
  `35697eef71b6494bd6cdabd6a682c83d89cacff09db3e880ff5f574abfe8bfdd`). Il prompt contiene il claim e le prime tre
  evidenze nell'ordine del ranker (`build_prompt`).
- **Regola di estrazione** (`extract_label`), che **sostituisce** la descrizione del §5 ("un oggetto JSON con una delle
  4 etichette, oppure l'etichetta come parola isolata"): vale la **prima occorrenza di `LABEL:` seguita da
  un'etichetta valida** (`entailment`, `contradiction`, `conflict`, `neutral`), senza distinguere le maiuscole, con
  spazi facoltativi dopo i due punti e con l'etichetta come parola intera. In ogni altro caso l'output è
  **`unparseable`** e conta come **errore**.
- **Invariato**: una sola generazione per claim, senza tentativi ripetuti; il numero di output `unparseable` si
  riporta.

### Emendamento 5 — 2026-10-21 — marcatori di quantizzazione nella selezione dei documenti

**Cosa cambia.** Nella regola di selezione dell'emendamento 2, l'esclusione delle "versioni quantizzate" usa un elenco
più ampio di marcatori nel nome del repository. Ai marcatori già usati (gguf, awq, gptq, bitsandbytes, bnb, exl2, mlx,
4bit, 8bit, 4-bit, 8-bit) si aggiungono: fp8, fp4, nvfp4, int4, int8, w4a16, w8a8, onnx, quantized. Commit della
correzione di tools/fetch_model_cards.py: 16f3549.

**Perché.** Prima di scaricare qualsiasi testo ho controllato candidates.json (prima esecuzione di select, 2026-10-21,
08:41 UTC). Tra i modelli idonei comparivano due versioni convertite non riconosciute come quantizzate:
zai-org/GLM-5.2-FP8 e internlm/Intern-S2-Mobius-FP8. Lo strumento si ferma dopo 12 idonei per autore, quindi molte
altre varianti convertite (per esempio i repository ONNX di microsoft) non erano state valutate e sarebbero potute
entrare come riserve. Una versione convertita di un modello ha una model card quasi identica all'originale e
produrrebbe documenti non indipendenti, cosa che la regola voleva evitare.

**Cosa non cambia.** Elenco dei 10 autori, massimo 6 modelli per autore, 6 riserve, licenze apache-2.0 e mit,
creazione dal 2025-01-01, esclusione dei modelli di dev_docs e della famiglia Qwen, ordinamento per download con parità
alfabetica, restrizione alle model card. Nessun'altra parte della preregistrazione viene modificata.

**Stato al momento dell'emendamento.** Nessun testo di model card dell'holdout è stato scaricato e nessun claim è stato
generato o visto. Il file prodotto dalla prima esecuzione resta agli atti come candidates_v1_scartato.json e non viene
usato.

**Procedura.** Con i marcatori estesi si rilancia select dall'inizio, producendo un nuovo candidates.json che applica
la regola corretta nella sua interezza. I conteggi di download vengono letti di nuovo al momento del rilancio, qualche
ora dopo la prima lettura: la differenza è accettata e il file nuovo è l'unico valido. Come previsto dall'emendamento
2, i conteggi non vengono più riletti dopo questa esecuzione.

**Conseguenze attese.** Gli autori con modelli convertiti tra i candidati (zai-org, internlm) possono perdere uno o due
modelli rispetto alla prima esecuzione; il numero reale di documenti è registrato nel manifest e il generatore lavora
con quello (emendamento 3).

### Emendamento 6 — 2026-10-21 — allocazione delle frasi agli strati sotto carenza

**Cosa cambia.** Il generatore assegna ogni frase candidata allo strato con la quota **meno riempita in proporzione**
(posti rimasti / quota; a parità, ordine degli strati), non più allo strato con più posti rimasti in valore assoluto.
Se lo strato scelto non si costruisce, si passa al successivo come prima. Commit della correzione di
`evalgen/build.py`: c5ffa47.

**Perché.** Nel pilota su `dev_docs/` (seed 1, quote per n = 150, regime di carenza dell'emendamento 3) le 22 frasi
candidate nell'ambito andavano tutte a entailment, contradiction e conflict, le quote più grandi, e i due strati neutral
restavano a 0 senza essere mai tentati. `neutral_slot` era costruibile per tutte le 22 frasi. Le quote del §4.3 sono
bilanciate per etichetta, e sotto carenza la vecchia regola non le rispettava più.

**Effetto sul pilota** (solo development): nell'ambito 6 entailment, 5 contradiction, 5 conflict, 4 `neutral_slot`,
2 `neutral_subject`, invece di 9, 9, 4, 0, 0. `neutral_subject` resta scarso perché l'euristica del soggetto (§8) lo
trova in 2 frasi su 22; non viene modificata. Le esclusioni registrate passano da 63 a 86: contano i tentativi falliti
per strato, non frasi perse, e ora `neutral_subject` viene tentato più spesso.

**Quando e cosa non cambia.** Trovato e corretto su dati di development, prima di qualsiasi generazione dell'holdout.
Quote, strati, tetto per documento, controllo a campione e analisi sono invariati; con frasi abbondanti tutte le quote
si riempiono come prima.

### Emendamento 7 — 2026-10-21 — prova del prompt di Qwen diretto sul pilota

**Contesto.** Prova del prompt del braccio A2 sul pilota: seed 1, documenti di `dev_docs/`, 82 claim. **Il pilota è
development**: le percentuali che seguono non sono risultati dello studio, servono solo a documentare la scelta del
prompt.

**Prompt originale** (commit 7715db7, SHA-256 `35697eef71b6494bd6cdabd6a682c83d89cacff09db3e880ff5f574abfe8bfdd`):
0 output non interpretabili, ma l'etichetta conflict non è mai stata usata (0 su 18 claim conflict corretti).
Controllo: in 18 casi su 18 la frase sorgente e la sua copia con il valore diverso erano entrambe nel top-3 del
ranker, quindi non era un problema di ranking.

**Revisione 1/3** (commit a4ba5b2, SHA-256 `bb015864defacd7e8657cca3c27880cf5d2da4daf4526dc43c80a5e3bf7484e5`):
cambiano solo le definizioni delle etichette; formato della risposta e regola di estrazione sono invariati. Dopo la
revisione: conflict corretto in 12 claim su 18, conflict risposto anche su 1 claim non conflict, nessun output non
interpretabile.

**Revisioni usate: 1 di 3. Non ne seguiranno altre.**

**Prompt congelato**: quello del commit a4ba5b2. L'emendamento 4 resta valido per la regola di estrazione; per il
prompt, il commit a4ba5b2 e il suo SHA-256 sostituiscono il commit 7715db7 e l'hash `35697eef…` indicati lì.

### Emendamento 8 — 2026-10-21 — v0.2.1: conteggi di token con suffisso K/M/B/T

**Motivo.** Nel pilota `dev_runs/pilot_c5ffa47` (development: seed 1, `dev_docs/`, item rigenerati dopo
l'emendamento 6), A1 ha risposto `neutral` su 11 claim nell'ambito che non sono neutral (4 conflict, 3 contradiction,
4 entailment). In **10 casi su 11** l'astensione è dovuta al parser di `rag_verifier/parsing.py`, che non trova
nessuna ancora nel claim: 9 sono conteggi di token con suffisso (K 3, B 3, T 2, M 1) e 1 è un punteggio in una forma
non riconosciuta. Nel caso restante il parser trova un'ancora, ma di tipo punteggio invece dei token. Senza ancora la
pipeline restituisce `neutral` senza consultare il filtro di relazione.

**Cosa cambia** (commit della correzione: b9a432e; versione: 5eb1fe7; tag locale `v0.2.1` su 5eb1fe7):
- `rag_verifier/parsing.py` riconosce come ancora e come valore i conteggi di token con suffisso K/M/B/T, interi e
  decimali (`128K tokens`, `50B tokens`, `3.9T tokens`, `1M token`, `32k-token`), normalizzati al valore numerico con
  K = 10³, M = 10⁶, B = 10⁹, T = 10¹² (128K vale 128.000, non 131.072). Il confronto simbolico e `mask_anchor` gestiscono
  la nuova forma.
- Versione del pacchetto: 0.2.1, con CHANGELOG nel README.
- **Il codice congelato diventa v0.2.1** (tag `v0.2.1`), al posto di v0.2.0.

**Cosa non cambia.** La priorità delle ancore (il punteggio prima dei token) e le forme del punteggio riconosciute
(`X/Y`, `X out of Y`): i due casi del pilota che dipendono da queste regole restano e sono documentati come limiti nel
README. Non cambiano nemmeno filtro di relazione, prompt, ranker, revision dei modelli, generatore, quote e analisi.

**Conseguenza dichiarata.** Con la normalizzazione decimale, un claim di `128K tokens` contro un'evidenza di
`131,072 tokens` risulta una contraddizione.

**Il finding su v0.2.0 resta registrato.** Sul pilota v0.2.0 non leggeva i conteggi di token con suffisso, la forma
più comune delle ancore nell'ambito nelle model card, e rispondeva `neutral` su quei claim. Questo è un risultato di
development su v0.2.0 e si riporta come tale. Dopo la correzione, sugli stessi 11 claim il parser trova un'ancora del
tipo giusto in 9 casi (controllo del parser, senza rilanciare modelli); le prove di A1 sul pilota restano quelle fatte
con v0.2.0.

**Quando.** Su dati di development, prima del tag di congelamento e di qualsiasi generazione dell'holdout.

### Emendamento 9 — 2026-10-22 — strato parafrasato: controllo automatico e controllo manuale

**Motivo.** Nella prova delle parafrasi sul pilota (`dev_runs/pilot_para`, development) 7 coppie su 9 erano corrette.
In una Mistral ha invertito l'ordine di due conteggi di token (64k e 128k), cambiando l'ancora che il parser della
pipeline sceglierebbe; un'altra, una frase con molti numeri, è stata riscritta in modo confuso. Il controllo automatico
guardava solo l'ancora del claim e non le altre quantità.

**Controllo automatico** (commit della correzione: 046186a). Una parafrasi si accetta solo se la **sequenza delle
quantità** rilevate dal rilevatore del generatore (tipo e valore normalizzato, nell'ordine di apparizione) è identica a
quella dell'originale. Altrimenti si scarta con il motivo `paraphrase_quantity_sequence_changed`, contato a parte nel
manifest; restano i motivi più specifici `paraphrase_anchor_missing` e `paraphrase_anchor_changed` quando cambia
l'ancora stessa. Il prompt di Mistral non cambia.

**Controllo manuale** (precisa §4.2 e §7.3). Il controllo di Orfeo su 20 parafrasi si fa **prima di qualsiasi
esecuzione** delle braccia. Se più del 10% (cioè più di 2 su 20) ha il senso cambiato, lo strato parafrasato si scarta
e resta solo come osservazione qualitativa, senza accuratezze. Il numero di parafrasi con il senso cambiato si riporta
comunque.

**Quando.** Su dati di development, prima del congelamento e di qualsiasi generazione dell'holdout. Nient'altro cambia.

### Emendamento 10 — 2026-10-22 — Registro del congelamento

Tutto ciò che segue è congelato **prima** di generare l'holdout. Nessun claim dell'holdout esiste al momento di questo
emendamento.

**Sistema valutato.** Tag `v0.2.1`, commit 5eb1fe7 (`rag_verifier` 0.2.1, emendamento 8). Revision dei modelli in
`rag_verifier/config.py`:
- ranker `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, revision `1427fd652930e4ba29e8149678df786c240d8825`;
- Qwen `Qwen/Qwen2.5-7B-Instruct`, revision `a09a35458c702b33eeacc393d103063234e8bc28`.

**Generatore e script di esecuzione e analisi.** Il commit che contiene questo emendamento, marcato dal tag locale
`eval-freeze-1`; il suo hash è registrato nel messaggio del tag. Un commit non può contenere il proprio hash, per questo
qui si indica il tag. Il codice di `rag_verifier/` in quel commit è identico a v0.2.1.

**Braccio A2 (Qwen diretto).**
- Prompt: commit a4ba5b2, SHA-256 `bb015864defacd7e8657cca3c27880cf5d2da4daf4526dc43c80a5e3bf7484e5` (emendamento 7).
- Regola di estrazione: prima occorrenza di `LABEL:` seguita da un'etichetta valida, altrimenti `unparseable`
  (emendamento 4).
- `max_new_tokens` = 32, decodifica greedy, una sola generazione per claim.

**Parafrasi.** `mistralai/Mistral-7B-Instruct-v0.3`, revision `c170c708c41dac9275d15a8fff4eca08d52bab71`; prompt di
parafrasi `PARAPHRASE_PROMPT` di `evalgen/paraphrase.py`, SHA-256
`489204217d06ae7e5f66d10ea5c08af35c04bd5579cd229cc24bbbd1591daa10` (calcolato dal file). Controlli: emendamento 9.

**Seed.** `20261021`.

**Documenti.** Il registro dei file dell'holdout (commit 267db74): 54 model card, SHA-256 di `candidates.json` e
`documents.json`.

**Comando di generazione dell'holdout** (dalla radice del repository, con il venv del progetto):

    .venv\Scripts\python.exe tools\generate_eval.py data\holdout --seed 20261021 --n-in-scope 150 --n-out-of-scope 50 --max-per-document 15 --n-paraphrase 50 --paraphraser-revision c170c708c41dac9275d15a8fff4eca08d52bab71 --out data\holdout\gen

Il codice di uscita 1 con `SHORTFALL` è atteso: le quote per n = 150 sono un tetto (emendamento 3).

**Comandi di esecuzione delle quattro braccia:**

    .venv\Scripts\python.exe tools\run_eval.py data\holdout\gen\items.jsonl --out data\holdout --arms A3 A4
    .venv\Scripts\python.exe tools\run_eval.py data\holdout\gen\items.jsonl --out data\holdout --arms A1 A2 --gpu-ok

Le braccia si eseguono tutte dallo stesso commit congelato: `run_eval.py` registra il commit nell'identità del run e si
rifiuta di continuare se cambia. Il controllo a campione (§7.3) e il controllo manuale delle parafrasi (emendamento 9)
si fanno dopo la generazione e prima di questi comandi.

**Comando di analisi:**

    .venv\Scripts\python.exe tools\analyze_eval.py data\holdout\gen\items.jsonl --results data\holdout --documents data\holdout\documents.json --out data\holdout\analysis

### Emendamento 11 — 2026-12-26 — DEVIAZIONE — controllo di qualità affidato a un LLM, alla cieca

**Stato al momento dell'emendamento.** L'holdout è stato generato il 2026-10-22 con il codice di `eval-freeze-1`
(98 item in totale, tutti gli strati). Nessun braccio è stato eseguito e nessun risultato esiste.

**Deviazione.** Le regole in testa al documento chiedono di fare gli emendamenti prima di generare l'holdout. Questo è
successivo alla generazione, ma precede ogni esecuzione, e va dichiarato con i risultati. Non cambia i dati, il sistema
valutato, le braccia o l'analisi: cambia solo il controllo di qualità.

**Motivo.** Il controllo a campione (§7.3) e quello delle parafrasi (§4.2, emendamento 9) erano assegnati a Orfeo.
Orfeo ha deciso di affidarli a un LLM.

**Chi controlla.** Un LLM che non sia Qwen (è il sistema valutato), né Mistral (ha scritto le parafrasi), né Claude
(ha contribuito al generatore, e per §2 non legge `data/`). Scelta: **Codex**,
modello `gpt-6.3-astra`, ragionamento `medium`, lo stesso della prova sul pilota.

**Cosa controlla.** Tutti gli item, non solo un campione. Il campione estratto il 2026-10-22 non si usa.

**Come.**
1. `prepara.py` prepara un file **senza etichetta, strato, operatore e id originale**, in ordine casuale (seed 20261226).
   Contiene il claim, le 5 evidenze e le definizioni delle quattro etichette.
2. Per ogni claim non parafrasato l'LLM assegna un'etichetta e dice se la frase è sensata.
3. Per ogni parafrasi confronta originale e parafrasi e dice se il significato è lo stesso, quantità e relazioni comprese.
4. Le istruzioni (`tools/controllo_llm/ISTRUZIONI.md`) sono state provate sul pilota e sono congelate:
   SHA-256 `91755fe968849ffac39ce3c4f79c1bfda440f626f9299be1ac40ff4df16eb4e1`.
   Sull'holdout si fa una sola esecuzione, in una sessione nuova che vede solo la cartella dei casi.
5. `confronta.py` confronta le risposte con le etichette di costruzione e stampa solo aggregati.

**Disaccordi.** Li rivede Orfeo, uno per uno, e decide se l'etichetta di costruzione è sbagliata. Un disaccordo non
rivisto conta come errore. Si riportano sia i disaccordi grezzi sia gli errori confermati.

**Soglie.** Restano quelle già fissate, calcolate sugli errori confermati, con un'aggiunta più severa:
- più del 10% di item non parafrasati con l'etichetta sbagliata: si corregge il generatore e si rigenera una sola volta (§7.3);
- **aggiunta:** lo stesso vale se si supera il 10% nei soli item nell'ambito (`in_scope`), su cui si basa il test primario;
- più del 10% di parafrasi con il senso cambiato: lo strato parafrasato resta solo qualitativo (emendamento 9).

Le frasi mal formate con etichetta corretta si riportano a parte e non entrano nel 10%: il §7.3 riguarda le etichette.

**Prova sul pilota** (`dev_runs/pilot_para2`, development, 2026-12-26). 82 claim: 77 accordi, 5 disaccordi, tutti
confermati come errori di costruzione (6,1%), di cui 4 sui 22 item nell'ambito (18,2%); altre 3 frasi mal formate. 9 parafrasi: 3 con il senso cambiato. I giudizi
sui disaccordi sono stati proposti da Claude e confermati da Orfeo. Difetti del generatore emersi:
- `neutral_slot`: tolta la frase sorgente, nel pool può restare un'altra frase che dice la stessa cosa (2 casi);
- frammenti senza soggetto, come `25B tokens`, usati come claim (2 casi);
- percentuali con `+` moltiplicate oltre il 100%, che non contraddicono l'originale (1 caso).

Il generatore **non** si corregge ora: è congelato. Se l'holdout supera il 10%, la rigenerazione prevista dal §7.3
corregge questi difetti.

**Limite da dichiarare con i risultati.** Le etichette sono state controllate da un LLM, con revisione umana dei soli
disaccordi. Gli errori su cui l'LLM concorda con la costruzione non vengono scoperti.

**Esecuzione.** I comandi delle braccia e dell'analisi (emendamento 10) può lanciarli Claude su richiesta di Orfeo, dal
tag `eval-freeze-1`, leggendo solo gli aggregati. Nient'altro cambia.

### Emendamento 12 — 2026-12-26 — esito del controllo di qualità, correzione del generatore e rigenerazione

**Stato al momento dell'emendamento.** Nessun braccio è stato eseguito e nessun risultato esiste.

**Esito del controllo sul primo holdout** (emendamento 11; 98 item, generati il 2026-10-22).

| Gruppo | Disaccordi | Errori contati | Soglia 10% |
|---|---|---|---|
| Tutti gli item non parafrasati | 7 su 86 | 8,1% | entro |
| Solo nell'ambito (`in_scope`) | 4 su 39 | 10,3% | **superata** |
| Parafrasi | 6 su 12 | 50,0% | **superata** |

- Frasi mal formate: 31 su 86 (36%), riportate a parte.
- **Nessun disaccordo è stato rivisto.** Orfeo ha scelto di non rivederli, dopo aver visto i totali; per l'emendamento 11
  contano quindi tutti come errori. Il 10,3% è un limite superiore degli errori segnalati, non un tasso di errori
  confermati: con un solo disaccordo respinto la soglia non sarebbe stata superata.

**Conseguenza.** Il primo holdout non si usa. Si applica il §7.3: si corregge il generatore e si rigenera **una sola
volta**, con un seed nuovo. Se anche il nuovo insieme supera una soglia sulle etichette, l'holdout non si esegue e si
riporta il motivo.

**Su quali dati sono fatte le correzioni.** Solo sui documenti di development (`dev_docs/`). Dell'holdout si conoscono
soltanto i totali qui sopra: nessun testo e nessun disaccordo è stato usato.

**Correzioni del generatore** (commit 53a70c4).

*Difetti osservati sul pilota:*
1. Frammenti senza verbo o senza soggetto, codice HTML e voci di changelog non diventano claim né evidenze. Le righe
   "Nome: valore" restano ammesse. Le esclusioni si contano nel manifest (`claim_fragment`, `claim_markup`,
   `claim_changelog`).
2. `neutral_slot`: si tolgono dal pool le frasi che contengono lo stesso valore in un altro formato (8192, 8K, "five
   trillion") e, per i token, le frasi con un numero accanto a "token" o "context length".
3. Percentuali: il valore modificato non supera 100 se l'originale non lo superava.
4. Limiti aperti ("95%+", "at least 40%", "under 1GB"): il valore non si modifica, perché quello nuovo può essere
   ugualmente vero. "up to" resta ammesso.
5. Soggetto sbagliato: si scartano soggetti troncati, con codice o con un verbo, e quelli che non concordano nel numero.
6. "4/8-bit" e "tp=4/8" non sono punteggi; il `<br>` a fine riga si toglie; il testo in grassetto può iniziare una frase.

*Precauzioni aggiunte, non legate a un errore osservato:*

7. `contradiction`: si tolgono dal pool le frasi che contengono il valore del claim.
8. Se il soggetto di una frase non è riconosciuto, un'altra frase con lo stesso tipo di quantità e almeno due parole di
   contenuto in comune non può fare da distrattore. Riduce i negativi difficili.

**Limite.** Sono regole lessicali: riducono questi difetti, non li escludono. Sono state messe a punto sul pilota, quindi
la qualità osservata lì è ottimistica.

**Effetto sul pilota** (21 documenti, senza parafrasi): i claim nell'ambito passano da 22 a 12, quelli fuori ambito da 39
a 18, la polarità da 21 a 2.

**Parafrasi.** Lo strato non si rigenera: metà delle parafrasi ha il senso cambiato secondo il controllo, e sotto 20 casi
resterebbe comunque solo un'osservazione qualitativa (emendamento 3). Si riporta l'esito della tabella.

**Documenti — DEVIAZIONE.** Ai 54 documenti già scaricati si aggiungono model card di **10 nuovi autori**. L'estensione
unica del §4.4 era già consumata (emendamento 2): questa è una seconda estensione, decisa da Orfeo dopo aver visto i
totali del controllo e il calo sul pilota, e va dichiarata con i risultati. Motivo: con i soli 54 documenti si attendono
circa 21 claim nell'ambito (39 × 12/22); con i nuovi circa 40. Sono stime grezze e il numero ottenuto si accetta com'è.

*Come sono scelti gli autori* (`tools/fetch_model_cards.py authors`, commit 851b6ed;
solo metadati pubblici, nessun testo letto):
1. si prendono i 1000 modelli più scaricati per ogni combinazione di `text-generation` / `image-text-to-text` e licenza
   `apache-2.0` / `mit`;
2. si tengono i modelli che rispettano l'emendamento 2 (con i marcatori dell'emendamento 5) e che, secondo i metadati,
   non derivano da un modello di un altro autore;
3. si escludono gli autori già usati nell'holdout o in `dev_docs/` e chi non è un'organizzazione;
4. si tengono gli autori con almeno 3 modelli idonei e si prendono i primi 10 in ordine di download.

Elenco, letto il 2026-12-26: `google`, `ornith-ai`, `openbmb`, `OpenGVLab`, `stepfun-ai`, `florence-community`,
`PaddlePaddle`, `GSAI-ML`, `llm-jp`, `dots-studio`.
File `tools/autori_aggiunti.json`, SHA-256 (a capo LF) `9530616deb78340d3a3261e47452ebc5beb30e9fb107754febdf09ba03610dec`.

*Prima esecuzione scartata.* Con una sola classifica di 1000 modelli di testo, senza filtro sulla licenza, la regola dava
3 autori (`ornith-ai`, `openbmb`, `llm-jp`), tutti presenti anche nell'elenco finale. Si è allargata la classifica, non i
criteri. Resta agli atti in `tools/autori_aggiunti_v1_scartato.json`.

*Modelli per autore:* la regola dell'emendamento 2, al massimo 6 per autore in ordine di download.

*Limiti.* `PaddlePaddle` è un progetto di Baidu, e `baidu` è già tra gli autori. L'esclusione della famiglia Qwen si basa
sui metadati: un modello che usa Qwen senza dichiararlo può restare. Le model card dello stesso autore si somigliano,
quindi i claim non sono indipendenti.

**Controllo di qualità.** Lo stesso dell'emendamento 11, con le stesse istruzioni, in una sessione nuova di Codex.

**Cosa non cambia.** Il sistema valutato (`rag_verifier` v0.2.1), le quattro braccia, i prompt, l'analisi **descrittiva**
(emendamento 3) e le soglie.

**Ordine delle operazioni.**
1. Commit di questo emendamento, prima di scaricare qualsiasi testo nuovo.
2. Orfeo scarica i nuovi documenti e li unisce ai 54 (`select`, `download`, `merge`), senza guardare i testi.
3. Si registrano qui il numero di documenti e lo SHA-256 dei file, e si crea il tag `eval-freeze-2`. `eval-freeze-1` resta
   come storia; le braccia e l'analisi si lanciano da `eval-freeze-2`.
4. Generazione, una sola, con seed `20261227`:

       .venv\Scripts\python.exe tools\generate_eval.py data\holdout2 --seed 20261227 --n-in-scope 150 --n-out-of-scope 50 --max-per-document 15 --n-paraphrase 0 --out data\holdout2\gen

5. Controllo di qualità, poi braccia e analisi con i comandi dell'emendamento 10 e `data\holdout2` al posto di
   `data\holdout`.

**Chi lancia i comandi.** Le impostazioni del progetto vietano a Claude di leggere `data/`: i comandi che usano quella
cartella li lancia Orfeo, anche dove l'emendamento 11 li permetteva a Claude.

### Emendamento 13 — 2026-12-26 — prova sul pilota e secondo registro del congelamento

Tutto ciò che segue è congelato **prima** della rigenerazione. Nessun claim del nuovo insieme esiste al momento di questo
emendamento.

**Prova del generatore corretto sul pilota** (`dev_runs/pilot_em12`, development, 32 item, seed 1). Controllo di Codex
(`gpt-6.3-astra`, ragionamento `medium`) con le istruzioni congelate dell'emendamento 11, in una sessione nuova:
- nell'ambito 12 accordi su 12; fuori ambito 18 su 18; polarità 1 su 2;
- nessuna frase mal formata;
- l'unico disaccordo, valutato da Claude, è un errore di costruzione: "not working with X" non contraddice "working with
  X". Corretto con un test (commit 226168f): "working" seguito da una preposizione non viene invertito. Gli altri 30 item
  restano identici.

È una prova ottimistica: le correzioni sono state messe a punto sugli stessi documenti, e 12 casi nell'ambito sono pochi.

**Cosa è congelato.** Il commit che contiene questo emendamento, marcato dal tag locale `eval-freeze-2`.
- Sistema valutato: `rag_verifier/` identico a v0.2.1. Revision dei modelli, prompt e regola di estrazione di A2:
  quelli dell'emendamento 10.
- Script di esecuzione e di analisi: identici a `eval-freeze-1`.
- Documenti: `data/holdout2`, 112 model card (registro del 2026-12-26).
- Seed: `20261227`. Parafrasi: nessuna (emendamento 12).

**Generazione**, una sola:

    .venv\Scripts\python.exe tools\generate_eval.py data\holdout2 --seed 20261227 --n-in-scope 150 --n-out-of-scope 50 --max-per-document 15 --n-paraphrase 0 --out data\holdout2\gen

Il codice di uscita 1 con `SHORTFALL` è atteso: le quote sono un tetto (emendamento 3).

**Controllo di qualità** (regole e soglie dell'emendamento 11), prima di qualsiasi braccio:

    .venv\Scripts\python.exe tools\controllo_llm\prepara.py data\holdout2\gen\items.jsonl <cartella per Codex> data\holdout2\chiave_controllo_llm.json
    .venv\Scripts\python.exe tools\controllo_llm\confronta.py data\holdout2\gen\items.jsonl <cartella per Codex> data\holdout2\chiave_controllo_llm.json data\holdout2\disaccordi_controllo_llm.csv

**Braccia**, solo se il controllo è entro le soglie, da `git checkout eval-freeze-2`:

    .venv\Scripts\python.exe tools\run_eval.py data\holdout2\gen\items.jsonl --out data\holdout2 --arms A3 A4
    .venv\Scripts\python.exe tools\run_eval.py data\holdout2\gen\items.jsonl --out data\holdout2 --arms A1 A2 --gpu-ok

**Analisi:**

    .venv\Scripts\python.exe tools\analyze_eval.py data\holdout2\gen\items.jsonl --results data\holdout2 --documents data\holdout2\documents.json --out data\holdout2\analysis

## Registro dei file dell'holdout — 2026-10-21

- **Documenti scaricati: 54**, nessuna esclusione al download.
- **Per autore**: mistralai 6, openai 2, zai-org 6, microsoft 6, allenai 6, baidu 6, MiniMaxAI 4, internlm 6,
  XiaomiMiMo 6, ByteDance-Seed 6.
- **Strumento**: `tools/fetch_model_cards.py` al commit 16f3549 (regola dell'emendamento 2 con i marcatori
  dell'emendamento 5).
- **SHA-256 dei file**, registrati da Orfeo:
  - `candidates.json`: `A9D69D2F607EAD98C8023E59DD66A41B46BFFD3424370D71E9FFA035B91DA421`
  - `documents.json`: `1CE6B3420AE07F547B137CC1E25F2EEB00810B9260AC17AC75D4504BB62B6165`
- I testi dei documenti non sono nel repository: stanno in `data/`, esclusa da git. Il manifest con lo SHA-256 di
  ogni testo è `documents.json`.

## Registro dei file dell'holdout — 2026-12-26 (emendamento 12)

- **Documenti nuovi scaricati: 58**, nessuna esclusione al download, in `data/holdout_extra`.
- **Per autore**: google 6, ornith-ai 6, openbmb 6, OpenGVLab 6, stepfun-ai 6, florence-community 4, PaddlePaddle 6,
  GSAI-ML 6, llm-jp 6, dots-studio 6.
- **Insieme completo: 112 documenti, 20 organizzazioni**, in `data/holdout2` (i 54 del 2026-10-21 più i 58 nuovi).
- **Strumento**: `tools/fetch_model_cards.py` al commit 851b6ed; comandi lanciati da Orfeo.
- **SHA-256 dei file**, registrati da Orfeo:
  - `holdout_extra/candidates.json`: `C2EE1D7AECD9AC58BDEA90D6F78FA16A2082C770A5B809DDD6234D677E177FDE`
  - `holdout_extra/documents.json`: `640B5DDD388E18A670F951AF73CA7F5771229E0D5DC6BE6E200D22D18DABD925`
  - `holdout2/documents.json`: `3287B354F1B1092AF3CDB837C62E52B52E7A45005B33C5B522885FA437EE00CE`
- Nessun claim del nuovo insieme esiste al momento di questa registrazione.

## Registro della rigenerazione e del controllo di qualità — 2026-12-26

Scritto **prima** di eseguire qualsiasi braccio.

**Generazione** (emendamento 13, una sola, da `eval-freeze-2`, comando lanciato da Orfeo): 106 item, SHA-256 di
`data/holdout2/gen/items.jsonl` `3170fc49fc26f498e2ab6076ef50d583e9f0bf33f4dbcbd8e3f9aca8dc2f7d86`.

| Gruppo | entailment | contradiction | neutral_subject | neutral_slot | conflict | Totale |
|---|---|---|---|---|---|---|
| Nell'ambito | 12 | 12 | 9 | 9 | 10 | 52 |
| Fuori ambito | 12 | 12 | 8 | 8 | 10 | 50 |
| Polarità | 2 | 0 | 1 | 1 | 0 | 4 |

Esclusioni automatiche: 86 `claim_markup`, 42 `claim_fragment`, 2 `claim_changelog`, 79 `operator_not_applicable`,
2 `pool_too_small`.

**Controllo di qualità** (Codex, `gpt-6.3-astra`, ragionamento `medium`, una sola sessione, istruzioni congelate):
- nell'ambito: 0 disaccordi su 52;
- tutti gli item: 1 disaccordo su 106 (fuori ambito), non rivisto e quindi contato come errore: 0,9%;
- frasi mal formate: 6 su 106 (5,7%), riportate a parte.

**Decisione.** Entrambe le percentuali sono entro il 10%: le quattro braccia si possono eseguire. Da qui in poi nessuna
esclusione, nessuna rigenerazione e nessuna modifica (§7.3).

## Risultati — 2026-12-26

Braccia e analisi lanciate da Orfeo con i comandi dell'emendamento 13, dopo il controllo di qualità. Claude ha ricevuto
solo il riepilogo aggregato. Analisi **descrittiva** (emendamento 3): nessun confronto dimostra che un braccio sia
migliore di un altro. Nessun output non interpretabile, nessun errore, nessuna risposta mancante.

**Accuratezza a 4 etichette** (intervallo di Wilson al 95%):

| Braccio | Nell'ambito (52) | Fuori ambito (50) | Polarità (4) |
|---|---|---|---|
| A1 pipeline | 43, 82,7% (70,3–90,6) | 18, 36,0% (24,1–49,9) | 3 |
| A2 Qwen diretto | 36, 69,2% (55,7–80,1) | 35, 70,0% (56,2–80,9) | 4 |
| A3 senza filtro Qwen | 37, 71,2% (57,7–81,7) | 18, 36,0% (24,1–49,9) | 3 |
| A4 solo simbolico | 35, 67,3% (53,8–78,5) | 18, 36,0% (24,1–49,9) | 3 |
| Sempre `neutral` (anche classe maggioritaria) | 18, 34,6% (23,2–48,2) | 16, 32,0% (20,8–45,8) | 2 |

A 3 etichette (`conflict` accorpato a `contradiction`) cambia solo A2: 40/52 (76,9%, 63,9–86,3) nell'ambito e 42/50
(84,0%, 71,5–91,7) fuori ambito. Parafrasi: nessuna (emendamento 12).

**Per strato** (corretti sul totale):

| Strato | Ambito: A1 | A2 | A3 | A4 | Fuori ambito: A1, A3, A4 | A2 |
|---|---|---|---|---|---|---|
| conflict | 10/10 | 4/10 | 10/10 | 10/10 | 1/10 | 4/10 |
| contradiction | 11/12 | 11/12 | 11/12 | 11/12 | 1/12 | 11/12 |
| entailment | 12/12 | 12/12 | 7/12 | 5/12 | 0/12 | 12/12 |
| neutral_slot | 9/9 | 9/9 | 9/9 | 9/9 | 8/8 | 8/8 |
| neutral_subject | 1/9 | 0/9 | 0/9 | 0/9 | 8/8 | 0/8 |

**Verdetti decisivi sbagliati** (ex H4), ricavati dalla tabella sopra: tra i claim `neutral` nell'ambito, A1 8/18, A2,
A3 e A4 9/18; fuori ambito, A1, A3 e A4 0/16, A2 8/16.

**Casi discordanti** (corretto solo il primo / solo il secondo; p del McNemar esatto, solo descrittivo e senza correzione
per confronti multipli):

| Coppia | Nell'ambito | Fuori ambito |
|---|---|---|
| A1 / A2 | 8 / 1 (p = 0,039) | 9 / 26 (p = 0,006) |
| A1 / A3 | 6 / 0 (p = 0,031) | 0 / 0 |
| A1 / A4 | 8 / 0 (p = 0,008) | 0 / 0 |
| A2 / A3 | 6 / 7 (p = 1,000) | 26 / 9 (p = 0,006) |
| A2 / A4 | 8 / 7 (p = 1,000) | 26 / 9 (p = 0,006) |
| A3 / A4 | 2 / 0 (p = 0,500) | 0 / 0 |

**Per tipo di ancora:**

| Tipo | n | A1 | A2 | A3 | A4 |
|---|---|---|---|---|---|
| token | 49 | 40 | 34 | 34 | 32 |
| intervallo k | 2 | 2 | 1 | 2 | 2 |
| punteggio | 1 | 1 | 1 | 1 | 1 |
| dimensione (fuori ambito) | 20 | 5 | 17 | 5 | 5 |
| durata (fuori ambito) | 14 | 6 | 6 | 6 | 6 |
| data (fuori ambito) | 9 | 4 | 6 | 4 | 4 |
| percentuale (fuori ambito) | 5 | 1 | 5 | 1 | 1 |
| velocità (fuori ambito) | 2 | 2 | 1 | 2 | 2 |

**Per autore** (corretti; fuori ambito A3 e A4 sono uguali ad A1):

| Autore | Ambito: n | A1 | A2 | A3 | A4 | Fuori ambito: n | A1 | A2 |
|---|---|---|---|---|---|---|---|---|
| ByteDance-Seed | 1 | 1 | 1 | 1 | 1 | 0 | – | – |
| MiniMaxAI | 4 | 4 | 4 | 4 | 4 | 0 | – | – |
| OpenGVLab | 12 | 12 | 9 | 10 | 8 | 0 | – | – |
| XiaomiMiMo | 5 | 3 | 2 | 3 | 3 | 2 | 1 | 1 |
| allenai | 1 | 0 | 0 | 0 | 0 | 2 | 0 | 2 |
| baidu | 0 | – | – | – | – | 1 | 0 | 1 |
| dots-studio | 3 | 2 | 1 | 2 | 2 | 1 | 0 | 1 |
| google | 0 | – | – | – | – | 6 | 4 | 2 |
| internlm | 0 | – | – | – | – | 1 | 1 | 1 |
| llm-jp | 4 | 0 | 0 | 0 | 0 | 4 | 3 | 2 |
| microsoft | 4 | 4 | 3 | 3 | 3 | 8 | 3 | 5 |
| mistralai | 3 | 3 | 3 | 3 | 3 | 8 | 1 | 6 |
| openai | 2 | 1 | 1 | 0 | 0 | 0 | – | – |
| openbmb | 1 | 1 | 1 | 1 | 1 | 2 | 1 | 2 |
| ornith-ai | 3 | 3 | 3 | 3 | 3 | 5 | 2 | 2 |
| stepfun-ai | 8 | 8 | 8 | 6 | 6 | 9 | 2 | 9 |
| zai-org | 1 | 1 | 0 | 1 | 1 | 1 | 0 | 1 |

**Matrici di confusione.** Ogni cella conta le risposte nell'ordine
`entailment` / `contradiction` / `neutral` / `conflict`.

Nell'ambito:

| Etichetta corretta | A1 | A2 | A3 | A4 |
|---|---|---|---|---|
| entailment | 12 / 0 / 0 / 0 | 12 / 0 / 0 / 0 | 7 / 0 / 0 / 5 | 5 / 0 / 0 / 7 |
| contradiction | 0 / 11 / 1 / 0 | 1 / 11 / 0 / 0 | 0 / 11 / 1 / 0 | 0 / 11 / 1 / 0 |
| neutral | 8 / 0 / 10 / 0 | 9 / 0 / 9 / 0 | 8 / 0 / 9 / 1 | 8 / 0 / 9 / 1 |
| conflict | 0 / 0 / 0 / 10 | 2 / 4 / 0 / 4 | 0 / 0 / 0 / 10 | 0 / 0 / 0 / 10 |

Fuori ambito:

| Etichetta corretta | A1, A3, A4 | A2 |
|---|---|---|
| entailment | 0 / 0 / 12 / 0 | 12 / 0 / 0 / 0 |
| contradiction | 0 / 1 / 11 / 0 | 0 / 11 / 0 / 1 |
| neutral | 0 / 0 / 16 / 0 | 7 / 1 / 8 / 0 |
| conflict | 0 / 0 / 9 / 1 | 0 / 6 / 0 / 4 |

Polarità: A2 4 su 4; l'unico errore di A1, A3 e A4 è un `neutral` classificato `entailment`.

**Bootstrap a cluster per documento** (intervalli percentili al 95%, 10 000 ricampionamenti, seed 0, 31 documenti in
ciascuno dei due gruppi). Tiene conto della dipendenza tra claim dello stesso documento, non tra documenti dello stesso
autore. Per la polarità (4 documenti) non è informativo. Solo descrittivo:

| | Nell'ambito | Fuori ambito |
|---|---|---|
| A1, accuratezza % | da 68,1 a 92,6 | da 23,8 a 50,0 |
| A2, accuratezza % | da 52,4 a 82,4 | da 56,9 a 82,4 |
| A3, accuratezza % | da 57,1 a 82,7 | da 23,8 a 50,0 |
| A4, accuratezza % | da 54,3 a 79,2 | da 23,8 a 50,0 |
| A1 − A2, punti | da 4,5 a 24,4 | da −54,0 a −10,8 |
| A1 − A3, punti | da 2,4 a 19,7 | da 0,0 a 0,0 |
| A1 − A4, punti | da 4,7 a 24,2 | da 0,0 a 0,0 |
| A2 − A3, punti | da −20,0 a 12,8 | da 10,8 a 53,8 |
| A2 − A4, punti | da −14,3 a 14,5 | da 10,8 a 53,8 |
| A3 − A4, punti | da 0,0 a 12,2 | da 0,0 a 0,0 |

**Che cosa aggiungono.**
- Tutti gli 8 errori di A1 sui `neutral` nell'ambito sono false conferme (`entailment`); lo stesso vale per i 9 di A2.
- Senza il filtro di Qwen, tutti gli `entailment` sbagliati (5 in A3, 7 in A4) diventano `conflict`: nell'ambito il
  filtro evita falsi conflitti.
- Dei 6 `conflict` che A2 non riconosce, 4 diventano `contradiction` e 2 `entailment`.
- L'unica `contradiction` nell'ambito persa da A1 è `neutral`, e il conteggio è lo stesso in A3 e A4.
- Fuori ambito tutti i 32 errori di A1 sono `neutral`: la pipeline non dà nessuna conferma o smentita sbagliata, ma
  risponde in modo decisivo solo 2 volte su 50.

**Lettura, limitata a questo campione.**
- Nell'ambito A1 ha più risposte corrette di A2. Lo scarto viene quasi tutto dallo strato `conflict` (10 contro 4 su 10);
  su `contradiction` ed `entailment` le due braccia hanno lo stesso numero di corretti.
- Il filtro di Qwen (A1 contro A3) recupera 5 `entailment` e 1 `neutral_subject`.
- 8 dei 9 errori di A1 sono in `neutral_subject`: nessun braccio riconosce in modo affidabile che l'evidenza parla di un
  altro soggetto.
- Fuori ambito la pipeline è vicina a "sempre `neutral`", come previsto dal §6; il suo 8/8 su `neutral_subject` non
  mostra che riconosca il soggetto.

**Limiti da riportare sempre con questi numeri.**
- Deviazioni: holdout costruito nonostante la regola del §4.4 e analisi resa descrittiva (emendamento 3); controllo di
  qualità affidato a un LLM dopo la generazione (emendamento 11); primo holdout scartato e rigenerato, seconda estensione
  dei documenti (emendamento 12).
- Etichette nate dalla costruzione e controllate solo da un LLM: nessuna revisione umana dell'holdout. 1 disaccordo su
  106 e 6 frasi mal formate su 106 restano nell'insieme.
- Solo model card in inglese; 49 claim nell'ambito su 52 riguardano token. KiB assenti; intervallo k, punteggi e polarità
  troppo pochi per dire qualcosa, quindi il bug noto `score-contradiction` non è misurato.
- Claim dello stesso documento e dello stesso autore non sono indipendenti: gli intervalli di Wilson non ne tengono conto.
- L'evidenza contraria dello strato `conflict` è sintetica, e la costruzione per singolo valore può favorire la pipeline
  (§9).

Da qui in poi questo insieme è visto: ogni analisi ulteriore è post-holdout (§2) e ogni modifica al sistema richiede un
nuovo holdout.

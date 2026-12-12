# Follow-up mirato con limite di tre ore

La richiesta del9 dicembre2026 autorizza una run mirata e un confronto QFE
con secondo layer. Il limite complessivo parte dal controllo iniziale alle
18:15:31 Europe/Zagreb e scade alle21:15:31, inclusi implementazione/pilot,
CV, retraining ed export. Il supervisore applica un arresto effettivo del
worker, con margine per terminazione e salvataggio: nessun refit indefinito
dopo la CV. Gli ultimi45 minuti sono riservati alla fase finale; se la CV
finisce prima si passa prima al refit. Scrivere `timed_out` non significa
aver completato i30 fold. Configurazioni e codice precedente restano separati.

Il codice è `dreamq.pgk2_targeted` e `dreamq.pgk2_targeted_models`; avvio:

```bash
cd /home/dinitto/simone
bash scripts/start_pgk2_targeted_3h.sh
tail -f logs/pgk2_targeted_3h.log
cat artifacts/pgk2_targeted_3h/status.json
```

Il launcher usa venv esistente e override già installati. Nessun nuovo
pacchetto. Il PID è del supervisore; `process.json` riporta anche il worker.
Un solo processo di training GPU, BLAS/CPU2, floor RAM3GiB/disco2.5GiB.
La deadline è assoluta: non rilanciare in un'altra data senza specificarne
una nuova tramite il modulo `supervise --deadline ISO_TIMESTAMP`.

## Esperimenti concreti

* A_base: teacher Tanimoto + QFE12 + AtomPair, con penaltyAP=.1 e scaleAP=.5
  fissati dalla prima submission da8 hit. Sono iperparametri già scelti sugli
  stessi dati: il nuovo confronto è esplorativo.
* B_linear: nuovo residuale su FCFP radius2/2048 chirale calcolato con RDKit
  e20 descrittori fisicochimici, senza winsorization/filtraggio aggiuntivo.
* B_robust_linear: stessa rappresentazione, eliminazione bit costanti o
  presenti in meno di3 training molecule e clipping dei descrittori ai
  quantili1%/99% del training.
* B_robust_rff: controllo classico RFF32.
* B_robust_qfe8: QFE8, un layer, osservabiliX/Y/Z e ringZZ.
* B_robust_qfe8_L2: identico al precedente con **due layer**. Questo cambia
  il nuovo branch QFE8; la base Marco QFE12 conserva la sua logica originale.
* C_hard_linear e C_hard_qfe8: loss pairwise su positivi e negativi difficili
  o casuali nel training; coppie solo all'interno dello stesso modello OOF
  dell'intera base. Intercetta0, L2=.1, moltiplicatore2 per negativi ammidici,
  peso positivo normalizzato e limitato per gruppo; moltiplicatore2 per
  positivi fuori motivo. Nessuna quota di non-ammidi nella top30.

Tutte le correzioni hanno lambda=.25 e L2=.1 fissi. Le varianti nuove usano
SVD fino a24 coordinate per i bit, più i descrittori, poi PLS_residual8.
Il targetPLS è y-p_base_OOF, dove base include teacher, QFE12 **e AtomPair**.
Scaler, filtri, imputazione, quantili, SVD, PLS e angoli sono fit nel solo
training pertinente. I parametri QFE8 sono casuali congelati con seed
esplicito. Il confronto non usa i vettori FCFP forniti per le sole label:
il generatore RDKit permette di predire anche i300 composti ufficiali.

Preprocessing preesistente: SMILES canonici isomerici, log1p e L2 perAP,
scaling, imputazione quando necessaria e compressionePLS. In questo follow-up
si confronta il preprocessing numerico robusto. Non si modificano cariche,
sali, tautomeri o stereochimica per la base o il nuovo branch. Cambiare
normalizzazione chimica richiederebbe rivalutare anche identità, duplicati
e raggruppamenti degli split prima di riutilizzare i modelli in cache.

## Cache, split, selezione ed export

Le cache originali vengono solo lette e validate per ID/strutture/label e
checksum. Il training del nuovo head usa score OOF dell'intera base:
il correttoreAP di ciascun child usa a sua volta QFE OOF dal solo child.
Gli indici, la fonte e l'esclusione dell'intero blocco sono registrati.

Ordine CV: tutti i3 fold scaffold e stratified del primo seed, poi gli
altri seed fino a2059 o alla deadline. Stessi split originali, massimo30
job. Tutte le8 varianti sono valutate in ciascun job completo; job parziali
non entrano nel report. Parametri delle varianti fissati prima di leggere
le metriche: non si dichiara che la selezione finale abbia una nuova
valutazione esterna indipendente. Criterio finale: hit@30 medie con peso
uguale alle due strategie, AP come tie-break e guardrail di degradazione
mediaAP non superiore a.01. Il numero8 della leaderboard non è trasformato
in label di singole molecole. La CV con migliaia di composti per fold non
replica esattamente il test da300: nessuna promessa di due hit aggiuntive.

Il final-fit ricostruisce i componenti sul training completo e salva un
modello autosufficiente per ciascun seed completato; i logit si mediano
fra i membri disponibili. La media fra seed è una scelta fissa di deployment:
le metriche dei singoli OOF non misurano direttamente un ensemble sullo
stesso identico cohort held-out. Non attribuire a questa media un guadagno
non osservato. Ogni export viene ricaricato, predice300 query, valida30 ID
unici e registra ingressi/uscite rispetto alla prima submission e ablazione.

Output: `artifacts/pgk2_targeted_3h/final/submission_top30.txt`, ranking300,
modello, selezione, confronto e metodo. `ready.json` indica la fonte esatta
dell'ultimo export valido. Fino al primo refit riuscito, è conservata una
copia esplicitamente marcata `original_fallback`: è il file già da8 hit,
non viene presentato come miglioramento. Al timeout resta l'ultimo export
completo, riparando eventuali copie interrotte. Nessuna submission remota.

Test mirati: `tests/test_pgk2_targeted.py`; esiti in
`logs/pgk2_targeted_tests.log`. Il pilot reale separato registra tempi in
`artifacts/pgk2_targeted_pilot/pilot.json`, con esportazione esclusivamente
tecnica marcata `VALIDATION_ONLY`.

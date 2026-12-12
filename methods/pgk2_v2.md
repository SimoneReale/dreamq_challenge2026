# PGK2 v2: esperimenti e submission locale

Il codice precedente e `marco_new/` restano invariati. Il nuovo percorso è
`src/dreamq/pgk2_v2/`, configurato da `configs/pgk2_v2.yaml`.
L'istruzione esplicita nella conversazione autorizza avvio completo e export
automatico, superando il default «solo pilot» del documento allegato.

## Protocollo e architettura

Vedere [audit iniziale](pgk2_v2_audit.md). 6.580 label/39 attivi, 5 seed
2055–2059, 3 fold esterni e 3 interni, scaffold e stratified raggruppato per
identità: 30 valutazioni esterne. Gli split preservano entrambe le classi e
non ricadono silenziosamente su split casuali. Il teacher Tanimoto SVC resta
congelato in ciascun fit. Profili supervisionati, PLS, gate e fusione hanno
scope espliciti e output cross-fitted, inclusa la calibrazione del teacher.

La rappresentazione descrive la molecola; PLS/SVD comprime; linear/RFF/trig/
poly/QFE produce le feature; il readout apprende la correzione. L'offset BCE
usa `logit(clip(p_teacher,1e-7,1-1e-7)) + lambda*g`. Ridge sui residui e
stacking che apprende anche il coefficiente teacher sono controlli separati.
La loss pairwise è un surrogato di ranking, con intercetta zero e coppie
all'interno dello stesso modello teacher OOF. I pesi limitano il contributo
di ciascun positivo e gruppo; il top weighting è una variante nominata.
La penalità regolarizza il fit di g; lambda ne riduce poi l'effetto sullo
score combinato. Queste due operazioni non sono equivalenti.

Il gate usa disaccordo e confidenza teacher su output OOF dell'intero branch;
gli esperti condividono parametri con deviazioni molto regolarizzate. La
fusione combina due branch prespecificati usando loro correzioni OOF.
`selected_inner` include anche il teacher e preferisce modelli semplici a
parità di AP interna. La classifica descrittiva esterna non sceglie il
modello consegnabile.

## Componenti concreti

* RDKit sparse count non folded Morgan2/3, AtomPair 2D, torsion4, vocabolario
  training-only CSR e log1p; nessuna allocazione dello spazio degli hash.
* MAP4: backend installato scikit-fingerprints 1.11.0, adattato alla sua API,
  con variante count e sketch MinHash. MAP4C usa gli shingles stereochimici
  reali di mapchiral (CIP/E-Z), con count folded oppure datasketch MinHash.
  La combinazione shingles+datasketch è dichiarata, non identica allo sketch
  originale rdMHFP. Gli interi MinHash non entrano in LR: landmark del
  training e uguaglianza delle posizioni definiscono le feature.
* Profili: similarità binaria Tanimoto/Tversky orientato query/riferimento,
  massimi/top3 positivi e negativi, margine, densità/supporto. Le feature
  sconosciute del query contribuiscono al denominatore della similarità.
* Motif/R-group: ammidi secondarie, anello aromatico su entrambi i lati
  anche non direttamente adiacente; tutti i match con aggregazioni
  invarianti all'ordine atomico e indicatori di assenza.
* MMP: vero indice RDKit rdMMPA single-cut sul solo training. Limiti su
  contesto, sostituente, trasformazione e molecola; coppie discordanti
  salvate. Label binarie non vengono chiamate activity cliffs continui.
* QFE: backend Torch statevector esplicito già presente, 4/8/12 qubit,
  layer 1/2, osservabili X/Y/Z e ring ZZ. Encoding j sul wire j modulo q;
  controlli senza entanglement, parametri fissi e casuali congelati, breve
  ottimizzazione CKA di 12 step su massimo 64 campioni training. Per input
  sparse ampi SVD64 training-only precede PLS. Rango/componenti/costanti,
  angoli, clipping e circuito sono registrati. I budget dimensionali dei
  controlli differiscono: RFF32, trig/poly4d, QFE4q.
* Grafo induttivo: sottocampione configurabile 256 label +256 esterni per
  fit, Morgan/AP, candidati cKDTree con proiezione e reranking Tanimoto
  esatto; controllo del recall dei vicini. Canali positivo/negativo separati,
  seed normalizzati per classe, restart e convergenza registrati. Gli
  unlabeled restano unknown. Pool esterno purgato da tutte le strutture
  labeled e leaderboard. Query senza retroazione. `graph_diffusion` è una
  baseline non calibrata; linear/QFE sono correttori separati. Parametri
  k/candidates/restart/tolerance/iterations/view_weights configurabili.

## Dati opzionali e prerequisiti

Il pickle UniMi è fidato e unito per ID stringa; `CHEMELEON` reale è2048D,
disponibile solo per le 6.580 label. La normalizzazione upstream è ignota:
risultati esplorativi, nessun accesso alle feature query inventate.
Per `Z1139280676` la struttura differisce dal CSV ufficiale: la configurazione
`provided_structure_policy: missing` mantiene molecola/label ufficiali ma
imputa nel training tutte le feature UniMi mancanti di quella riga.
Il comportamento strict predefinito dell'importer è errore sul conflitto.

`chemeleon_frozen` ha un adapter reale Chemprop MPNN in inference mode;
richiede checkpoint compatibile, versione dichiarata e dipendenze. Non
esegue training di GNN. È skipped quando questi prerequisiti mancano.
`geometry_supplied` richiede CSV compound_id/conformer_id/method/version e
colonne numeriche configurate; pooling mean/std con indicatore fallimento.
Colonne di carica richiedono charge_method. `target_scores` importa dati
precalcolati con method/version/source: non genera docking. Target,
preparazione e protocollo non sono stati forniti.
`coulomb_small` genera al massimo due conformeri ETKDG/UFF per molecola,
massimo64 atomi inclusi H, spettro Coulomb ordinato con padding; usa cariche
nucleari e ordine canonico prima dell'embedding. È disattivato di default;
il controllo rdkit2d include dimensione/composizione. Nessun docking o
conformer massivo, nessuna QPU o operazione a pagamento.

## Comandi provati

```bash
cd /home/dinitto/simone
source .venv/bin/activate
export PYTHONPATH=.venv-pgk2-v2-overrides:.venv-pqk-overrides:.venv-cuda-overrides:src
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m dreamq.pgk2_v2.run --help
python -m dreamq.pgk2_v2.run list --presets core readout_ablation extended unlabeled_graph geometry3d
python -m dreamq.pgk2_v2.run audit --output artifacts/pgk2_v2_audit_new
python -m dreamq.pgk2_v2.run dry-run --presets core
python -m pytest -q tests/test_pgk2_v2.py
python -m dreamq.pgk2_v2.run pilot --output artifacts/pgk2_v2_smoke_new --presets audit_smoke
bash scripts/start_pgk2_v2.sh
tail -f logs/pgk2_v2.log
cat artifacts/pgk2_v2/status.json
nvidia-smi
```

L'avvio usa nohup+setsid, PID `logs/pgk2_v2.pid`; il lock della run impedisce
due writer. Per una sessione interattiva alternativa:

```bash
screen -S pgk2-v2
python -m dreamq.pgk2_v2.run run --presets core readout_ablation extended unlabeled_graph geometry3d --final
# detach: Ctrl-a poi d
screen -r pgk2-v2
```

Non avviare entrambe le modalità sulla stessa directory. Riprendere con lo
stesso comando/config/output; gli scope conclusi vengono verificati e
saltati, i report sono rigenerati senza append duplicati. Codice, dati,
dipendenze, whitelist e configurazione congelati: un cambiamento richiede
una nuova directory. `--ids` seleziona esperimenti; `--strategies`,
`--folds`, `--seeds` (alias `--repeats`, valori seed2055–2059) limitano i fit.

```bash
python -m dreamq.pgk2_v2.run run --output artifacts/pgk2_v2_ap_only --ids teacher ap_pls8_qfe --strategies scaffold --seeds 2055 --folds 0
python -m dreamq.pgk2_v2.run features --ids atom_pair_sparse_lr
python -m dreamq.pgk2_v2.run graph --output artifacts/pgk2_v2_graph_benchmark
python -m dreamq.pgk2_v2.run report
python -m dreamq.pgk2_v2.run fit-final --output artifacts/pgk2_v2_explicit_final --ids ap_pls8_qfe
python -m dreamq.pgk2_v2.run predict --input molecules.csv --batch-size 128
```

CSV query con CatalogID e SMILES. Fit finale esplicito richiede un candidato
con componente quantistica attiva per questo export challenge. Per CPU:
creare YAML con `extends: pgk2_v2.yaml`, `v2: {device: cpu}`, usare
`--config configs/nome_cpu.yaml` direttamente con il modulo; il launcher GPU
fallisce esplicitamente se CUDA non è disponibile. Nessun cambio backend
silenzioso. Dipendenze opzionali in `requirements-pgk2-v2-optional.txt`:
installarle nel target isolato, senza reinstallare CUDA/driver.

## Budget, risultati e selezione finale

La suite completa enumera59 esperimenti concreti (4 attualmente skipped:
checkpoint CheMeleon, geometria, docking precomputato, conformeri disabilitati).
Le combinazioni non sono un prodotto cartesiano. Tutte le valutazioni hanno
controlli classici e quantum; il pilot su240 molecole preserva tutti i39
positivi ed è solo tecnico. Il pilot esteso di release ha verificato59
configurazioni in259,07s, RAM2504,57MiB e picco Torch riservato70MiB sulla GPU.
Lo smoke definitivo ha completato5 configurazioni in31,80s;19 test mirati
passati in4,83s, incluso confronto CPU/GPU. Un ulteriore test tecnico su240
label ha verificato selezione, refit, reload, inferenza sui300 query ufficiali,
30 ID reali unici ed export idempotente; i suoi file sono marcati
`VALIDATION_ONLY` e non costituiscono la submission di produzione.
Tempi di release e risorse effettive
sono nei rispettivi status/backend_benchmark, non estrapolati dal solo q.

Budget sperimentale10h, floor disco3GiB e RAM3GiB verificati fra fit; un fit
già iniziato può superare il limite. Una CV incompleta è `timed_out`.
Anche in quel caso il workflow richiesto prosegue con una selezione
training-only separata, dichiarando la CV parziale. Nessuna garanzia che
59 configurazioni×30fold finiscano in10h. Cache condivise deterministiche;
trasformazioni supervisionate per scope, checksum e scritture atomiche.
Dopo una valutazione completa vengono rimossi solo gli array di fit
rigenerabili di questa nuova run, conservando lineage, audit e predizioni.
Il modello finale completo viene conservato. RAM/VRAM osservate nello status.

Report: `fold_metrics.csv`, `summary.csv` (media/std/count entro fold),
`pooled_seed_metrics.csv` (OOF per seed), `aggregated_repeat_metrics.csv`
(media score/logit fra seed). AP primaria, PR-AUC trapezoidale separata.
Ties: hits attesi fra pareggi nei report; CatalogID crescente per export.
Delta appaiati e hit guadagnati/persi, attivi esterni nel topK globale,
cinque SDF e tutti gli attivi con rank, intervalli bootstrap per scaffold
su score medi fra seed. Resample senza positivi contati separatamente;
non si considerano fold/seed/coppie osservazioni indipendenti. Score OOF di
fold diversi possono avere scale diverse: distribuzioni esportate, margini
raw/standalone/diffusione restano controlli esplorativi.

Dopo gli esperimenti: candidati prespecificati current_ap_fixed,
current_qfe12, profiles_qfe, ap_pls8_qfe, torsion_pls8_qfe; nuova CV interna
sull'intero labeled, ripetuta sui5 seed. Scelta per AP interna, semplicità,
shrinkage e regolarizzazione. Refit completo con seed2055, modello salvato
e ricaricato, inferenza a batch sui300 query, validazione30 ID unici.

Output attesi al termine (non file placeholder):

* `artifacts/pgk2_v2/final/submission_top30.txt`,30 righe di CatalogID reali;
* `final/model.joblib`, `selection.json`, `quantum_ablation.json`, `METHOD.md`;
* `final/leaderboard_all_300.csv`, `ranked_all_300.csv`, export di audit.

La challenge richiede componente quantum essenziale. L'ablazione che cambia
uno score prova una dipendenza del modello, non necessità, superiorità sui
controlli o vantaggio quantistico. Questa distinzione resta nel metodo.
Il template completo CSV ufficiale era protetto HTTP403: i CSV locali non
sono dichiarati conformi a quel template. Il txt top30 usa il template
fornito dall'utente. Nessun upload Synapse è eseguito.

Fonti API: [RDKit](https://www.rdkit.org/docs/source/rdkit.Chem.rdFingerprintGenerator.html),
[MAPFingerprint](https://scikit-fingerprints.readthedocs.io/latest/modules/generated/skfp.fingerprints.MAPFingerprint.html),
[MAP4C/mapchiral](https://github.com/reymond-group/mapchiral),
[challenge](https://www.synapse.org/Synapse:syn75465972/wiki/641827).

## Matrice requisito → implementazione → verifica → comando → stato

| Requisito | Modulo | Verifica | Comando | Stato |
|---|---|---|---|---|
| Audit conteggi/protocollo | inputs, audit doc | manifest e source audit | audit | eseguito |
| Identità/pickle/NaN | inputs | ID join, conflitti, cache | audit/features | implementato, testato |
| Sparse count | inputs.Vocabulary | hash enorme/unknown CSR | features | pilot eseguito |
| MAP4/MAP4C | inputs.map_features, profiles | backend reale/sketch | --ids map4c_landmarks | pilot eseguito |
| Profili/Tversky crossfit | profiles, engine | label flip, intero gruppo | --ids profiles_qfe | pilot eseguito |
| Motivo/Rgroup/MMP | chemistry | atom order, audit coppie | --ids rgroups_linear mmp_pairwise | pilot eseguito |
| Fornite CheMeleon | inputs | join e conflitto struttura | --ids provided_CHEMELEON_linear | pilot eseguito, query mancanti |
| Frozen CheMeleon | adapters, engine | validazione ID/finite | --ids chemeleon_frozen | checkpoint mancante, skipped |
| 3D/target/conformeri | chemistry/adapters | schema e charge policy | --presets geometry3d | input mancanti/disabilitato |
| PLS/SVD/QFE/controlli | maps | rango0, determinismo, CPU/GPU | --presets readout_ablation | pilot eseguito |
| BCE/ridge/stacking/pairwise | readouts | zero esatto, scope coppie | --presets core readout_ablation | pilot eseguito |
| Gate/fusione/shared | readouts/engine | audit intero branch OOF | --presets extended | pilot eseguito |
| Grafo/diffusione | graph/engine | seed mask e unknown | --presets unlabeled_graph | subset pilot eseguito |
| Metriche/bootstrap/atipici | reporting | score costante, bootstrap invalido | report | testato, report pilot |
| Resume/cache | run/engine | completion idempotente, freeze rifiuta modifiche | run stesso comando | testato |
| Export e serializzazione | submission/run | ties,30 unici, finite, reload | fit-final/predict | testato; produzione dopo suite |
| Suite completa59×30 | registry/run | checksum fold/status | launcher --final | background, stato nei file |

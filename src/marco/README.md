# Quantum feature extraction con PCA8

Installare la dipendenza opzionale con `pip install -e '.[quantum]'`.

```python
from marco.main import QuantumFeatureExtractor

extractor = QuantumFeatureExtractor(seed=2035)
train_features = extractor.fit_transform(X_train)
validation_features = extractor.transform(X_validation)
diagnostics = extractor.preprocessor_.diagnostics()
```

Il preprocessing applica imputazione mediana, standardizzazione, PCA a 8
componenti e conversione in angoli limitati. Tutte le statistiche, la mutual
information e la scelta degli accoppiamenti sono stimate solo su `X_train`.
Creare un nuovo estrattore per ciascun fold. Anche gli input sparsi sono ridotti
con PCA, previa conversione densa con limite di memoria di 1 GiB.

Le 8 componenti alimentano 8 qubit. L'output standard contiene 16 feature: 8 aspettazioni
Z e 8 aspettazioni ZZ sugli archi selezionati. `observables="rich"` produce
40 feature aggiungendo X, XX e XZ. I diagnostici includono la quota
di varianza conservata dalla PCA. L'estrattore non usa etichette; il successivo
correttore residuale usa le probabilità out-of-fold del teacher Tanimoto.

La suite completa, i controlli classici e i backend sono descritti in
[docs/marco_qfe_experiments.md](../../docs/marco_qfe_experiments.md).
Avvio: `bash scripts/run_marco_qfe.sh configs/marco_qfe.yaml`.

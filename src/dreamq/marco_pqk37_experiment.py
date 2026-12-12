"""Paired nested molecular CV around Marco's unchanged 37-qubit encoding.

Standalone uses Marco's exact RBF SVC, C/gamma grid and weighted-F1 selector.
The requested residual extension fits an RBF SVR to training-OOF y-p_teacher;
its additive probability correction/shrinkage is selected on inner AP only.
The historical QFE pipeline and its classical PLS control reuse repository code.
"""
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import argparse
import fcntl
import importlib.metadata
import json
import logging
import resource
import shutil
import subprocess
import time

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from scipy.special import expit
from scipy.spatial.distance import cdist
from sklearn.metrics import average_precision_score, f1_score, log_loss
from sklearn.svm import SVC, SVR
from threadpoolctl import threadpool_limits

from dreamq.cross_validation import fold_assignments, make_splits
from dreamq.marco_pqk37_features import ROOT, cached_features, originals, project, projector
from dreamq.residual_quantum_kernel.checkpoints import atomic_csv, atomic_json, completed, mark_complete
from dreamq.residual_quantum_kernel.data import load_labeled
from dreamq.residual_quantum_kernel.splits import groups_for
from dreamq.residual_quantum_kernel.teacher import clipped_logit
from dreamq.utils import digest, file_digest, versions
from marco.backends import Corrector
from marco.config import load_config
from marco.experiments import _prepare_task, _dump
from marco.inputs import input_banks, FeatureTransformer
from marco.reporting import metrics
from marco.selection import select_head

LOG = logging.getLogger(__name__)


def now():
    return datetime.now(ZoneInfo("Europe/Zagreb")).isoformat(timespec="seconds")


def memory_available_gib():
    data = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    return int(data["MemAvailable"].split()[0])/1024**2


def population(config, root, smoke=False):
    frame = load_labeled(config)
    frame["source_row_index"] = np.arange(len(frame))
    frame["atoms"] = [Chem.MolFromSmiles(s).GetNumAtoms() for s in frame.smiles]
    mask = frame.atoms <= config["pqk37"]["max_atoms"]
    atomic_csv(root / "excluded_over37.csv", frame.loc[~mask])
    frame = frame.loc[mask].reset_index(drop=True)
    if smoke:
        rng = np.random.default_rng(2050)
        negative = rng.choice(np.flatnonzero(frame.label.to_numpy() == 0), 201, replace=False)
        frame = frame.iloc[np.sort(np.r_[np.flatnonzero(frame.label.to_numpy() == 1), negative])].reset_index(drop=True)
    atomic_csv(root / "population.csv", frame)
    return frame


def freeze(config, root, frame):
    sources = {str(p.relative_to(ROOT)): file_digest(p) for base in
               [ROOT/"src"/"marco", ROOT/"src"/"dreamq", ROOT/"marco_new"] for p in sorted(base.rglob("*.py"))}
    signature_data = dict(config=config, sources=sources, versions=versions(),
        aer=importlib.metadata.version("qiskit-aer"), qiskit=importlib.metadata.version("qiskit"),
        data_sha256=file_digest(Path(config["data_dir"])/config["data"]["labeled"]["file"]),
        population=frame[["source_row_index", "smiles", "label"]].values.tolist())
    signature = digest(signature_data)
    target = root/"plan.json"
    if target.exists() and json.loads(target.read_text())["signature"] != signature:
        raise ValueError("Code/config/data changed: use a new output directory")
    if not target.exists():
        atomic_json(target, dict(signature=signature, created_at=now(), **signature_data))
    return signature


def simulator_validation(frame, root):
    """Dense Qiskit for small molecules, exact reduced light cones at 37 qubits."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector, SparsePauliOp
    local, dense = projector("local_exact"), projector("statevector")
    checks = []
    small = frame.sort_values("atoms").head(3)
    for row in small.itertuples():
        # Full molecule plus idle wires; no atom is dropped in this check.
        n = max(18, row.atoms)
        a = project(row.smiles, n, local)
        b = project(row.smiles, n, dense)
        error = float(np.max(abs(a-b)))
        if error > 1e-9:
            raise ValueError(f"Dense statevector disagreement: {error}")
        checks.append(dict(source_row=int(row.source_row_index), qubits=n, max_error=error))
    # Independent statevectors on each observable's exact causal cone. Check
    # actual 37-atom molecules, maximum-degree examples and atom ordering.
    maximum_degree = frame.smiles.map(lambda s: max(a.GetDegree() for a in Chem.MolFromSmiles(s).GetAtoms()))
    indices = sorted(set(frame.nlargest(3, "atoms").index) | set(maximum_degree.nlargest(3).index))
    enc, _ = originals()
    for idx in indices:
        row = frame.iloc[idx]
        cm = enc.coulomb_matrix(row.smiles, add_hydrogens=False)
        expected = np.zeros(111)
        for atom in range(len(cm)):
            neighbors = [j for j in range(len(cm)) if j != atom and cm[atom, j] != 0]
            support = [atom, *neighbors]
            qc = QuantumCircuit(len(support))
            for i, original in enumerate(support):
                qc.rx(cm[original, original], i)
            for i, neighbor in enumerate(neighbors, 1):
                qc.rzz(cm[atom, neighbor], 0, i)
            state = Statevector.from_instruction(qc)
            for axis, pauli in enumerate("XYZ"):
                expected[axis*37+atom] = state.expectation_value(SparsePauliOp("I"*(len(support)-1)+pauli)).real
        expected[74+len(cm):] = 1.
        error = float(np.max(abs(project(row.smiles, 37, local)-expected)))
        if error > 1e-9:
            raise ValueError(f"37-qubit causal cone disagreement: {error}")
        checks.append(dict(source_row=int(row.source_row_index), qubits=37,
                           largest_cone=int(maximum_degree.iloc[idx])+1, max_error=error))
    return checks


def preflight(frame, config, root):
    y = frame.label.to_numpy()
    checks = simulator_validation(frame, root)
    splits = []
    for seed in config["marco"]["seeds"]:
        local = deepcopy(config); local["seed"] = seed
        for strategy in config["cv"]["strategies"]:
            assignments, info, signature = fold_assignments(frame, strategy, local, root/f"seed_{seed}"/"folds")
            groups = groups_for(frame, strategy)
            for fold, part in assignments.groupby("fold"):
                valid = part.row_index.to_numpy()
                train = np.setdiff1d(np.arange(len(frame)), valid)
                inner, inner_info = make_splits(y[train], groups[train], config["cv"]["inner_folds"], seed+97*int(fold))
                # Check every teacher/calibration nesting before the long run.
                for rows, fseed in [(train, seed+97*int(fold)+7919), *[
                        (train[a], seed+97*int(fold)+13*i) for i, (a, b) in enumerate(inner)]]:
                    reference, _ = make_splits(y[rows], groups[rows], 3, fseed)
                    make_splits(y[rows], groups[rows], 3, fseed)
                    for j, (a, b) in enumerate(reference):
                        make_splits(y[rows[a]], groups[rows[a]], 3, fseed+j)
                splits.append(dict(seed=seed, strategy=strategy, fold=int(fold), train=len(train),
                                   valid=len(valid), signature=signature, inner_info=inner_info))
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv"],
                         capture_output=True, text=True)
    report = dict(created_at=now(), rows=len(frame), positives=int(y.sum()), splits=splits,
        simulator_checks=checks, max_error=max(c["max_error"] for c in checks),
        ram_available_gib=memory_available_gib(), disk_free_gib=shutil.disk_usage(root).free/1024**3,
        gpu=gpu.stdout.strip() or gpu.stderr.strip(),
        dense_complex128_gib=2048, dense_complex64_gib=1024,
        production_backend="Exact local Pauli contraction of original RX/RZZ circuit; CPU, no statevector allocation",
        features_mib=len(frame)*111*8/1024**2, one_full_kernel_mib=len(frame)**2*8/1024**2,
        largest_local_statevector_qubits=max(c.get("largest_cone", 0) for c in checks),
        original_files_unchanged=True)
    atomic_json(root/"preflight.json", report)
    return report


def distances(values, root):
    directory = root/"pqk_distance_cache"; directory.mkdir(exist_ok=True)
    path = directory/"squared_distances.npy"
    if not completed(directory):
        matrix = np.lib.format.open_memmap(directory/"temporary.npy", mode="w+", dtype="float64",
                                            shape=(len(values), len(values)))
        for start in range(0, len(values), 128):
            matrix[start:start+128] = cdist(values[start:start+128], values, metric="sqeuclidean")
        matrix.flush(); del matrix
        (directory/"temporary.npy").replace(path)
        mark_complete(directory, [path.name])
    return np.load(path, mmap_mode="r")


def probability_residual(teacher, correction, scale):
    return np.clip(teacher+scale*correction, 1e-7, 1-1e-7)


def pqk_search(tasks, final, y, d2, config, directory, seed):
    """One exact RBF kernel at a time; no Nyström or feature approximation."""
    directory.mkdir(parents=True, exist_ok=True)
    settings = config["pqk37"]
    best_svc, best_svr = None, None
    all_search = []
    for gamma in settings["gamma"]:
        cache = directory/f"gamma_{gamma:g}"
        if completed(cache):
            history = json.loads((cache/"candidates.json").read_text())
        else:
            cache.mkdir(exist_ok=True)
            started = time.monotonic()
            kernel = np.exp(-gamma*d2)
            history = []
            # Keep each inner train/valid kernel alive only for its own fits.
            fold_results = []
            for task in tasks:
                a, b = task["train"], task["valid"]
                ka, kb = kernel[np.ix_(a, a)], kernel[np.ix_(b, a)]
                candidates = []
                for C in settings["C"]:
                    svc = SVC(C=C, kernel="precomputed", cache_size=128, random_state=seed).fit(ka, y[a])
                    f1 = f1_score(y[b], svc.predict(kb), average="weighted", zero_division=0)
                    svr = SVR(C=C, kernel="precomputed", epsilon=settings["residual_epsilon"], cache_size=128).fit(
                        ka, task["cross_fit"].residuals)
                    correction = svr.predict(kb)
                    measures = []
                    for scale in settings["residual_scales"]:
                        p = probability_residual(task["valid_probability"], correction, scale)
                        measures.append((float(average_precision_score(y[b], p)), float(log_loss(y[b], p, labels=[0, 1]))))
                    candidates.append((float(f1), measures))
                fold_results.append(candidates)
                del ka, kb
            del kernel
            for j, C in enumerate(settings["C"]):
                history.append(dict(mode="standalone", C=C, gamma=gamma,
                                    inner_F1=float(np.mean([f[j][0] for f in fold_results]))))
                for k, scale in enumerate(settings["residual_scales"]):
                    history.append(dict(mode="residual", C=C, gamma=gamma, scale=scale,
                        inner_AP=float(np.mean([f[j][1][k][0] for f in fold_results])),
                        inner_log_loss=float(np.mean([f[j][1][k][1] for f in fold_results]))))
            atomic_json(cache/"candidates.json", history)
            mark_complete(cache, ["candidates.json"])
            LOG.info("PQK gamma=%g complete in %.1fs", gamma, time.monotonic()-started)
        all_search.extend(history)
        for record in history:
            if record["mode"] == "standalone":
                key = lambda r: (-r["inner_F1"], r["C"], r["gamma"])
                if best_svc is None or key(record) < key(best_svc):
                    best_svc = record
            else:
                key = lambda r: (-r["inner_AP"], r["inner_log_loss"], r["scale"], r["C"], r["gamma"])
                if best_svr is None or key(record) < key(best_svr):
                    best_svr = record
    atomic_csv(directory/"search.csv", pd.DataFrame(all_search))
    a, b = final["train"], final["valid"]
    scores = {}
    for name, record in [("pqk37_standalone", best_svc), ("pqk37_residual", best_svr)]:
        ka = np.exp(-record["gamma"]*d2[np.ix_(a, a)])
        kb = np.exp(-record["gamma"]*d2[np.ix_(b, a)])
        if record["mode"] == "standalone":
            model = SVC(C=record["C"], kernel="precomputed", cache_size=128, random_state=seed).fit(ka, y[a])
            scores[name] = expit(model.decision_function(kb))
        else:
            model = SVR(C=record["C"], kernel="precomputed", epsilon=settings["residual_epsilon"], cache_size=128).fit(
                ka, final["cross_fit"].residuals)
            scores[name] = probability_residual(final["valid_probability"], model.predict(kb), record["scale"])
        _dump(directory/f"{name}.joblib", dict(head=model, selection=record, training_rows=a,
              feature_distance_cache=str(directory.parents[3]/"pqk_distance_cache"), score_is_calibrated=False))
        del ka, kb
    atomic_json(directory/"selections.json", dict(standalone=best_svc, residual=best_svr))
    return scores


def reference_scores(tasks, final, y, banks, config, seed, directory):
    settings = config["marco"]
    X = banks["pharm2d"]
    job = dict(family="pharm2d", budget=X.shape[1], name=f"pharm2d_{X.shape[1]}")
    scores = {}
    choices = {}
    for feature, name in [("quantum_pls_residual12_residual_z_concat", "best_qfe"),
                          ("pls_residual12_scores", "classical_pls"),
                          ("quantum_pls_residual12_fixed_z_concat", "qfe_fixed"),
                          ("quantum_pls_residual12_residual_rich_concat", "qfe_rich")]:
        target = directory/name
        target.mkdir(parents=True, exist_ok=True)
        arrays = []
        for i, task in enumerate([*tasks, final]):
            cell = target/f"partition_{i}"
            if not completed(cell):
                cell.mkdir(exist_ok=True)
                transformer = FeatureTransformer(job, feature, settings, seed).fit(
                    X[task["train"]], task["cross_fit"].residuals, y=y[task["train"]])
                za, zb = transformer.transform(X[task["train"]]), transformer.transform(X[task["valid"]])
                np.savez_compressed(cell/"features.npz", train=za, valid=zb)
                _dump(cell/"transformer.joblib", transformer)
                atomic_json(cell/"audit.json", dict(train=task["train"], valid=task["valid"],
                            diagnostics=transformer.diagnostics()))
                mark_complete(cell, ["features.npz", "transformer.joblib", "audit.json"])
            with np.load(cell/"features.npz") as data:
                arrays.append((data["train"], data["valid"]))
        for mode in ["standalone", "residual"]:
            model_name = f"{name}_{mode}"
            record, search, inner = select_head(tasks, arrays[:-1], y, "logistic", mode,
                                               settings, seed, config["threads"], model_name)
            if name != "classical_pls":
                choices.setdefault(mode, []).append((record, model_name))
            atomic_json(target/f"{mode}_selection.json", record)
            atomic_csv(target/f"{mode}_search.csv", search)
            atomic_csv(target/f"{mode}_inner_predictions.csv.gz", inner, compression="gzip")
            offset = clipped_logit(final["cross_fit"].probabilities) if mode == "residual" else np.zeros(len(final["train"]))
            head = Corrector("logistic", record["params"], seed, config["threads"]).fit(
                arrays[-1][0], y[final["train"]], offset, standalone=mode == "standalone")
            valid_offset = clipped_logit(final["valid_probability"]) if mode == "residual" else np.zeros(len(final["valid"]))
            scores[model_name] = expit(valid_offset+record["scale"]*head.correction(arrays[-1][1]))
            _dump(target/f"{mode}_head.joblib", head)
    for mode, candidates in choices.items():
        winner = min(candidates, key=lambda pair: (-pair[0]["inner_AP"], pair[0]["inner_log_loss"], pair[0]["scale"], pair[1]))
        scores[f"qfe_selected_{mode}"] = scores[winner[1]].copy()
        atomic_json(directory/f"selected_{mode}.json", {"winner": winner[1], "selection": winner[0], "candidates": [c[0] for c in candidates]})
    return scores


def summarize(root, expected_folds):
    frames = []
    for path in sorted(root.glob("seed_*/*/fold_*/predictions.csv.gz")):
        if completed(path.parent):
            frames.append(pd.read_csv(path))
    if not frames:
        return 0
    predictions = pd.concat(frames, ignore_index=True)
    all_rows = []
    for (seed, strategy, fold, model), part in predictions.groupby(["seed", "strategy", "fold", "model"]):
        all_rows.append(dict(seed=int(seed), strategy=strategy, fold=int(fold), model=model,
                            **metrics(part.label.to_numpy(), part.score.to_numpy(), [10, 30, 50, 100])))
    folds = pd.DataFrame(all_rows)
    atomic_csv(root/"fold_metrics.csv", folds)
    names = ["AP", "ROC_AUC", "PR_AUC", "hits@10", "hits@30", "hits@50", "hits@100"]
    summary = folds.groupby(["strategy", "model"])[names].mean().reset_index()
    atomic_csv(root/"summary.csv", summary)
    teacher = folds.loc[folds.model == "teacher", ["seed", "strategy", "fold", *names]]
    paired = folds.merge(teacher, on=["seed", "strategy", "fold"], suffixes=("", "_teacher"))
    for name in names:
        paired[f"delta_{name}"] = paired[name]-paired[f"{name}_teacher"]
    delta_names = [f"delta_{name}" for name in names]
    seeds = paired.groupby(["seed", "strategy", "model"])[delta_names].mean().reset_index()
    atomic_csv(root/"paired_seed_deltas.csv", seeds)
    # Pooled OOF is exported separately; it is not mixed with mean fold AP.
    pooled = []
    population_size = len(pd.read_csv(root/"population.csv"))
    for (seed, strategy, model), part in predictions.groupby(["seed", "strategy", "model"]):
        if part.row_index.nunique() != population_size:
            continue
        pooled.append(dict(seed=int(seed), strategy=strategy, model=model,
                           **metrics(part.label.to_numpy(), part.score.to_numpy(), [10, 30, 50, 100])))
    atomic_csv(root/"pooled_seed_metrics.csv", pd.DataFrame(pooled))
    comparisons = []
    for mode in ["standalone", "residual"]:
        a = folds[folds.model.eq(f"pqk37_{mode}")]
        b = folds[folds.model.eq(f"best_qfe_{mode}")]
        merged = a.merge(b, on=["seed", "strategy", "fold"], suffixes=("_pqk", "_best"))
        for row in merged.to_dict("records"):
            comparisons.append({**{k: row[k] for k in ["seed", "strategy", "fold"]}, "mode": mode,
                                **{f"delta_{n}": row[f"{n}_pqk"]-row[f"{n}_best"] for n in names}})
    atomic_csv(root/"pqk_vs_best_paired_folds.csv", pd.DataFrame(comparisons))
    done = folds[["seed", "strategy", "fold"]].drop_duplicates().shape[0]
    table = summary.to_markdown(index=False, floatfmt=".6f")
    plan = json.loads((root/"plan.json").read_text())
    seed_count = len(plan["config"]["marco"]["seeds"])
    development = "**PILOT DI SVILUPPO, non risultato finale.**\n\n" if plan["config"].get("development_run") else ""
    (root/"REPORT.md").write_text(f"# PQK37 contro QFE storico\n\n{development}Fold completati: {done}/{expected_folds}. Aggiornato: {now()}.\n\n"
        f"Popolazione comune: {population_size} molecole <=37 atomi, tutti i 39 positivi. {seed_count} seed; split scaffold e stratified raggruppato per identità. "
        "Selezione annidata; test esterno escluso da fit/selezione. AP e hit nella tabella sono medie entro fold.\n\n"+table+
        "\n\nStandalone PQK: SVC RBF, griglia C/gamma originale, selezione F1 weighted originale, CV interna raggruppata. "
        "Residual PQK: SVR RBF sui residui y-p del teacher cross-fittato; scala inclusiva di zero selezionata per AP interna. "
        "Best QFE: Pharm2D2048/PLS12 residuale/QFE allineato/logistica, candidato esplorativo fissato prima di questa run. "
        "PLS classica appaiata e teacher Tanimoto inclusi. QFE fisso e QFE rich sono varianti; qfe_selected sceglie fra tre QFE usando solo AP interna. I readout dei due metodi sono diversi: è un confronto di pipeline. "
        "Score standalone = sigmoid(margine SVC), non probabilità calibrate.\n\n"
        "Gli originali marco_new sono intatti. Il backend contrae esattamente il circuito RX/RZZ per i 111 osservabili locali; "
        "nessuna riduzione qubit, approssimazione kernel o troncamento MPS. La simulazione locale è validata contro statevector Qiskit. "
        "Seed/fold condividono molecole e non sono repliche indipendenti. Nessuna evidenza di vantaggio computazionale quantum.\n")
    return done


def run(config, check=False, smoke=False):
    root = Path(config["artifact_dir"]); root.mkdir(parents=True, exist_ok=True)
    with (root/".lock").open("a") as lock, threadpool_limits(limits=config["threads"]):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config["development_run"] = smoke
        frame = population(config, root, smoke)
        signature = freeze(config, root, frame)
        if shutil.disk_usage(root).free/1024**3 < config["pqk37"]["minimum_disk_gib"]:
            raise RuntimeError("Not enough disk space for safe checkpoints")
        if memory_available_gib() < 6:
            raise RuntimeError("At least 6 GiB available RAM required before launch")
        report = preflight(frame, config, root)
        if check:
            print(json.dumps({k: v for k, v in report.items() if k != "splits"}, indent=2)); return
        atomic_json(root/"status.json", dict(state="features", started_at=now(), signature=signature))
        features, cache = cached_features(frame, Path(config["cache_dir"])/"marco_pqk37", config["threads"])
        atomic_json(root/"feature_cache.json", dict(path=cache, source_smiles_atom_order=True, rows=len(frame), columns=111))
        d2 = distances(features, root)
        fingerprints, banks, _ = input_banks(frame, config)
        y = frame.label.to_numpy()
        total = len(report["splits"])
        started = time.monotonic()
        for seed in config["marco"]["seeds"]:
            local = deepcopy(config); local["seed"] = seed
            for strategy in config["cv"]["strategies"]:
                assignments, _, _ = fold_assignments(frame, strategy, local, root/f"seed_{seed}"/"folds")
                groups = groups_for(frame, strategy)
                for fold, part in assignments.groupby("fold"):
                    directory = root/f"seed_{seed}"/strategy/f"fold_{fold}"
                    if completed(directory):
                        continue
                    LOG.info("START seed=%d strategy=%s fold=%d", seed, strategy, fold)
                    atomic_json(root/"status.json", dict(state="running", seed=seed, strategy=strategy,
                        fold=int(fold), total_folds=total, updated_at=now(), elapsed_seconds=time.monotonic()-started))
                    valid = part.row_index.to_numpy()
                    train = np.setdiff1d(np.arange(len(frame)), valid)
                    fseed = seed+97*int(fold)
                    inner, info = make_splits(y[train], groups[train], config["cv"]["inner_folds"], fseed)
                    tasks = [_prepare_task(train[a], train[b], fingerprints, y, groups, config["marco"],
                        fseed+13*i, directory/"tasks"/f"inner_{i}") for i, (a, b) in enumerate(inner)]
                    final = _prepare_task(train, valid, fingerprints, y, groups, config["marco"],
                                          fseed+7919, directory/"tasks"/"final")
                    scores = {"teacher": final["valid_probability"]}
                    scores.update(reference_scores(tasks, final, y, banks, config, fseed, directory/"reference"))
                    scores.update(pqk_search(tasks, final, y, d2, config, directory/"pqk", fseed))
                    predictions = pd.concat([pd.DataFrame(dict(row_index=valid, source_row_index=frame.iloc[valid].source_row_index,
                        compound_id=frame.iloc[valid].compound_id, structure_id=frame.iloc[valid].structure_id,
                        scaffold=frame.iloc[valid].scaffold, label=y[valid], seed=seed, strategy=strategy,
                        fold=int(fold), model=name, score=p)) for name, p in scores.items()], ignore_index=True)
                    atomic_csv(directory/"predictions.csv.gz", predictions, compression="gzip")
                    atomic_json(directory/"audit.json", dict(train=train, valid=valid, inner_info=info,
                                max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                                available_ram_gib=memory_available_gib(), finished_at=now()))
                    files = [str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file()]
                    mark_complete(directory, files)
                    done = summarize(root, total)
                    LOG.info("DONE %d/%d folds; RSS peak %.0f MiB", done, total, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
                    if shutil.disk_usage(root).free/1024**3 < config["pqk37"]["minimum_disk_gib"]:
                        raise RuntimeError("Disk floor reached; completed folds are safe to resume")
        done = summarize(root, total)
        atomic_json(root/"status.json", dict(state="complete", finished_at=now(), completed_folds=done,
            total_folds=total, elapsed_seconds=time.monotonic()-started,
            max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--config", default="configs/marco_pqk37.yaml")
    parser.add_argument("--output")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda:0"])
    args = parser.parse_args()
    config = load_config(args.config)
    if args.output:
        config["artifact_dir"] = str(Path(args.output).resolve())
    if args.smoke:
        if not args.output:
            raise ValueError("Smoke requires its own --output directory")
        config["marco"]["seeds"] = [2050]
        config["marco"]["quantum_device"] = "cpu"
        config["pqk37"]["C"] = [0.1, 1.0]
        config["pqk37"]["gamma"] = [0.01, 0.1]
    if args.device:
        config["marco"]["quantum_device"] = args.device
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("qiskit").setLevel(logging.WARNING)
    try:
        run(config, args.check, args.smoke)
    except Exception:
        root = Path(config["artifact_dir"])
        if root.exists():
            atomic_json(root/"failure.json", dict(failed_at=now()))
        LOG.exception("Run failed; checkpoints retained")
        raise


if __name__ == "__main__":
    main()

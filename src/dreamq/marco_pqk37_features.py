"""Execution adapters for the untouched files in marco_new.

No circuit, atom order, angles, or observables are changed. CircuitLayout bridges
Marco's apply_layout(circuit) call to Qiskit's documented list-of-wires API;
EstimatorAdapter bridges PubResult.data.evs to the .evs attribute it expects.
"""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import importlib
import sys
import time

import numpy as np
from rdkit import Chem
from dreamq.utils import digest, file_digest
from dreamq.residual_quantum_kernel.checkpoints import atomic_json

ROOT = Path(__file__).resolve().parents[2]


def originals():
    location = str(ROOT / "marco_new")
    if location not in sys.path:
        sys.path.insert(0, location)
    return (importlib.import_module("molecular_encodings"),
            importlib.import_module("projected_quantum_kernel"))


class CircuitLayout(list):
    def __init__(self, circuit):
        self.circuit = circuit
        self.num_qubits = circuit.num_qubits
        super().__init__(circuit.layout.final_index_layout() if circuit.layout else range(self.num_qubits))


class EstimatorAdapter:
    def __init__(self, estimator):
        self.estimator = estimator

    def run(self, pubs):
        result = self.estimator.run([(c.circuit, obs) for c, obs in pubs]).result()
        values = [SimpleNamespace(evs=p.data.evs, metadata=p.metadata) for p in result]
        return SimpleNamespace(result=lambda: values)


class SingleLayerExactEstimator:
    """Exact contraction of local Pauli observables for RX then commuting RZZ.

    With t_i the RX angles and p_ij the RZZ angles,
      <Z_i> = cos(t_i)
      <X_i> + i<Y_i> = -i sin(t_i) prod_j(cos(p_ij)+i cos(t_j)sin(p_ij)).
    This contracts the original circuit, without changing its gates or angles.
    Unsupported gates, ordering or nonlocal observables fail explicitly.
    """
    def run(self, pubs):
        results = []
        for circuit, observables in pubs:
            n = circuit.num_qubits
            theta = np.zeros(n)
            edges = []
            phases_started = False
            for instruction in circuit.data:
                gate = instruction.operation
                wires = [circuit.find_bit(q).index for q in instruction.qubits]
                if gate.name == "rx" and not phases_started:
                    theta[wires[0]] += float(gate.params[0])
                elif gate.name == "rzz":
                    phases_started = True
                    edges.append((*wires, float(gate.params[0])))
                else:
                    raise ValueError(f"Unsupported gate/order in exact contraction: {gate.name}")
            transverse = -1j*np.sin(theta).astype(complex)
            z = np.cos(theta)
            # Aggregate commuting rotations on the same pair before contraction.
            couplings = {}
            for i, j, angle in edges:
                key = tuple(sorted((i, j)))
                couplings[key] = couplings.get(key, 0.)+angle
            for (i, j), angle in couplings.items():
                transverse[i] *= np.cos(angle)+1j*z[j]*np.sin(angle)
                transverse[j] *= np.cos(angle)+1j*z[i]*np.sin(angle)
            values = {"X": transverse.real, "Y": transverse.imag, "Z": z}
            expectations = []
            for observable in observables:
                expectation = 0j
                for label, coefficient in observable.to_list():
                    support = [(n-1-i, p) for i, p in enumerate(label) if p != "I"]
                    if len(support) != 1:
                        raise ValueError("Exact contraction supports single-qubit XYZ only")
                    wire, pauli = support[0]
                    expectation += coefficient*values[pauli][wire]
                if abs(expectation.imag) > 1e-10:
                    raise ValueError("Non-Hermitian observable")
                expectations.append(expectation.real)
            results.append(SimpleNamespace(data=SimpleNamespace(evs=np.array(expectations)),
                           metadata={"method": "exact_local_pauli_contraction"}))
        return SimpleNamespace(result=lambda: results)


def backend(method="matrix_product_state", threads=2):
    from qiskit_aer import AerSimulator
    options = dict(method=method, device="CPU", precision="double",
                   max_parallel_threads=threads, max_parallel_experiments=1,
                   max_memory_mb=4096, seed_simulator=2050)
    if method == "matrix_product_state":
        options.update(matrix_product_state_truncation_threshold=0.,
                       matrix_product_state_max_bond_dimension=None)
    return AerSimulator(**options)


def circuit_for(smiles, qubits=37):
    enc, _ = originals()
    cm = enc.coulomb_matrix(smiles, add_hydrogens=False)
    if len(cm) > qubits:
        raise ValueError(f"{len(cm)} atoms exceed the original {qubits}-qubit budget")
    return enc.matrix_to_circuit(cm, num_qubits=qubits, entangling_layer="rzz",
        n_atom_to_qubit=1, interleaved="rzz", reverse_bits=True, n_layers=1)


def projector(method="matrix_product_state", threads=2):
    from qiskit_aer.primitives import EstimatorV2
    from qiskit.transpiler import generate_preset_pass_manager
    simulator = backend("matrix_product_state" if method == "local_exact" else method, threads)
    raw = (SingleLayerExactEstimator() if method == "local_exact" else
           EstimatorV2.from_backend(simulator, options={"default_precision": 0.}))
    estimator = EstimatorAdapter(raw)
    return generate_preset_pass_manager(0, simulator), estimator


def project(smiles, qubits, execution):
    _, pqk = originals()
    manager, estimator = execution
    circuit = manager.run(circuit_for(smiles, qubits))
    return pqk.pqk_simulated([CircuitLayout(circuit)], estimator=estimator)[0]


def cached_features(frame, cache_dir, threads=2):
    import qiskit, qiskit_aer
    source = {p.name: file_digest(p) for p in (ROOT / "marco_new").glob("*.py")}
    signature = dict(sources=source, qiskit=qiskit.__version__, aer=qiskit_aer.__version__,
                     adapter=file_digest(__file__), method="local_exact", qubits=37,
                     atom_order="source_smiles")
    root = Path(cache_dir) / digest(signature)
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root / "signature.json", signature)
    # Adding six idle low-index qubits leaves Marco's original 31 active-wire
    # observables unchanged; Pauli label order places each extra block last.
    # Accept an old cache only when every implementation/version key matches.
    old_signature = dict(sources=source, qiskit=qiskit.__version__, aer=qiskit_aer.__version__,
        adapter=file_digest(ROOT / "src/dreamq/marco_pqk_features.py"), method="local_exact",
        qubits=31, atom_order="source_smiles")
    old_root = Path(cache_dir).parent / "marco_pqk31" / digest(old_signature)
    reuse = old_root.is_dir()
    values = np.empty((len(frame), 111))
    execution = projector("local_exact", threads=threads)
    started = time.monotonic()
    checked, reused = 0, 0
    for i, smiles in enumerate(frame.smiles):
        key = hashlib.sha256(smiles.encode()).hexdigest()
        path = root / f"{key}.npy"
        if path.exists():
            value = np.load(path, allow_pickle=False)
        else:
            old_path = old_root / f"{key}.npy"
            if reuse and old_path.is_file() and Chem.MolFromSmiles(smiles).GetNumAtoms() <= 31:
                previous = np.load(old_path, allow_pickle=False)
                if previous.shape != (93,) or not np.isfinite(previous).all():
                    raise ValueError(f"Invalid previous cache: {old_path}")
                value = np.concatenate([previous[:31], np.zeros(6), previous[31:62],
                                        np.zeros(6), previous[62:], np.ones(6)])
                if checked < 12:
                    direct = project(smiles, 37, execution)
                    if not np.allclose(value, direct, atol=1e-10, rtol=0):
                        raise ValueError("37-qubit direct calculation disagrees with 31-qubit cache")
                    checked += 1
                reused += 1
            else:
                value = project(smiles, 37, execution)
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, value, allow_pickle=False)
            tmp.replace(path)
        if value.shape != (111,) or not np.isfinite(value).all() or np.max(abs(value)) > 1+1e-8:
            raise ValueError(f"Invalid projected observables at row {i}")
        values[i] = value
        if i % 100 == 0 or i+1 == len(frame):
            atomic_json(root / "status.json", dict(rows_done=i+1, rows=len(frame),
                        elapsed_seconds=time.monotonic()-started))
            print(f"PQK features {i+1}/{len(frame)} elapsed={time.monotonic()-started:.1f}s", flush=True)
    atomic_json(root / "reuse_audit.json", dict(source=str(old_root), reused=reused,
                directly_verified=checked, additional_qubits=6))
    return values, str(root)

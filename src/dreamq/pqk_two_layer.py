"""Exact local-observable simulation of Marco's unchanged two-layer circuit."""
from pathlib import Path
import hashlib
import time
import numpy as np
from dreamq.marco_pqk37_features import originals, ROOT
from dreamq.residual_quantum_kernel.checkpoints import atomic_json
from dreamq.utils import digest, file_digest


def circuit_for(smiles, qubits=37):
    enc, _ = originals()
    cm = enc.coulomb_matrix(smiles, add_hydrogens=False)
    if len(cm) > qubits:
        raise ValueError('Molecule exceeds qubit budget')
    return enc.matrix_to_circuit(cm, num_qubits=qubits, entangling_layer='rzz',
        n_atom_to_qubit=1, interleaved='rzz', reverse_bits=True, n_layers=2)


def local_exact(circuit):
    """Contract two RX/RZZ layers within each observable's two-hop cone.

    Gates outside the cone cancel when evolving the observable backwards.
    No truncation or stochastic approximation is used.
    """
    n = circuit.num_qubits
    layers = []
    rx, zz = [], []
    for item in circuit.data:
        name = item.operation.name
        wires = [circuit.find_bit(q).index for q in item.qubits]
        if name == 'rx':
            if zz:
                layers.append((rx, zz)); rx, zz = [], []
            rx.append((wires[0], float(item.operation.params[0])))
        elif name == 'rzz':
            zz.append((wires[0], wires[1], float(item.operation.params[0])))
        else:
            raise ValueError(f'Unsupported instruction: {name}')
    layers.append((rx, zz))
    if len(layers) != 2 or any(not r for r, z in layers):
        raise ValueError('Exactly two RX/RZZ layers required')
    edges = {(min(a,b), max(a,b)) for _, zz in layers for a,b,_ in zz}
    adjacent = [set() for _ in range(n)]
    for a,b in edges:
        adjacent[a].add(b); adjacent[b].add(a)
    out = np.zeros((3,n)); out[2,:] = 1.
    for target in range(n):
        if not any(w==target for layer,_ in layers for w,_ in layer):
            continue
        first = adjacent[target] | {target}
        support = sorted(first | set().union(*(adjacent[i] for i in first)))
        if len(support)>16:
            raise ValueError(f'Causal cone too large: {len(support)}')
        mapping = {q:i for i,q in enumerate(support)}
        indices = np.arange(1 << len(support), dtype=np.int64)
        signs = [1.-2.*((indices >> i)&1) for i in range(len(support))]
        state = np.zeros(len(indices), dtype=np.complex128); state[0] = 1.
        for rotations, interactions in layers:
            for wire, angle in rotations:
                if wire in mapping:
                    flip = indices ^ (1 << mapping[wire])
                    state = np.cos(angle/2)*state - 1j*np.sin(angle/2)*state[flip]
            for a,b,angle in interactions:
                if a in mapping and b in mapping:
                    state *= np.exp(-.5j*angle*signs[mapping[a]]*signs[mapping[b]])
        t = mapping[target]
        flip = indices ^ (1 << t)
        out[0,n-1-target] = np.vdot(state,state[flip]).real
        out[1,n-1-target] = np.vdot(state,-1j*signs[t]*state[flip]).real
        out[2,n-1-target] = np.vdot(state,signs[t]*state).real
    # Idle wire Z=1; active entries assigned in Qiskit Pauli-label order.
    return out.ravel()


def features(frame, cache_dir):
    import qiskit
    root=Path(cache_dir)/digest({'source': file_digest(__file__), 'qiskit':qiskit.__version__,
        'originals': {p.name:file_digest(p) for p in (ROOT/'marco_new').glob('*.py')}, 'qubits':37,'layers':2})
    root.mkdir(parents=True,exist_ok=True)
    result=np.empty((len(frame),111)); started=time.monotonic()
    for i,smiles in enumerate(frame.smiles):
        path=root/(hashlib.sha256(smiles.encode()).hexdigest()+'.npy')
        if path.exists(): v=np.load(path,allow_pickle=False)
        else:
            v=local_exact(circuit_for(smiles)); tmp=path.with_suffix('.tmp.npy')
            np.save(tmp,v,allow_pickle=False);tmp.replace(path)
        if v.shape!=(111,) or not np.isfinite(v).all() or max(abs(v))>1+1e-8:
            raise ValueError('Invalid feature cache')
        result[i]=v
        if i%100==0 or i+1==len(frame):
            atomic_json(root/'status.json',dict(done=i+1,total=len(frame),seconds=time.monotonic()-started))
            print(f'PQK 2-layer {i+1}/{len(frame)} time={time.monotonic()-started:.1f}s',flush=True)
    return result,str(root)

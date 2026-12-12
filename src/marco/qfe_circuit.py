from collections.abc import Sequence
from itertools import permutations
from typing import Tuple, List

import numpy as np
from numpy import dtype, ndarray
from sklearn.feature_selection import mutual_info_regression

from qiskit.circuit import ParameterVector, Parameter, QuantumCircuit
from qiskit.circuit import ParameterExpression
from qiskit.circuit import (
    QuantumRegister,
    Qubit,
)

QubitSpecifier = Qubit | QuantumRegister | int | slice | Sequence[Qubit | int]
ParameterValueType = ParameterExpression | float


def rzy_gate(qc: QuantumCircuit, theta: ParameterValueType, qubit_0: QubitSpecifier, qubit_1: QubitSpecifier, label: str | None = None) -> None:
    """
    Adds RZY gate inplace
    """
    qc.rx(np.pi / 2, qubit_1, label)
    qc.cx(qubit_0, qubit_1)
    qc.rz(theta, qubit_1, label)
    qc.cx(qubit_0, qubit_1)
    qc.rx(-np.pi / 2, qubit_1, label)

def feature_extraction_circuit(qubits: int,  coupling_map: List[Tuple[int,int]]| None = None, couplings: ParameterVector | np.ndarray | List[float] |None = None, alpha: ParameterValueType | None = None) -> \
tuple[QuantumCircuit, ParameterVector, ParameterVector | ndarray | list[
    float | int], ParameterValueType]:
    """Create feature extraction circuit"""
    # Default to circular, linear mapping

    if coupling_map is None:
        coupling_map = [(a, (a + 1)) for a in range(qubits - 1)]+[(0, qubits-1)]
    else:
        for corr in coupling_map:
            if corr[0] > corr[1]:
                raise ValueError(f"coupling_map requires edges (i, j) where i<j. Found {corr}")
            if max(corr) >= qubits or min(corr) < 0:
                raise ValueError(f"coupling_map edges out of bounds for n_qubits = {qubits}. Found {corr}")

    if couplings is None:
        couplings = ParameterVector('J', len(coupling_map))
    if len(couplings) != len(coupling_map):
        raise ValueError(
            f'coupling_map and couplings must have same length. Found {len(couplings)} coupling values and {len(coupling_map)} edges')



    if alpha is None:
        alpha = Parameter('α')

    features = ParameterVector('x', qubits)
    qc = QuantumCircuit(qubits)

    for q in range(qubits):
        qc.h(q)
        qc.ry(-features[q] * 4.0 * alpha, q)

    # Add ZY
    for edge, corr in zip(coupling_map, couplings):
        rzy_gate(qc, -corr * 4.0 * alpha, edge[0], edge[1])

    # Add YZ
    for edge, corr in zip(coupling_map, couplings):
        rzy_gate(qc, -corr * 4.0 * alpha, edge[1], edge[0])

    return qc, features, couplings, alpha


#If we want higher order features this needs to be changed.
#Generates a symmetric matrix with a zero diagonal
def mi_matrix(data: np.ndarray, random_state: int = 2035) -> np.ndarray:

    if data.ndim < 2:
        data = data.reshape(1,-1)
    n_columns = data.shape[1]
    mi = np.zeros((n_columns, n_columns))
    variable = np.std(data, axis=0) > 1e-12

    for i in range(n_columns-1):
        for j in range(i+1, n_columns):
            if not (variable[i] and variable[j]):
                continue
            mi_data = mutual_info_regression(data[:, j].reshape(-1,1), data[:, i], discrete_features=False, random_state=random_state)
            mi[i, j] = mi[j , i] = mi_data[0]

    return mi


def get_alphas_list(test_data: np.ndarray, correlation: np.ndarray, hx: np.ndarray | None = None, lambda_schedule: float = 1.0) -> np.ndarray:
    if test_data.ndim != 2:
        raise ValueError(f"Test Data is not a matrix. If using a single sample use reshape(-1, 1).")
    num_qubits = correlation.shape[1]
    if num_qubits != test_data.shape[1]:
        raise ValueError(
            f"Test Data features not compatible with correlation matrix. Found {test_data.shape[1]} features and {num_qubits} correlations.")

    if hx is None:
        hx = -np.ones(num_qubits)
    elif hx.shape[0] != num_qubits:
        raise ValueError(
            f"Hx vector not compatible with features. Found {hx.shape[0]} features and {num_qubits} features.")
    #Hb is Zero since the initial hamiltonian of the counteradiabatic paper is only sigma_x. This is not used
    # but is kept here as a reminder
    # For more info: Bias-field digitized counterdiabatic quantum optimization - Supplementary Information
    hb = 0
    hx_sq = hx ** 2
    hz_sq = test_data ** 2
    hb_sq = hb ** 2
    corr_sq = correlation ** 2

    #TODO: J deve avere diag 0 e simmetrica

    A = (4 * np.matmul(hz_sq, hx_sq) +
              4 * np.matmul(corr_sq, hx_sq).sum())

    B = (16 * np.matmul(hz_sq, hx_sq ** 2) +
             48 * (np.outer(hx_sq, hx_sq) * correlation).sum() +
             16 * np.matmul(corr_sq, hx_sq ** 2).sum() +
             16 * np.matmul(corr_sq, hx_sq * hb_sq).sum() +
             16 * np.matmul(hz_sq, (hb_sq * hx_sq)))

    # C is zero if hb is zero. Needs to be changed if bias integration is required
    # For more info: Bias-field digitized counterdiabatic quantum optimization - Supplementary Information
    C = 0

    U = np.triu(corr_sq, k=1)
    D = (96 * (hx_sq * (U.sum(axis=1) ** 2 - (U ** 2).sum(axis=1)) / 2 + hx_sq * U.sum(axis=0) * U.sum(axis=1) + hx_sq * (U.sum(axis=0) ** 2 - (U ** 2).sum(axis=0)) / 2).sum() +
              96 * np.matmul(hx_sq * hz_sq, corr_sq).sum(axis = 1) +
              16 * np.matmul((hz_sq ** 2), hx_sq) +
              16 * np.matmul(corr_sq ** 2, hx_sq).sum())



    denominator = B * (1 - lambda_schedule) ** 2 + C * lambda_schedule * (1 - lambda_schedule) + D * lambda_schedule ** 2
    # A zero input with no selected couplings has a vanishing Hamiltonian.
    return np.divide(-A, denominator, out=np.zeros_like(A), where=denominator != 0)


def get_chains(n: int) -> List[List[int]]:
    """

    Returns a list of all possible chains of length n.
    The total number of possible chains is (n-1)!/2

    :param n: chain length
    :return: set of all permutations without symmetric or rotated permutations
    """
    if n < 2:
        raise ValueError(f"n must be greater than 1.")

    return [[0]+list(p) for p in permutations(range(1,n)) if p[0]<=p[-1] ]

def get_couplings(chain: List[int]) -> List[Tuple[int, int]]:

    return [(chain[i],chain[(i+1)]) for i in range (len(chain)-1)] + [(chain[0], chain[-1])]


def maximum_information_ring(correlation):
    """Exact maximum-weight Hamiltonian ring, avoiding factorial enumeration at 12.

    Preserve the original ordering/tie rule through eight qubits. Above eight,
    Held-Karp dynamic programming costs O(n**2 * 2**n) time and O(n * 2**n) memory.
    """
    n = len(correlation)
    if not 3 <= n <= 16:
        raise ValueError("Exact ring search supports 3 to 16 coordinates")
    if n <= 8:
        candidates = np.asarray([get_couplings(chain) for chain in get_chains(n)])
        scores = correlation[candidates[:, :, 0], candidates[:, :, 1]].sum(axis=1)
        return candidates[np.argmax(scores)]
    states = {(1 << (j-1), j): (float(correlation[0, j]), (0, j)) for j in range(1, n)}
    full = (1 << (n-1))-1
    for mask in range(1, full+1):
        for last in range(1, n):
            current = states.get((mask, last))
            if current is None:
                continue
            score, path = current
            for nxt in range(1, n):
                bit = 1 << (nxt-1)
                if mask & bit:
                    continue
                key = (mask | bit, nxt)
                candidate = (score+float(correlation[last, nxt]), path+(nxt,))
                previous = states.get(key)
                if previous is None or candidate[0] > previous[0] or (
                        candidate[0] == previous[0] and candidate[1] < previous[1]):
                    states[key] = candidate
    best = min(((-score-float(correlation[last, 0]), path)
                for (mask, last), (score, path) in states.items() if mask == full))
    path = best[1]
    if path[1] > path[-1]:
        path = (0,)+tuple(reversed(path[1:]))
    return np.asarray(get_couplings(path))



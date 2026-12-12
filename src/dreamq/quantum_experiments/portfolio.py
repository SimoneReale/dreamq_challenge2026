"""Bounded local QUBO portfolio comparisons, including an actual QAOA simulator.

All solvers optimize the identical label-free objective and local feasible set.
QAOA uses cost phases and transverse-field mixers, finite measurement shots,
and a reported incumbent fallback. Exact search is a reference, not a QPU.
"""
from itertools import combinations
import numpy as np

from .reranking import stable_order


def objective(bits, linear, pair):
    bits = np.asarray(bits)
    return float(linear @ bits + .5*bits @ pair @ bits)


def exact(linear, pair, count):
    best, best_value = None, -np.inf
    for indices in combinations(range(len(linear)), count):
        bits = np.zeros(len(linear), dtype=int)
        bits[list(indices)] = 1
        value = objective(bits, linear, pair)
        if value > best_value + 1e-12:
            best, best_value = bits, value
    return best


def greedy(linear, pair, initial):
    best = initial.copy()
    while True:
        improvement, choice = 1e-12, None
        for i in np.flatnonzero(best):
            for j in np.flatnonzero(1-best):
                candidate = best.copy(); candidate[i] = 0; candidate[j] = 1
                delta = objective(candidate, linear, pair)-objective(best, linear, pair)
                if delta > improvement:
                    improvement, choice = delta, candidate
        if choice is None:
            return best
        best = choice


def anneal(linear, pair, initial, steps, seed):
    rng = np.random.default_rng(seed)
    current = best = initial.copy()
    for step in range(steps):
        candidate = current.copy()
        i, j = rng.choice(np.flatnonzero(current)), rng.choice(np.flatnonzero(1-current))
        candidate[i] = 0; candidate[j] = 1
        delta = objective(candidate, linear, pair)-objective(current, linear, pair)
        temperature = max(.001, .25*(1-step/max(steps, 1)))
        if delta >= 0 or rng.random() < np.exp(delta/temperature):
            current = candidate
        if objective(current, linear, pair) > objective(best, linear, pair)+1e-12:
            best = current.copy()
    return best


def qaoa_distribution(linear, pair, count, gamma, beta, layers=1):
    n = len(linear)
    if not 1 <= n <= 16:
        raise ValueError('Exact QAOA simulation is bounded to 16 binary variables')
    states = np.arange(2**n)
    bits = ((states[:, None] >> np.arange(n)) & 1).astype(float)
    rewards = bits @ linear + .5*np.einsum('bi,ij,bj->b', bits, pair, bits)
    penalty = 1+np.abs(linear).sum()+np.abs(pair).sum()/2
    costs = -rewards + penalty*(bits.sum(axis=1)-count)**2
    # Positive scalar normalization changes the gamma convention, not the optimum.
    costs /= penalty
    state = np.ones(2**n, dtype=complex)/np.sqrt(2**n)
    for _ in range(layers):
        state *= np.exp(-1j*gamma*costs)
        for wire in range(n):
            block = state.reshape(-1, 2, 2**wire)
            low, high = block[:, 0].copy(), block[:, 1].copy()
            block[:, 0] = np.cos(beta)*low-1j*np.sin(beta)*high
            block[:, 1] = np.cos(beta)*high-1j*np.sin(beta)*low
    probabilities = np.abs(state)**2
    probabilities /= probabilities.sum()
    return bits.astype(int), probabilities


def qaoa(linear, pair, count, initial, settings, seed):
    rng = np.random.default_rng(seed)
    best = initial.copy()
    feasible_shots = 0
    history = []
    for gamma in settings['gammas']:
        for beta in settings['betas']:
            bits, probabilities = qaoa_distribution(linear, pair, count, gamma, beta,
                                                   settings['layers'])
            draws = rng.choice(len(bits), size=settings['shots'], p=probabilities)
            feasible = bits[draws][bits[draws].sum(axis=1) == count]
            feasible_shots += len(feasible)
            for candidate in feasible:
                if objective(candidate, linear, pair) > objective(best, linear, pair)+1e-12:
                    best = candidate.copy()
            history.append({'gamma':gamma, 'beta':beta, 'feasible_shots':len(feasible),
                            'best_reward':objective(best, linear, pair)})
    return best, {'shots_per_setting':settings['shots'], 'feasible_shots':feasible_shots,
                  'incumbent_retained':bool(np.array_equal(best, initial)), 'search':history}


def select_portfolios(scores, similarity, ids, entities, budget, diversity, settings, seed):
    if budget < 1 or diversity < 0:
        raise ValueError('Positive budget and nonnegative diversity required')
    scores, similarity = np.asarray(scores), np.asarray(similarity)
    order = stable_order(scores, ids)
    unique, seen = [], set()
    for index in order:
        if entities[index] not in seen:
            unique.append(index); seen.add(entities[index])
    order = np.asarray(unique, dtype=int)
    effective = min(budget, len(order))
    replacements = min(settings['swap_size'], effective, len(order)-effective)
    if replacements < 1:
        return {name:order[:effective] for name in ('score', 'greedy', 'annealing', 'exact', 'qaoa')}, {
            'effective_budget':effective, 'budget_reduced':effective < budget,
            'variables':0, 'reason':'No feasible local swap', 'solver_audit':{}}
    fixed = order[:effective-replacements]
    local = order[effective-replacements:effective+replacements]
    linear = scores[local] - diversity*similarity[np.ix_(local, fixed)].sum(axis=1)
    pair = -diversity*similarity[np.ix_(local, local)].copy()
    np.fill_diagonal(pair, 0)
    initial = np.r_[np.ones(replacements, dtype=int), np.zeros(replacements, dtype=int)]
    quantum, qaudit = qaoa(linear, pair, replacements, initial, settings['qaoa'], seed)
    solutions = {'score':initial, 'greedy':greedy(linear, pair, initial),
                 'annealing':anneal(linear, pair, initial, settings['annealing_steps'], seed),
                 'exact':exact(linear, pair, replacements), 'qaoa':quantum}
    optimum = objective(solutions['exact'], linear, pair)
    constant = float(scores[fixed].sum()-diversity*np.triu(similarity[np.ix_(fixed, fixed)], 1).sum())
    audit = {'effective_budget':effective, 'budget_reduced':effective < budget,
             'variables':len(local), 'fixed_indices':fixed, 'local_indices':local,
             'objective':'sum(score) - diversity * sum(pairwise Tanimoto)',
             'qaoa':qaudit, 'solver_audit':{name:{'reward':constant+objective(bits, linear, pair),
                        'optimality_gap':max(0., optimum-objective(bits, linear, pair))}
                        for name, bits in solutions.items()}}
    return {name:np.r_[fixed, local[np.flatnonzero(bits)]] for name, bits in solutions.items()}, audit

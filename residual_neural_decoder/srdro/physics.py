"""Exact d=3 pure-Z rotated surface-code model (no compiled decoder required).

Parity labels are logical-Z relative to a physical logical-X operator. All
stochastic Z and ZZ mechanisms are independently sampled; overlapping mechanisms
combine by XOR. Model configurations use *disjoint* ZZ supports.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import numpy as np

CHECKS = np.array([
    [0,1,1,0,0,0,0,0,0],
    [1,1,0,1,1,0,0,0,0],
    [0,0,0,0,1,1,0,1,1],
    [0,0,0,0,0,0,1,1,0],
], dtype=np.uint8)
LOGICAL_X = np.array([1,0,0,1,0,0,1,0,0], dtype=np.uint8)
P = 0.14
PAIR_RATE = 0.13
HISTORY = 8
ROUNDS = 14

@dataclass(frozen=True)
class Study:
    name: str
    edges: tuple[tuple[tuple[int, int], ...], ...]
    labels: tuple[str, ...]
    pi0: tuple[float, ...]
    scenarios: dict[str, tuple[float, ...]]


def study(name='alias'):
    aliases = (
        ((0, 3), (5, 8)),
        ((0, 1), (2, 5), (4, 7)),
        ((0, 1), (3, 4), (5, 8), (6, 7)),
        ((0, 1), (3, 4), (6, 7)),
    )
    equal_count = (
        ((7, 8), (0, 3), (2, 5)),
        ((7, 8), (1, 4), (3, 6)),
        aliases[2], aliases[3],
    )
    general = (
        ((0, 3), (1, 4), (2, 5)),
        ((0, 1), (3, 4), (5, 8), (6, 7)),
        ((0, 4), (1, 5), (3, 7)),
        ((0, 1), (3, 4), (6, 7)),
    )
    hard_alias = (
        ((0, 3), (1, 2), (4, 5)),       # Rare hard-to-match, large exact MWPM-to-Bayes headroom
        ((0, 3), (1, 2), (5, 8)),       # Same individual check responses as rare, different logical response
        ((0, 1), (2, 5), (4, 7)),       # Matched 3-pair H/V control
        ((3, 6), (4, 5), (7, 8)),       # Matched 3-pair H/V control
    )
    hard_four = (
        ((0, 3), (1, 2), (4, 5), (6, 7)), # Four-pair hard topology
        ((0, 3), (1, 2), (5, 8), (6, 7)), # Four-pair same individual responses
        ((0, 1), (2, 5), (3, 6), (7, 8)),
        ((0, 3), (1, 4), (2, 5), (6, 7)),
    )
    # Experimental, physically selected stress family: source-vs-rare logical
    # decision conflict with equal single-check firing rates.
    flip_adj3 = (
        ((0,3),(1,2),(4,5)),
        ((1,2),(3,4),(7,8)),
        ((0,1),(2,5),(4,7)),
        ((3,6),(4,5),(7,8)),
    )
    # Independent topology replication, selected using physical tables only.
    flip_adj3b = (
        ((3,4),(5,8),(6,7)),
        ((0,1),(4,5),(6,7)),
        ((0,1),(2,5),(4,7)),
        ((3,6),(4,5),(7,8)),
    )
    flip_adj3c = (
        ((0,3),(1,2),(4,7)),
        ((1,2),(3,4),(5,8)),
        ((0,1),(2,5),(4,7)),
        ((3,6),(4,5),(7,8)),
    )
    if name not in ('alias', 'equal_count', 'general', 'hard_alias', 'hard_four', 'flip_adj3','flip_adj3b','flip_adj3c'):
        raise ValueError(f'Unknown study: {name}')
    if name == 'general':
        pi0 = (.03,.57,.25,.15)
        scenarios = {
            'rare_shift': (.87,.03,.06,.04),
            'moderate_shift': (.61,.13,.16,.10),
            'other_shift': (.06,.11,.76,.07),
            'source': pi0,
        }
        edges = general
    else:
        pi0 = (.03,.84,.09,.04)
        scenarios = {
            'rare_shift': (.87,.06,.04,.03),
            'moderate_shift': (.55,.35,.07,.03),
            'other_shift': (.05,.10,.80,.05),
            'source': pi0,
        }
        edges = {'alias': aliases, 'equal_count': equal_count, 'hard_alias': hard_alias, 'hard_four': hard_four,'flip_adj3':flip_adj3,'flip_adj3b':flip_adj3b,'flip_adj3c':flip_adj3c}[name]
    labels = (('rare_hv_hard', 'common_hv_aliased', 'hv_distractor_a', 'hv_distractor_b')
              if name in ('hard_alias','hard_four','flip_adj3','flip_adj3b','flip_adj3c')
              else ('rare_vertical', 'common_mixed', 'mixed_distractor','horizontal_distractor'))
    return Study(name, edges, labels, pi0, scenarios)


def mechanism_table(edges, p=P, pair_rate=PAIR_RATE):
    """Return exact P(syndrome∈0..15,logical∈0..1) with total mass 1."""
    degree = np.zeros(9, dtype=np.int64)
    unique = set()
    for i,j in edges:
        if not (0 <= i < 9 and 0 <= j < 9 and i != j):
            raise ValueError('Pair endpoints must be distinct physical qubits')
        key = tuple(sorted((i,j)))
        if key in unique: raise ValueError('Duplicate correlated-fault mechanism')
        unique.add(key); degree[i] += 1; degree[j] += 1
    if np.any(degree > 1): raise ValueError('This exact marginal compensation supports <=1 pair/qubit')
    if not (0 < pair_rate < 0.5 and pair_rate <= p < 0.5):
        raise ValueError('Requires 0 < pair_rate <= marginal p < 1/2')
    single = np.where(degree == 1, (p-pair_rate)/(1-2*pair_rate),p)
    ids = np.arange(32)
    distribution = np.zeros(32, dtype=np.float64)
    distribution[0] = 1.0
    mechanisms = []
    for qubit, rate in enumerate(single):
        error = np.zeros(9, np.uint8); error[qubit] = 1
        mechanisms.append((error, float(rate)))
    for i,j in edges:
        error = np.zeros(9, np.uint8); error[[i,j]] = 1
        mechanisms.append((error, float(pair_rate)))
    for error, rate in mechanisms:
        syndrome = (CHECKS @ error) & 1
        logical = int((LOGICAL_X @ error) & 1)
        shift = int(syndrome @ (1 << np.arange(4))) + 16 * logical
        distribution = (1-rate) * distribution + rate * distribution[np.bitwise_xor(ids,shift)]
    table = distribution.reshape(2,16).T
    single_final = np.where(degree == 1,single*(1-pair_rate)+(1-single)*pair_rate,single)
    assert np.allclose(single_final,p,atol=1e-13)
    assert np.isclose(table.sum(),1,atol=1e-13)
    return table


def all_tables(s: Study):
    tables = np.stack([mechanism_table(e) for e in s.edges])
    return tables, hashlib.sha256(tables.tobytes()).hexdigest()


def responses(tables):
    """U: (four checks,K), Q: (adjacent pairs,four outcomes,K)."""
    if tables.ndim != 3 or tables.shape[1:] != (16,2):
        raise ValueError(f'Expected (K,16,2), received {tables.shape}')
    syndromes = tables.sum(axis=-1)
    bits = (np.arange(16)[:,None] >> np.arange(4)) & 1
    U = (syndromes @ bits).T
    pairs = [(a,b) for a in range(4) for b in range(a+1,4) if np.any(CHECKS[a]&CHECKS[b])]
    Q = np.zeros((len(pairs),4,len(tables)),dtype=np.float64)
    for e,(a,b) in enumerate(pairs):
        for x in (0,1):
            for y in (0,1):
                Q[e,2*x+y] = syndromes[:,(bits[:,a]==x)&(bits[:,b]==y)].sum(axis=1)
    assert np.allclose(Q.sum(axis=1),1)
    return U,Q,pairs


def encode_history(syndromes):
    """N episodes x T integer syndrome -> NT x 40 float32 features."""
    n,T=syndromes.shape
    bits = ((syndromes[:,:,None] >> np.arange(4)) & 1).astype(np.float32)
    out = np.zeros((n,T,HISTORY,5),np.float32)
    for lag in range(min(HISTORY,T)):
        out[:,lag:,HISTORY-1-lag,:4] = bits[:,:T-lag]
        out[:,lag:,HISTORY-1-lag,4] = 1.0
    return out.reshape(n*T,40)


def simulate(tables, n_episodes, seed, pi, alpha=.95, rounds=ROUNDS):
    """Return features, logical labels, latent state indices, raw syndromes.

    At deployment the latent state is available for evaluation only; it is never
    an input feature. The environment is initialized from its stationary mixture.
    """
    rng=np.random.default_rng(int(seed))
    pi=np.asarray(pi,dtype=np.float64)
    K=len(pi)
    assert len(tables)==K and np.all(pi>=0) and np.isclose(pi.sum(),1)
    states=np.empty((n_episodes,rounds),dtype=np.uint8)
    states[:,0]=rng.choice(K,size=n_episodes,p=pi)
    transition=alpha*np.eye(K)+(1-alpha)*pi[None,:]
    for t in range(1,rounds):
        p=transition[states[:,t-1]]
        states[:,t] = np.sum(rng.random(n_episodes)[:,None]>p.cumsum(axis=1),axis=1)
    labels=np.empty((n_episodes,rounds),dtype=np.uint8)
    syndrome=np.empty_like(labels)
    for k in range(K):
        loc=np.where(states==k)
        if len(loc[0]):
            outcome=rng.choice(32,len(loc[0]),p=tables[k].T.reshape(-1))
            labels[loc] = outcome//16
            syndrome[loc] = outcome%16
    return encode_history(syndrome),labels.reshape(-1),states.reshape(-1),syndrome


def make_mwpm_syndrome_lookup():
    """d=3 uniform-weight CSS shortest correction, exactly enumerated.

    This implements the minimum-weight solution of H_X * e=s. It is the
    uniform-edge-weight d=3 CSS matching decision, without compiled binaries.
    Tie resolution is deterministic by increasing physical error-mask integer.
    The method is deliberately correlation-unaware.
    """
    ids=np.arange(512,dtype=np.int32)
    bits=((ids[:,None]>>np.arange(9))&1).astype(np.uint8)
    syn=(bits @ CHECKS.T) & 1
    y=(bits @ LOGICAL_X) & 1
    s=syn @ (1<<np.arange(4))
    weight=bits.sum(axis=1)
    lookup=np.empty(16,dtype=np.uint8)
    for syndrome in range(16):
        loc=np.flatnonzero(s==syndrome)
        winner=loc[np.argmin(weight[loc])]
        lookup[syndrome]=y[winner]
    return lookup


def parity_oracle(tables):
    """Single-round logical Bayes decision under each modeled noise regime."""
    return (tables[:,:,1]>tables[:,:,0]).astype(np.uint8)


def hmm_predict(tables, syndrome, pi, alpha, history=HISTORY):
    """Exact finite-history HMM marginalization for the declared physical states.

    This is a source-prior or target-informed *oracle diagnostic*, never a
    training method. The latent state is integrated out, not supplied.
    """
    n,steps=syndrome.shape
    K=len(pi)
    pi=np.asarray(pi,dtype=float)
    transition=alpha*np.eye(K)+(1-alpha)*pi[None,:]
    emit=tables.sum(axis=2)
    prediction=np.zeros((n,steps),dtype=np.uint8)
    for t in range(steps):
        begin=max(0,t-history+1)
        state=np.broadcast_to(pi,(n,K)).copy()
        for j in range(begin,t+1):
            if j>begin: state=state@transition
            state *= emit[:,syndrome[:,j]].T
            state /= np.maximum(state.sum(axis=1,keepdims=True),1e-300)
        cond=tables[:,syndrome[:,t],:].transpose(1,0,2)/np.maximum(emit[:,syndrome[:,t]].T[:,:,None],1e-300)
        posterior=np.sum(state[:,:,None]*cond,axis=1)
        prediction[:,t]=(posterior[:,1]>posterior[:,0]).astype(np.uint8)
    return prediction.reshape(-1)

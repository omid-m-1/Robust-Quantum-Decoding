"""Exact graph MWPM for rotated planar CSS phase errors using NetworkX blossom.

Every independent single-qubit Z fault corresponds to an edge between two X
stabilizers or an X stabilizer and the virtual rough boundary. Syndrome defects
are paired together or to unlimited boundary copies by min-weight perfect
matching. This is a genuine matching decoder for *independent-rate weights*;
it does not account for correlated ZZ mechanisms. Every correction is verified.

At large distances the Python solver is much slower than native PyMatching;
use the native backend on HPC for population LER d>=15.
"""
from functools import lru_cache
import numpy as np
import networkx as nx

class GraphMWPM:
    def __init__(self,code,p=.08):
        if not (0<p<.5):raise ValueError('0<p<.5 required')
        self.code=code
        self.boundary=code.m
        G=nx.Graph()
        G.add_nodes_from(range(code.m+1))
        self.edge_qubits={}
        for q,checks in enumerate(code.column_checks):
            if len(checks)==1:a,b=int(checks[0]),self.boundary
            elif len(checks)==2:a,b=map(int,checks)
            else:raise ValueError(f'qubit {q} has {len(checks)} X-checks; graph matching invalid')
            # Preserve one representative among weight-degenerate physical edges.
            key=tuple(sorted((a,b)))
            if key not in self.edge_qubits:self.edge_qubits[key]=q
            G.add_edge(a,b,weight=1.0)
        self.G=G
        self.paths=dict(nx.all_pairs_dijkstra_path(G,weight='weight'))
        self.distance=dict(nx.all_pairs_dijkstra_path_length(G,weight='weight'))
    @lru_cache(maxsize=100000)
    def _predict_packed(self,signature):
        defects=[i for i in range(self.code.m) if (signature>>i)&1]
        n=len(defects)
        if n==0:return bytes(self.code.n)
        # N real defects + N identical boundary copies allow arbitrary
        # number of matching endpoints to be absorbed by the boundary.
        G=nx.Graph();G.add_nodes_from(range(2*n))
        for i in range(n):
            for j in range(i+1,n):
                G.add_edge(i,j,weight=self.distance[defects[i]][defects[j]])
            for j in range(n,2*n):
                G.add_edge(i,j,weight=self.distance[defects[i]][self.boundary])
        for i in range(n,2*n):
            for j in range(i+1,2*n):G.add_edge(i,j,weight=0)
        matching=nx.algorithms.matching.min_weight_matching(G,weight='weight')
        assert len(matching)==n
        corr=np.zeros(self.code.n,np.uint8)
        for a,b in matching:
            if a>=n and b>=n:continue
            if a>=n:a,b=b,a
            va=defects[a];vb=defects[b] if b<n else self.boundary
            path=self.paths[va][vb]
            for u,v in zip(path[:-1],path[1:]):
                corr[self.edge_qubits[tuple(sorted((u,v)))]]^=1
        ss=np.asarray([(signature>>i)&1 for i in range(self.code.m)],np.uint8)
        if not np.array_equal(self.code.syndrome(corr),ss):
            raise AssertionError('MWPM produced syndrome-invalid correction')
        return corr.tobytes()
    def decode(self,syndrome):
        s=np.asarray(syndrome,np.uint8)
        signature=sum(int(v)<<i for i,v in enumerate(s))
        return np.frombuffer(self._predict_packed(signature),dtype=np.uint8).copy()
    def predict(self,syndromes):
        return np.asarray([self.code.logical_label(self.decode(s)) for s in syndromes],dtype=np.uint8)

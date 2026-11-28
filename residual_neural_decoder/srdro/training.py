"""Fair matched-data neural training. Methods differ only in adversarial weights."""
from __future__ import annotations
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(40,96),nn.ReLU(),
                               nn.Linear(96,96),nn.ReLU(),nn.Linear(96,2))

    def forward(self, x): return self.net(x)


class ResidualDecoder(nn.Module):
    """MWPM-anchored neural logical scorer, same for every objective.

    A fixed uniform-weight MWPM decision supplies a prior logit. The trainable
    correction is only applied if the learned posterior evidence overrules it.
    No oracle/noise-regime identity enters inference.
    """
    def __init__(self, prior_strength=2.5):
        super().__init__()
        from .physics import make_mwpm_syndrome_lookup
        self.register_buffer('lookup', torch.from_numpy(make_mwpm_syndrome_lookup().astype(np.int64)))
        self.register_buffer('bit_weights',torch.tensor([1,2,4,8],dtype=torch.long))
        self.prior_strength=float(prior_strength)
        self.net=nn.Sequential(nn.Linear(40,96),nn.ReLU(),
                               nn.Linear(96,96),nn.ReLU(),nn.Linear(96,2))
        # Start at MWPM, and train only departures from its logical decision.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):
        synd=((x[:,35:39]>0.5).long() * self.bit_weights).sum(dim=1)
        baseline=self.lookup[synd]
        fixed=F.one_hot(baseline,2).float()*self.prior_strength
        return fixed+self.net(x)


def evaluation(model, dataset, device='cpu', batch_size=8192):
    features,labels,groups,syndromes=dataset
    model.eval()
    out=np.empty(len(labels),dtype=np.uint8)
    with torch.inference_mode():
        for begin in range(0,len(labels),batch_size):
            batch=torch.from_numpy(features[begin:begin+batch_size]).to(device)
            out[begin:begin+batch_size]=model(batch).argmax(1).cpu().numpy()
    return {'ler':float(np.mean(out!=labels)),
            'group_ler': [float(np.mean(out[groups==k]!=labels[groups==k]))
                          if np.any(groups==k) else None for k in range(int(groups.max())+1)],
            'positive_rate':float(np.mean(out)), 'decisions':len(labels)},out


def fit(method, source_train, source_validation, seed, adversary,
        *, epochs=28, steps=140, batch=128, lr=.002, update_every=10,
        ema_beta=.85, device='cpu', selection='own', architecture='mlp'):
    """Use source-side validation only; no access to deployment labels."""
    torch.manual_seed(int(seed)+707)
    if device.startswith('cuda'):
        torch.cuda.manual_seed_all(int(seed)+707)
    network=(Decoder() if architecture=='mlp' else ResidualDecoder()).to(device)
    optim=torch.optim.AdamW(network.parameters(),lr=lr,weight_decay=1e-4)
    features,labels,regimes,_ = source_train
    vfeatures,vlabels,vregimes,_=source_validation
    if batch % 4 or batch<4:raise ValueError('batch must be >=4 and divisible by 4')
    arrays = [np.flatnonzero(regimes==k) for k in range(4)]
    varrays = [np.flatnonzero(vregimes==k) for k in range(4)]
    if min(map(len,arrays))<25 or min(map(len,varrays))<10:
        raise ValueError('Insufficient source examples for one configuration')
    X=torch.from_numpy(features).to(device)
    Y=torch.from_numpy(labels.astype(np.int64)).to(device)
    VX=torch.from_numpy(vfeatures).to(device)
    VY=torch.from_numpy(vlabels.astype(np.int64)).to(device)
    rng=np.random.default_rng(int(seed)+211)
    q=adversary.pi0.copy()
    excess=(method.endswith('_excess'))
    if excess and adversary.excess_entropy is None:
        raise ValueError('Excess-risk method requires exact source-only conditional Bayes entropies')
    entropy=(adversary.excess_entropy if excess else np.zeros(4))
    ema=np.ones(4)*.35
    best=float('inf');best_state=None;best_epoch=None; trace=[]
    start=time.monotonic()
    for epoch in range(epochs):
        network.train()
        qvalues=[];last_losses=None
        for step in range(steps):
            losses=[]
            for k in range(4):
                ids=rng.choice(arrays[k],batch//4,replace=True)
                losses.append(F.cross_entropy(network(X[ids]),Y[ids]))
            lv=np.array([v.detach().item() for v in losses])
            ema=ema_beta*ema+(1-ema_beta)*lv
            if step % update_every == 0:
                q=adversary.weights(ema-entropy,method,q)
            loss=sum(float(q[k])*losses[k] for k in range(4))
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            qvalues.append(q.copy())
            last_losses=lv
        network.eval()
        with torch.inference_mode():
            chunks=[]
            for a in range(0,len(VX),8192):
                chunks.append(F.cross_entropy(network(VX[a:a+8192]),VY[a:a+8192],reduction='none').cpu().numpy())
            raw=np.concatenate(chunks)
        group_loss=np.array([raw[ix].mean() for ix in varrays])
        robust_mixture=adversary.weights(group_loss-entropy,method,q)
        score=float(((group_loss-entropy)@robust_mixture) if selection=='own' else (group_loss@adversary.pi0))
        trace.append({'epoch':epoch,'source_group_cross_entropy':group_loss.tolist(),
                      'nominal_validation_loss':float(group_loss@adversary.pi0),
                      'selection_loss':score,'excess_entropy':entropy.tolist(),
                      'adversarial_mean':np.mean(qvalues,axis=0).tolist(),
                      'adversarial_last':q.tolist(),
                      'adversarial_selection':robust_mixture.tolist()})
        if score < best:
            best=score;best_epoch=epoch
            best_state={k:v.detach().cpu().clone() for k,v in network.state_dict().items()}
    assert best_state is not None
    network.load_state_dict(best_state)
    return network,trace,best_epoch,float(time.monotonic()-start)

"""Exact short-horizon binary walks, using fixed graph contractions.

The first-hop label probabilities and second-hop joint contractions do not
involve the policy. Grouped kernels use joint level counts; origin exclusion
is exact, including the stable fallback for concentrated sparse transitions.
No sampling or approximated training gradient is used.
"""
from __future__ import annotations

import numpy as np
from imc.graph import SparseFeatureGraph
from imc.numerics import softmax


def _group_info(graph, labels):
    result={}
    for a,w in enumerate(graph.base):
        if a not in graph.grouped:
            continue
        u=len(w.levels)
        kernel=w.kernel if hasattr(w,"kernel") else np.where(np.eye(u,dtype=bool),1.,w.cross)
        counts=np.bincount(w.groups,minlength=u).astype(float)
        pos=np.bincount(w.groups,weights=labels[w.ids],minlength=u)
        den=kernel@counts-1.
        extended=np.column_stack((kernel,np.zeros(u)))
        retained=den[:,None]-extended
        # When a level has a single sample, the same-level exclusion is
        # fictitious (current and origin cannot be that same sample). The
        # grouped calibration ensures positive retained mass in this case.
        if np.any(retained<=0):
            raise ValueError("grouped short-walk contraction needs positive retained mass")
        result[a]=dict(kernel=kernel,extended=extended,den=den,posmass=kernel@pos,
                       lookup=w.lookup,index=np.where(w.lookup>=0,w.lookup,u),u=u,inv=1./retained)
    return result


def _sparse_info(graph):
    result={}
    for a,w in enumerate(graph.base):
        if a in graph.grouped:
            continue
        wt=w.T.tocsr();wt.sort_indices()
        if not (np.array_equal(w.indptr,wt.indptr) and np.array_equal(w.indices,wt.indices)):
            raise ValueError("expected symmetric vertical support")
        result[a]=(np.repeat(np.arange(graph.n),np.diff(w.indptr)),w.indices,w.data,wt.data)
    return result


def _training_two_hop(graph,y,q,masks,mask_ids):
    n,d=graph.n,graph.d
    groups=len(masks)
    tensor=np.zeros((d,n,groups,d))
    grouped=_group_info(graph,y)
    sparse=_sparse_info(graph)
    by_mask=[np.flatnonzero(mask_ids==m) for m in range(groups)]
    # Two grouped columns: marginalize the first-hop sample via joint level,
    # mask and label counts. For j != s, the second-hop numerator is the
    # group's weighted label mass minus y_j and the removed origin mass.
    for b,B in grouped.items():
        ub,kb,inv,C,ib=(B[k] for k in ("u","extended","inv","posmass","index"))
        c0=C[:,None]*inv;c1=kb*inv
        for a,A in grouped.items():
            ua,ia,ka=(A[k] for k in ("u","lookup","kernel"))
            origins=np.flatnonzero(ia>=0)
            for m,ids in enumerate(by_mask):
                if not (masks[m,a] and masks[m,b]):
                    continue
                pairs=ia[ids]*ub+ib[ids]
                counts=np.bincount(pairs,minlength=ua*ub).reshape(ua,ub)
                pos=np.bincount(pairs,weights=y[ids],minlength=ua*ub).reshape(ua,ub)
                cnt=ka@counts;yes=ka@pos
                v0=cnt@c0-yes@inv;v1=cnt@c1
                value=v0[ia[origins],ib[origins]]-y[origins]*v1[ia[origins],ib[origins]]
                own=mask_ids[origins]==m;si=origins[own];bi=ib[si]
                # Remove the artificial first-hop self contribution.
                value[own]-=(C[bi]-2*y[si])*inv[bi,bi]
                tensor[a,origins,m,b]=value/A["den"][ia[origins]]
        for a,(src,dst,wf,_) in sparse.items():
            active=B["lookup"][dst]>=0
            s,j=src[active],dst[active];bg,bs=ib[j],ib[s]
            value=(C[bg]-y[j]-kb[bg,bs]*y[s])*inv[bg,bs]
            tensor[a,:,:,b]=np.bincount(s*groups+mask_ids[j],weights=wf[active]*value,
                                      minlength=n*groups).reshape(n,groups)
    # Sparse second column: common continuation plus the origin-removal
    # correction only on edges touching the excluded origin.
    for b,(src,dst,wf,wr) in sparse.items():
        w=graph.base[b]
        normalizer=np.asarray(w.sum(axis=1)).ravel()[dst]-wr
        safe=normalizer>1e-5
        corr=np.empty(len(src))
        corr[safe]=(q[dst[safe],b]-wr[safe]*y[src[safe]])/normalizer[safe]-q[dst[safe],b]
        for i in np.flatnonzero(~safe):
            js,p=graph._conditional_row(b,dst[i],src[i])
            corr[i]=p@y[js]-q[dst[i],b]
        reward=(mask_ids[None,:]==np.arange(groups)[:,None])*q[None,:,b]
        for a in range(d):
            common=graph._multiply(a,reward,adjoint=True).T
            if a in grouped:
                A=grouped[a];ia=A["lookup"];active=(ia[src]>=0)&(ia[dst]>=0)
                w1=np.zeros(len(src));w1[active]=A["kernel"][ia[src[active]],ia[dst[active]]]/A["den"][ia[src[active]]]
            elif a==b:
                w1=wf
            else:
                w1=np.asarray(graph.base[a][src,dst]).ravel()
            correction=np.bincount(src*groups+mask_ids[dst],weights=w1*corr,
                                  minlength=n*groups).reshape(n,groups)
            tensor[a,:,:,b]=common+correction
    if not np.isfinite(tensor).all() or tensor.min() < -1e-10:
        raise ArithmeticError("invalid exact two-hop contraction")
    return tensor


class BinaryShortWalk:
    """The (H=1, H=2) fixed-length special cases for large binary datasets."""
    def __init__(self,graph,y,queries):
        y=np.asarray(y,dtype=int)
        if not isinstance(graph,SparseFeatureGraph) or set(y)!={0,1} or len(y)!=graph.n:
            raise ValueError("expected a binary labeled sparse feature graph")
        self.d=graph.d
        mask=np.isfinite(graph.x);test_mask=np.isfinite(queries)
        self.masks,ids=np.unique(mask,axis=0,return_inverse=True)
        q=np.stack([graph._multiply(a,y[None,:].astype(float),adjoint=True)[0]
                    for a in range(graph.d)],axis=1)
        T=_training_two_hop(graph,y,q,self.masks,ids)
        projectors=graph.query_projectors(queries)
        qv=np.stack([f(y[:,None].astype(float))[:,0] for f in projectors],axis=1)
        reward=(q[:,None,:]*(ids[:,None,None]==np.arange(len(self.masks))[None,:,None])).reshape(graph.n,-1)
        Tv=np.stack([f(reward).reshape(len(queries),len(self.masks),graph.d) for f in projectors],axis=0)
        self.data={"train":(q,mask,T),"validation":(qv,test_mask,Tv)}

    def forward(self,logits,alpha,split="train",origins=None):
        """Return binary representations and an exact VJP cache."""
        q,mask,T=self.data[split]
        if origins is not None:
            q,mask,T=q[origins],mask[origins],np.ascontiguousarray(T[:,origins])
        sp=softmax(np.where(mask,logits[-1],-np.inf))
        mp=softmax(np.where(self.masks[:,None,:],logits[None,:-1,:],-np.inf))
        if len(alpha)==1:
            action=q
        else:
            score2=np.stack([T[a].reshape(len(mask),-1)@mp[:,a,:].ravel() for a in range(self.d)],axis=1)
            action=alpha[0]*q+alpha[1]*score2
        positive=np.sum(sp*action,axis=1)
        return np.column_stack((1-positive,positive)),(sp,mp,action,T)

    def vjp(self,alpha,cache,upstream):
        sp,mp,action,T=cache
        delta=upstream[:,1]-upstream[:,0]
        h=delta[:,None]*action
        gradient=np.zeros((self.d+1,self.d))
        gradient[-1]=np.sum(sp*(h-(sp*h).sum(axis=1,keepdims=True)),axis=0)
        if len(alpha)==2:
            for a in range(self.d):
                mid=(alpha[1]*((delta*sp[:,a])@T[a].reshape(len(delta),-1))).reshape(len(self.masks),self.d)
                p=mp[:,a,:]
                gradient[a]=np.sum(p*(mid-(p*mid).sum(axis=1,keepdims=True)),axis=0)
        return gradient

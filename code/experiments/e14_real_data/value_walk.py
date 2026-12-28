"""Value-dependent shared policies and exact one-/two-hop propagation.

All percentile maps, graph bandwidths and category vocabularies are fitted
on the reference split only. The graph itself uses the percentile metric for
ordered columns and the original nominal kernel for unordered columns.
"""
from __future__ import annotations
import numpy as np
from scipy.sparse import csr_matrix
from imc.numerics import softmax


def percentile_data(train, query, categorical):
    train, query = train.copy(), query.copy()
    for a in range(train.shape[1]):
        if a in categorical:
            continue
        vals = np.sort(train[np.isfinite(train[:, a]), a])
        for x in (train, query):
            ok = np.isfinite(x[:, a])
            v = x[ok, a]
            x[ok, a] = (np.searchsorted(vals, v, 'left') +
                         np.searchsorted(vals, v, 'right')) / (2. * len(vals))
    return train, query


class Basis:
    def __init__(self, x, v, nominal):
        self.nominal = nominal
        if nominal:
            levels = np.unique(x[np.isfinite(x)])
            self.size = len(levels)
            self.train, self.train_known = self.encode(x, levels)
            self.query, self.query_known = self.encode(v, levels)
        else:
            self.size = 2
            self.train, self.query = np.nan_to_num(x), np.nan_to_num(v)
            self.train_known, self.query_known = np.isfinite(x), np.isfinite(v)

    @staticmethod
    def encode(x, levels):
        ix = np.searchsorted(levels, x)
        ix = np.minimum(ix, len(levels)-1)
        known = np.isfinite(x) & (levels[ix] == x)
        return np.where(known, ix, 0), known

    def score(self, w, split):
        x, known = ((self.train, self.train_known) if split == 'train'
                    else (self.query, self.query_known))
        if self.nominal:
            return np.where(known, w[x], 0.)
        return w[0] + w[1]*x

    def grad(self, g):
        if self.nominal:
            return np.bincount(self.train, weights=g*self.train_known,
                               minlength=self.size)
        return np.array([g.sum(), g@self.train])


class PairBasis:
    """Tensor-product basis: table, category-specific line, or bilinear law."""
    def __init__(self, a, b):
        self.a, self.b = a, b
        self.size = a.size*b.size
        self.x, self.y = a.train, b.train
        self.kind = (a.nominal, b.nominal)
        if self.kind == (True, True):
            self.ix = self.x*b.size + self.y
        elif self.kind == (False, False):
            self.xy = self.x*self.y

    def score(self, w):
        x,y = self.x,self.y
        if self.kind == (True, True):
            return w[self.ix]
        if self.kind == (True, False):
            return w[2*x]+w[2*x+1]*y
        if self.kind == (False, True):
            return w[y]+w[self.b.size+y]*x
        return w[0]+w[1]*y+w[2]*x+w[3]*self.xy

    def grad(self, g):
        x,y = self.x,self.y
        if self.kind == (True, True):
            return np.bincount(self.ix, weights=g, minlength=self.size)
        if self.kind == (True, False):
            return np.column_stack((np.bincount(x,weights=g,minlength=self.a.size),
                    np.bincount(x,weights=g*y,minlength=self.a.size))).ravel()
        if self.kind == (False, True):
            return np.r_[np.bincount(y,weights=g,minlength=self.b.size),
                         np.bincount(y,weights=g*x,minlength=self.b.size)]
        return np.array([g.sum(),g@y,g@x,g@self.xy])


class Group:
    def __init__(self, graph, a, reward):
        w = graph.base[a]
        self.u = len(w.levels)
        self.kernel = (w.kernel if hasattr(w, 'kernel') else
                       np.where(np.eye(self.u,dtype=bool),1.,w.cross))
        self.lookup = w.lookup
        self.index = np.where(w.lookup >= 0, w.lookup, self.u)
        counts = np.bincount(w.groups,minlength=self.u).astype(float)
        self.den = self.kernel@counts-1.
        self.extended = np.column_stack((self.kernel,np.zeros(self.u)))
        retained = self.den[:,None]-self.extended
        # The same-level pair for a singleton cannot be an actual distinct
        # origin/intermediate pair; its artificial contribution cancels exactly.
        single = np.flatnonzero(counts==1)
        retained[single,single] = 1.
        if np.any(retained<=0):
            raise ArithmeticError('nonpositive grouped retained mass')
        self.inv = 1./retained
        self.c1 = self.extended*self.inv
        pos = np.stack([np.bincount(w.groups,weights=reward[w.ids,c],
                       minlength=self.u) for c in range(reward.shape[1])],axis=1)
        self.mass = self.kernel@pos
        self.c0 = [self.mass[:,c,None]*self.inv for c in range(reward.shape[1])]

    def edge(self, s, j):
        ga,gb=self.lookup[s],self.lookup[j]
        ok=(ga>=0)&(gb>=0)
        out=np.zeros(len(s))
        out[ok]=self.kernel[ga[ok],gb[ok]]/self.den[ga[ok]]
        return out


class GroupPair:
    """Exact grouped/grouped linear map and transpose for arbitrary node weights."""
    def __init__(self, A, B, y):
        self.A,self.B,self.y=A,B,y
        self.n,self.k=y.shape
        self.s = np.flatnonzero(A.lookup>=0)
        self.j = np.flatnonzero((A.lookup>=0)&(B.lookup>=0))
        self.sa,self.sb=A.lookup[self.s],B.index[self.s]
        self.ja,self.jb=A.lookup[self.j],B.lookup[self.j]
        self.jix=self.ja*B.u+self.jb
        self.six=self.sa*(B.u+1)+self.sb
        self.jshape=(A.u,B.u);self.sshape=(A.u,B.u+1)
        self.jsize=A.u*B.u;self.ssize=A.u*(B.u+1)
        self.invden=1./A.den[self.sa]
        self.invdenj=1./A.den[self.ja]
        self.yj=y[self.j];self.ys=y[self.s]
        self.own=(B.mass[self.jb]-2*self.yj)*B.inv[self.jb,self.jb,None]

    def forward(self,p):
        A,B=self.A,self.B
        v=p[self.j]
        M=np.bincount(self.jix,weights=v,minlength=self.jsize).reshape(self.jshape)
        U=A.kernel@M
        T1=U@B.c1
        out=np.zeros((self.n,self.k))
        for c in range(self.k):
            P=np.bincount(self.jix,weights=v*self.yj[:,c],minlength=self.jsize).reshape(self.jshape)
            T0=U@B.c0[c]-(A.kernel@P)@B.inv
            out[self.s,c]=(T0[self.sa,self.sb]-self.ys[:,c]*T1[self.sa,self.sb])*self.invden
        out[self.j]-=v[:,None]*self.own*self.invdenj[:,None]
        return out

    def adjoint(self,v):
        A,B=self.A,self.B
        adj=np.zeros(len(self.j))
        for c in range(self.k):
            x=v[self.s,c]*self.invden
            U=np.bincount(self.six,weights=x,minlength=self.ssize).reshape(self.sshape)
            Z=np.bincount(self.six,weights=x*self.ys[:,c],minlength=self.ssize).reshape(self.sshape)
            M=A.kernel.T@(U@B.c0[c].T-Z@B.c1.T)
            P=-A.kernel.T@(U@B.inv.T)
            adj+=M[self.ja,self.jb]+self.yj[:,c]*P[self.ja,self.jb]
        adj-=np.sum(v[self.j]*self.own,axis=1)*self.invdenj
        out=np.zeros(self.n);out[self.j]=adj
        return out


class SparsePair:
    """Direct sparse first-hop edges with grouped second-hop reward."""
    def __init__(self, graph,a,B,y,edges):
        n,k=y.shape
        s,j,wf,_=edges
        valid=B.lookup[j]>=0
        s,j,wf=s[valid],j[valid],wf[valid]
        gj,gs=B.lookup[j],B.index[s]
        r=(B.mass[gj]-y[j]-B.extended[gj,gs,None]*y[s])*B.inv[gj,gs,None]
        self.matrices=[csr_matrix((wf*r[:,c],(s,j)),shape=(n,n)) for c in range(k)]
        for m in self.matrices: m.eliminate_zeros()
    def forward(self,p):
        return np.column_stack([m@p for m in self.matrices])
    def adjoint(self,v):
        return sum(m.T@v[:,c] for c,m in enumerate(self.matrices))


class SparseSecond:
    """Ordinary convolution plus exact sparse origin-removal correction."""
    def __init__(self,graph,a,b,y,q,sparse,groups,correction):
        self.graph,self.a,self.q=graph,a,q[:,b]
        s,j,wf,_=sparse[b]
        if a in groups:
            weight=groups[a].edge(s,j)
        elif a==b:
            weight=wf
        else:
            weight=np.asarray(graph.base[a][s,j]).ravel()
        self.c=[csr_matrix((weight*correction[:,c],(s,j)),shape=(graph.n,graph.n))
                for c in range(y.shape[1])]
        for m in self.c:m.eliminate_zeros()
    def forward(self,p):
        common=self.graph._multiply(self.a,(p[:,None]*self.q).T,adjoint=True).T
        return common+np.column_stack([m@p for m in self.c])
    def adjoint(self,v):
        common=np.sum(self.q*self.graph._multiply(self.a,v.T,adjoint=False).T,axis=1)
        return common+sum(m.T@v[:,c] for c,m in enumerate(self.c))


def sparse_info(graph):
    result={}
    for a,w in enumerate(graph.base):
        if a in graph.grouped:continue
        wt=w.T.tocsr();wt.sort_indices()
        assert np.array_equal(w.indptr,wt.indptr) and np.array_equal(w.indices,wt.indices)
        result[a]=(np.repeat(np.arange(graph.n),np.diff(w.indptr)),w.indices,w.data,wt.data)
    return result


class ValueWalk:
    """Exact two-hop model, independent of the number of trainable parameters."""
    def __init__(self,graph,y,queries,categorical):
        self.graph,self.y,self.queries=graph,np.asarray(y),queries
        self.n,self.d=graph.n,graph.d
        self.k=len(np.unique(y))
        self.reward=np.eye(self.k)[y][:,1:]
        self.mask=graph.available
        self.vmask=np.isfinite(queries)
        self.basis=[Basis(graph.x[:,a],queries[:,a],a in categorical) for a in range(self.d)]
        self.start=[]
        offset=0
        for b in self.basis:
            self.start.append(slice(offset,offset+b.size));offset+=b.size
        self.start_size=offset
        self.mid=[];self.pairs=[]
        for a in self.basis:
            slices=[];functions=[]
            for b in self.basis:
                f=PairBasis(a,b)
                slices.append(slice(offset,offset+f.size));offset+=f.size
                functions.append(f)
            self.mid.append(slices);self.pairs.append(functions)
        self.size=offset
        self.q=np.stack([graph._multiply(b,self.reward.T,adjoint=True).T for b in range(self.d)],axis=1)
        self.projectors=graph.query_projectors(queries)
        self.qv=np.stack([f(self.reward) for f in self.projectors],axis=1)
        groups={b:Group(graph,b,self.reward) for b in graph.grouped}
        sparse=sparse_info(graph)
        self.operators=[]
        corr={}
        for b,(s,j,_,wr) in sparse.items():
            w=graph.base[b]
            den=np.asarray(w.sum(axis=1)).ravel()[j]-wr
            safe=den>1e-5
            v=np.empty((len(s),self.k-1))
            v[safe]=((self.q[j[safe],b]-wr[safe,None]*self.reward[s[safe]])/
                     den[safe,None]-self.q[j[safe],b])
            for i in np.flatnonzero(~safe):
                js,p=graph._conditional_row(b,j[i],s[i])
                v[i]=p@self.reward[js]-self.q[j[i],b]
            corr[b]=v
        for a in range(self.d):
            ops=[]
            for b in range(self.d):
                if b not in groups:
                    op=SparseSecond(graph,a,b,self.reward,self.q,sparse,groups,corr[b])
                elif a not in groups:
                    op=SparsePair(graph,a,groups[b],self.reward,sparse[a])
                else:
                    op=GroupPair(groups[a],groups[b],self.reward)
                ops.append(op)
            self.operators.append(ops)

    def start_policy(self,w,split):
        mask=self.mask if split=='train' else self.vmask
        return softmax(np.where(mask,np.column_stack([b.score(w[s],split)
                     for b,s in zip(self.basis,self.start)]),-np.inf))

    def middle_policy(self,w,a):
        logits=np.column_stack([f.score(w[s]) for f,s in zip(self.pairs[a],self.mid[a])])
        return softmax(np.where(self.mask,logits,-np.inf))

    def forward(self,w,alpha,split='train',cache=False):
        train=split=='train'
        q=self.q if train else self.qv
        start=self.start_policy(w,split)
        action=alpha[0]*q
        middle=[]
        if len(alpha)==2:
            for a in range(self.d):
                p=self.middle_policy(w,a)
                if cache:middle.append(p)
                if train:
                    z=sum(op.forward(p[:,b]) for b,op in enumerate(self.operators[a]))
                else:
                    z=self.projectors[a](np.einsum('ib,ibc->ic',p,self.q))
                action[:,a]+=alpha[1]*z
        pos=np.einsum('ia,iac->ic',start,action)
        result=np.column_stack((1-pos.sum(axis=1),pos))
        if result.min()<-1e-8 or result.max()>1+1e-8:
            raise ArithmeticError(f'invalid representation {result.min()} {result.max()}')
        return result,(start,action,middle) if cache else None

    def vjp(self,alpha,cache,upstream):
        start,action,middle=cache
        v=upstream[:,1:]-upstream[:,[0]]
        h=np.einsum('ic,iac->ia',v,action)
        gs=start*(h-np.sum(start*h,axis=1,keepdims=True))
        g=np.zeros(self.size if len(alpha)==2 else self.start_size)
        for a,b in enumerate(self.basis):
            g[self.start[a]]=b.grad(gs[:,a])
        if len(alpha)==2:
            for a,p in enumerate(middle):
                u=alpha[1]*start[:,a,None]*v
                h=np.column_stack([op.adjoint(u) for op in self.operators[a]])
                m=p*(h-np.sum(p*h,axis=1,keepdims=True))
                m[~self.mask[:,a]]=0.
                for b,f in enumerate(self.pairs[a]):
                    g[self.mid[a][b]]=f.grad(m[:,b])
        return g

    def direct(self,w,alpha,origins,split):
        """Independent, explicit originwise reference for numerical audits."""
        train=split=='train'
        start=self.start_policy(w,split)[origins]
        weights=(self.graph.training_weights(origins) if train else
                 self.graph.query_weights(self.queries[origins]))
        pos=alpha[0]*np.einsum('sja,sa,jc->sc',weights,start,self.reward)
        if len(alpha)==2:
            middle=np.stack([self.middle_policy(w,a) for a in range(self.d)],axis=1)
            for i,s in enumerate(origins):
                q=self.q.copy()
                if train:
                    norms=self.graph.origin_normalizers(np.array([s]))
                    for b,den in enumerate(norms):
                        den=den[0]
                        ok=self.mask[:,b]
                        safe=ok&(den>1e-5)
                        q[safe,b]=(q[safe,b]-(1.-den[safe,None])*self.reward[s])/den[safe,None]
                        bad=np.flatnonzero(ok&(~safe))
                        for j in bad:
                            if j==s:continue
                            js,p=self.graph._conditional_row(b,j,s)
                            q[j,b]=p@self.reward[js]
                dest=np.einsum('jab,jbc->jac',middle,q)
                pos[i]+=alpha[1]*np.einsum('ja,a,jac->c',weights[i],start[i],dest)
        return np.column_stack((1-pos.sum(axis=1),pos))

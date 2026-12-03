"""Самостоятельные реализации прямых и итерационных методов Ax=b."""
from dataclasses import dataclass
import numpy as np

@dataclass
class Result:
    x: np.ndarray
    residuals: list
    status: str


def back_sub(U,b):
    x=np.zeros_like(b,dtype=float)
    for i in range(len(b)-1,-1,-1):
        x[i]=(b[i]-U[i,i+1:]@x[i+1:])/U[i,i]
    return x


def gaussian(A,b):
    U=A.astype(float).copy(); c=b.astype(float).copy(); n=len(c)
    for k in range(n):
        p=k+np.argmax(abs(U[k:,k]))
        if U[p,k]==0: raise ValueError('Вырожденная матрица')
        U[[k,p]]=U[[p,k]]; c[[k,p]]=c[[p,k]]
        for i in range(k+1,n):
            m=U[i,k]/U[k,k]; U[i,k:]-=m*U[k,k:]; U[i,k]=0; c[i]-=m*c[k]
    return back_sub(U,c)


def lu(A,b):
    """PA=LU: перестановки строк учитываются и в L, и в правой части."""
    U=A.astype(float).copy(); n=len(b); L=np.eye(n); p=np.arange(n)
    for k in range(n):
        j=k+np.argmax(abs(U[k:,k]))
        if U[j,k]==0: raise ValueError('Вырожденная матрица')
        U[[k,j]]=U[[j,k]]; p[[k,j]]=p[[j,k]]; L[[k,j],:k]=L[[j,k],:k]
        for i in range(k+1,n):
            L[i,k]=U[i,k]/U[k,k]; U[i,k:]-=L[i,k]*U[k,k:]; U[i,k]=0
    y=np.zeros(n)
    for i in range(n): y[i]=b[p[i]]-L[i,:i]@y[:i]
    return back_sub(U,y)


def iterative(A,b,method,tol=1e-10,maxiter=10000,omega=1.1):
    """История истинной абсолютной невязки ||b-Ax||₂, начиная с x=0."""
    A=np.asarray(A,dtype=float); b=np.asarray(b,dtype=float)
    x=np.zeros_like(b); r=b-A@x; history=[float(np.linalg.norm(r))]
    def finish(status): return Result(x.copy(),history,status)
    if history[-1]<=tol: return finish('converged')
    if method in ('sd','cg'):
        if not np.allclose(A,A.T,rtol=1e-12,atol=1e-14): return finish('requires SPD')
        try: np.linalg.cholesky(A)
        except np.linalg.LinAlgError: return finish('requires SPD')
    d=np.diag(A)
    if method in ('jacobi','seidel','sor') and np.any(d==0): return finish('zero diagonal')
    if method=='sor' and not 0<omega<2: raise ValueError('0 < omega < 2')
    p=r.copy(); rhat=r.copy(); v=np.zeros_like(r); rho_old=alpha=w=1.; p_bi=np.zeros_like(r)
    for k in range(maxiter):
        if method=='jacobi': x=x+r/d
        elif method in ('seidel','sor'):
            weight=omega if method=='sor' else 1.
            for i in range(len(b)):
                x[i]+=weight*(b[i]-A[i]@x)/d[i]
        elif method=='sd':
            Ar=A@r; den=r@Ar
            if den<=0: return finish('breakdown')
            x=x+(r@r)/den*r
        elif method=='mr':
            Ar=A@r; den=Ar@Ar
            if den==0: return finish('breakdown')
            x=x+(Ar@r)/den*r
        elif method=='cg':
            Ap=A@p; den=p@Ap
            if den<=0: return finish('breakdown')
            rr=r@r; alpha=rr/den; x=x+alpha*p
            r_next=r-alpha*Ap; p=r_next+(r_next@r_next)/rr*p
        elif method=='bicgstab':
            rho=rhat@r
            if rho==0 or w==0: return finish('breakdown')
            beta=(rho/rho_old)*(alpha/w); p_bi=r+beta*(p_bi-w*v)
            v=A@p_bi; den=rhat@v
            if den==0: return finish('breakdown')
            alpha=rho/den; s=r-alpha*v
            if np.linalg.norm(s)<=tol:
                x=x+alpha*p_bi; history.append(float(np.linalg.norm(b-A@x)))
                return finish('converged' if history[-1]<=tol else 'roundoff limit')
            t=A@s; den=t@t
            if den==0: return finish('breakdown')
            w=(t@s)/den; x=x+alpha*p_bi+w*s; rho_old=rho
        else: raise ValueError(method)
        # Пересчитываем невязку для измерения, для CG сохраняем рекуррентную.
        actual=b-A@x; history.append(float(np.linalg.norm(actual)))
        if not np.isfinite(history[-1]) or history[-1]>1e12*max(1.,history[0]): return finish('diverged')
        if history[-1]<=tol: return finish('converged')
        r=r_next if method=='cg' else actual
    return finish('iteration limit')

"""Дихотомия, простая итерация и два варианта Ньютона."""
from dataclasses import dataclass
import numpy as np
from linear_systems.solvers import gaussian

@dataclass
class Result:
    x: object
    residuals: list
    status: str


def bisect(f,a,b,tol=1e-10,maxiter=1000):
    fa,fb=f(a),f(b)
    if fa==0: return Result(a,[0.],'converged')
    if fb==0: return Result(b,[0.],'converged')
    if np.sign(fa)==np.sign(fb): raise ValueError('Нет смены знака')
    history=[]
    for _ in range(maxiter):
        x=a+(b-a)/2; fx=f(x); history.append(abs(fx))
        if fx==0 or ((b-a)/2<=tol and abs(fx)<=tol): return Result(x,history,'converged')
        if np.sign(fx)==np.sign(fa): a,fa=x,fx
        else: b=x
    return Result(x,history,'iteration limit')


def iterate(f,step,x0,tol=1e-10,maxiter=10000):
    x=np.asarray(x0,dtype=float) if np.ndim(x0) else float(x0)
    norm=lambda z: float(np.linalg.norm(np.atleast_1d(z)))
    history=[norm(f(x))]
    for _ in range(maxiter):
        if history[-1]<=tol: return Result(x,history,'converged')
        try: new=step(x); error=norm(f(new))
        except (ValueError,ZeroDivisionError,FloatingPointError): return Result(x,history,'breakdown')
        if not np.isfinite(error): return Result(x,history,'diverged')
        history.append(error)
        if norm(new-x)<=np.finfo(float).eps*max(1,norm(new)) and error>tol:
            return Result(new,history,'stagnation')
        x=new
    return Result(x,history,'iteration limit')


def newton(f,df,x0,tol=1e-10,modified=False):
    initial=df(x0)
    def step(x):
        d=initial if modified else df(x)
        if d==0: raise ValueError('Нулевая производная')
        return x-f(x)/d
    return iterate(f,step,x0,tol)


def newton_system(F,J,x0,tol=1e-10,modified=False):
    initial=J(x0)
    return iterate(F,lambda x:x-gaussian(initial if modified else J(x),F(x)),x0,tol)

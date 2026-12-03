import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from .solvers import gaussian, lu, iterative

METHODS={'jacobi':'Якоби','seidel':'Зейдель','sor':'Верхняя релаксация','sd':'Градиентный спуск','mr':'Минимальные невязки','cg':'Сопряжённые градиенты','bicgstab':'BiCGStab'}


def textbook_system():
    # II.10.5 (м), n=20, главная диагональ 10, соседние 1 и 0.1.
    n=20
    A=10*np.eye(n)+np.eye(n,k=1)+np.eye(n,k=-1)+.1*(np.eye(n,k=2)+np.eye(n,k=-2))
    return A,np.arange(1,n+1,dtype=float)


def run(A,b,tol=1e-10,omega=1.1,maxiter=10000,show=False):
    A=np.asarray(A,float); b=np.asarray(b,float)
    if A.ndim!=2 or A.shape!=(len(b),len(b)) or b.ndim!=1 or not len(b) or not np.all(np.isfinite(A)) or not np.all(np.isfinite(b)):
        raise ValueError('Нужны конечные A (n×n) и b (n)')
    if not np.isfinite(tol) or tol<=0 or maxiter<1: raise ValueError('Некорректные параметры')
    out=Path(__file__).parent/'results'; out.mkdir(exist_ok=True)
    eig=np.linalg.eigvals(A); cond=np.linalg.cond(A,2)
    print('Число обусловленности (2-норма):',cond)
    if np.allclose(A,A.T): print('lambda min/max:',eig.real.min(),eig.real.max())
    else: print('min/max |lambda|:',abs(eig).min(),abs(eig).max())
    np.savetxt(out/'matrix.csv',A,delimiter=','); np.savetxt(out/'rhs.csv',b,delimiter=',')
    summary=[]; solutions={}
    for name,solver in [('Гаусс',gaussian),('LU',lu)]:
        try:
            x=solver(A,b); residual=float(np.linalg.norm(b-A@x)); summary.append([name,0,residual,'direct']); solutions[name]=x.tolist()
        except ValueError as e: summary.append([name,0,'',str(e)])
    fig,ax=plt.subplots(figsize=(9,5.5))
    for method,name in METHODS.items():
        result=iterative(A,b,method,tol,maxiter,omega); h=np.array(result.residuals)
        summary.append([name,len(h)-1,h[-1],result.status]); solutions[method]=result.x.tolist()
        np.savetxt(out/f'{method}.csv',np.column_stack((np.arange(len(h)),h)),delimiter=',',header='iteration,residual',comments='')
        if len(h)>1: ax.semilogy(np.arange(len(h)),np.where(h>0,h,np.nan),marker='.',label=name)
    ax.axhline(tol,ls='--',color='gray',label='Допуск'); ax.set(xlabel='Номер итерации',ylabel='||b − Ax||₂',title='Сходимость итерационных методов'); ax.grid(True,which='both',alpha=.25); ax.legend(fontsize=9); fig.tight_layout(); fig.savefig(out/'convergence.png',dpi=170)
    with (out/'summary.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f); w.writerow(['method','iterations','residual','status']); w.writerows(summary)
    (out/'solutions.json').write_text(json.dumps(solutions,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'matrix_info.txt').write_text(f'cond_2 = {cond}\neigenvalues = {eig}\n',encoding='utf-8')
    for row in summary: print(*row,sep=' | ')
    if show: plt.show()
    else: plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--input',type=Path,help='JSON с ключами A и b'); p.add_argument('--tol',type=float,default=1e-10); p.add_argument('--omega',type=float,default=1.1); p.add_argument('--maxiter',type=int,default=10000); p.add_argument('--show',action='store_true'); a=p.parse_args()
    if a.input:
        data=json.loads(a.input.read_text()); A,b=data['A'],data['b']
    else: A,b=textbook_system()
    run(A,b,a.tol,a.omega,a.maxiter,a.show)

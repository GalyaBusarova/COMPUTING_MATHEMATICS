"""IV.12.3 (д, м), IV.12.4 (в), IV.12.6 (г)."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from .solvers import bisect, iterate, newton, newton_system, Result

TOL=1e-10
SCALARS=[
    ('12_3_d',r'\arctan(x-1)+2x=0',lambda x: np.arctan(x-1)+2*x,
     lambda x: 1/(1+(x-1)**2)+2,lambda x: -.5*np.arctan(x-1),(0.,.8),.4),
    ('12_3_m',r'\sqrt{x+1}-1/x=0',lambda x: np.sqrt(x+1)-1/x,
     lambda x: .5/np.sqrt(x+1)+1/x**2,lambda x: 1/np.sqrt(x+1),(.5,1.),.8),
]

def F4(z):
    x,y=z; return np.array([np.cos(x-1)+y-.5,x-np.cos(y)-3])
def J4(z):
    x,y=z; return np.array([[-np.sin(x-1),1],[1,np.sin(y)]])
def phi4(z):
    x,y=z; return np.array([3+np.cos(y),.5-np.cos(x-1)])
def F6(z):
    x,y=z; return np.array([np.sin(x)-y-1.32,np.cos(y)-x+.85])
def J6(z):
    x,y=z; return np.array([[np.cos(x),-1],[-1,-np.sin(y)]])
def phi6(z):
    x,y=z; return np.array([.85+np.cos(y),np.sin(x)-1.32])
SYSTEMS=[('12_4_v',F4,J4,phi4,lambda x:.5-np.cos(x-1),lambda x:x-3-np.cos(.5-np.cos(x-1)),(2.,4.),np.array([3.3,1.2])),
         ('12_6_g',F6,J6,phi6,lambda x:np.sin(x)-1.32,lambda x:x-.85-np.cos(np.sin(x)-1.32),(-.15,1.85),np.array([1.7,-.4]))]


def run(show=False):
    out=Path(__file__).parent/'results'; out.mkdir(exist_ok=True)
    rows=[]
    def save(name,results):
        fig,ax=plt.subplots(figsize=(8,5))
        for label,result in results.items():
            h=np.array(result.residuals); k=np.arange(len(h))+(1 if label=='Бисекция' else 0)
            ax.semilogy(k,np.where(h>0,h,np.nan),marker='.',label=label)
            rows.append([name,label,np.array2string(np.asarray(result.x),precision=12),len(h)-(0 if label=='Бисекция' else 1),h[-1],result.status]); print(*rows[-1],sep=' | ')
            np.savetxt(out/f'{name}_{list(results).index(label)}.csv',np.column_stack((k,h)),delimiter=',',header='iteration,residual',comments='')
        ax.set(xlabel='Итерация',ylabel='Абсолютная невязка',title=name); ax.grid(True,which='both',alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(out/f'{name}_convergence.png',dpi=160)
        if not show: plt.close(fig)
    for name,title,f,df,phi,(a,b),x0 in SCALARS:
        fig,ax=plt.subplots(figsize=(7,4)); xs=np.linspace(a,b,500); ax.plot(xs,f(xs)); ax.axhline(0,color='gray'); ax.set(title='$'+title+'$',xlabel='x',ylabel='f(x)'); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(out/f'{name}_isolation.png',dpi=150)
        if not show: plt.close(fig)
        save(name,{'Бисекция':bisect(f,a,b,TOL),'Простая итерация':iterate(f,phi,x0,TOL),'Ньютон':newton(f,df,x0,TOL),'Модифицированный Ньютон':newton(f,df,x0,TOL,True)})
    for name,F,J,phi,Y,g,(a,b),x0 in SYSTEMS:
        r=bisect(g,a,b,TOL); x=r.x
        # После исключения y первая компонента F равна нулю, |g| = ||F||₂.
        r=Result(np.array([x,Y(x)]),r.residuals,r.status)
        fig,ax=plt.subplots(figsize=(7,4.5)); xs=np.linspace(a,b,400); ys=np.linspace(-2.4,1.6,400); X,W=np.meshgrid(xs,ys); f1,f2=F((X,W)); ax.contour(X,W,f1,levels=[0],colors=['C0']); ax.contour(X,W,f2,levels=[0],colors=['C1']); ax.plot(x,Y(x),'ko',label='Пересечение'); ax.plot([],[],color='C0',label='F₁=0'); ax.plot([],[],color='C1',label='F₂=0'); ax.set(xlabel='x',ylabel='y',title=name); ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(out/f'{name}_isolation.png',dpi=150)
        if not show: plt.close(fig)
        save(name,{'Бисекция':r,'Простая итерация':iterate(F,phi,x0,TOL),'Ньютон':newton_system(F,J,x0,TOL),'Модифицированный Ньютон':newton_system(F,J,x0,TOL,True)})
    with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['task','method','root','iterations','residual','status']); w.writerows(rows)
    if show: plt.show()

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--show',action='store_true'); a=p.parse_args(); run(a.show)

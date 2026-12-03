"""Лабораторная 1: пять формул численного дифференцирования."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

FUNCTIONS = [
    (r'\sin(x^2)', lambda x: np.sin(x*x), lambda x: 2*x*np.cos(x*x)),
    (r'\cos(\sin x)', lambda x: np.cos(np.sin(x)), lambda x: -np.sin(np.sin(x))*np.cos(x)),
    (r'\exp(\sin(\cos x))', lambda x: np.exp(np.sin(np.cos(x))),
     lambda x: -np.exp(np.sin(np.cos(x)))*np.cos(np.cos(x))*np.sin(x)),
    (r'\ln(x+3)', lambda x: np.log(x+3), lambda x: 1/(x+3)),
    (r'\sqrt{x+3}', lambda x: np.sqrt(x+3), lambda x: .5/np.sqrt(x+3)),
]


def derivatives(f, x, h):
    """Порядки аппроксимации: 1, 1, 2, 4, 6."""
    def central(k):
        return (f(x+k*h)-f(x-k*h))/(2*k*h)
    return np.array([(f(x+h)-f(x))/h, (f(x)-f(x-h))/h,
                     central(1), 4/3*central(1)-1/3*central(2),
                     3/2*central(1)-3/5*central(2)+1/10*central(3)])


def run(x=1.0, show=False):
    if x <= 0 or not np.isfinite(x):
        raise ValueError('Для всех шаблонов при h_max=1 требуется x>0')
    out = Path(__file__).parent / 'results'
    out.mkdir(exist_ok=True)
    h = 2.0**(1-np.arange(1,22))
    labels = ['Вперёд (1)', 'Назад (1)', 'Центральная (2)', 'Четвёртый порядок', 'Шестой порядок']
    for i, (name, f, df) in enumerate(FUNCTIONS, 1):
        err = np.abs(derivatives(f,x,h)-df(x))
        np.savetxt(out/f'function_{i}.csv', np.column_stack((h,err.T)), delimiter=',',
                   header='h,forward,backward,central,order4,order6', comments='')
        fig, ax = plt.subplots(figsize=(8,5))
        for e,label,marker in zip(err,labels,['o','s','^','D','x']):
            # Нулевая погрешность не представима в логарифмическом масштабе.
            ax.loglog(h,np.where(e>0,e,np.nan),marker=marker,ms=3,label=label)
        ax.set(title=rf'$f(x)={name}$, $x={x:g}$',xlabel='Шаг h',ylabel="Абсолютная погрешность |Dₕf − f′| ")
        ax.grid(True,which='both',alpha=.25); ax.legend(fontsize=9); fig.tight_layout()
        fig.savefig(out/f'function_{i}.png',dpi=160)
        if not show: plt.close(fig)
        print(f'{name}: f\'={df(x):.12g}; минимумы ошибок {err.min(axis=1)}')
    if show: plt.show()

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--x',type=float,default=1.0); p.add_argument('--show',action='store_true')
    args=p.parse_args(); run(args.x,args.show)

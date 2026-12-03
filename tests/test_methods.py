import unittest
import numpy as np
from differentiation.experiment import derivatives, FUNCTIONS
from linear_systems.solvers import gaussian, lu, iterative
from linear_systems.experiment import textbook_system, METHODS
from nonlinear.solvers import bisect, iterate, newton, newton_system
from nonlinear.experiment import SCALARS, SYSTEMS

class MethodsTest(unittest.TestCase):
    def test_derivatives(self):
        for _,f,df in FUNCTIONS:
            with self.subTest(f=f):
                values=derivatives(f,1.,1e-4)
                self.assertLess(np.max(abs(values-df(1.))),1e-3)
                self.assertLess(abs(values[-1]-df(1.)),1e-10)
    def test_direct_pivot(self):
        A=np.array([[0.,2.],[1.,3.]]); b=np.array([4.,7.]); expected=np.array([1.,2.])
        for solve in (gaussian,lu): np.testing.assert_allclose(solve(A,b),expected)
    def test_linear_all(self):
        A,b=textbook_system(); expected=np.linalg.solve(A,b)
        for method in METHODS:
            with self.subTest(method=method):
                r=iterative(A,b,method); self.assertEqual(r.status,'converged')
                self.assertLessEqual(np.linalg.norm(A@r.x-b),1e-10)
                np.testing.assert_allclose(r.x,expected,atol=1e-10)
    def test_non_spd(self):
        A=np.array([[2.,1.],[0.,3.]]); b=np.ones(2)
        self.assertEqual(iterative(A,b,'cg').status,'requires SPD')
        self.assertEqual(iterative(A,b,'sd').status,'requires SPD')
        self.assertEqual(iterative(A,b,'bicgstab').status,'converged')
    def test_scalars(self):
        for name,_,f,df,phi,(a,b),x0 in SCALARS:
            for r in [bisect(f,a,b),iterate(f,phi,x0),newton(f,df,x0),newton(f,df,x0,modified=True)]:
                with self.subTest(name=name):
                    self.assertEqual(r.status,'converged'); self.assertLess(abs(f(r.x)),1e-9)
    def test_systems(self):
        for name,F,J,phi,Y,g,(a,b),x0 in SYSTEMS:
            r=bisect(g,a,b); expected=np.array([r.x,Y(r.x)])
            for result in [iterate(F,phi,x0),newton_system(F,J,x0),newton_system(F,J,x0,modified=True)]:
                with self.subTest(name=name):
                    self.assertEqual(result.status,'converged'); np.testing.assert_allclose(result.x,expected,atol=1e-9)
                    self.assertLessEqual(np.linalg.norm(F(result.x)),1e-10)

if __name__=='__main__': unittest.main()

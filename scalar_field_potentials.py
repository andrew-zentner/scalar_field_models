# The usual stuff
import numpy as np
import matplotlib.pyplot as plt

## define a potential class
from abc import ABC, abstractmethod

ArrayLike = np.ndarray | float

#================= Parent scalar field class =======================
class ScalarPotential(ABC):
    """
    Full potential: V(phi) = 1/2 m^2 phi^2 + U(phi)
    Subclasses implement ONLY U (the non-mass part).
    """

    def __init__(self, mass: float = 0.0):
        self.mass = float(mass)

    # ----- Subclass API: implement U only -----
    @abstractmethod
    def U(self, phi: ArrayLike) -> ArrayLike: ...

    @abstractmethod
    def dU(self, phi: ArrayLike) -> ArrayLike: ...

    @abstractmethod
    def d2U(self, phi: ArrayLike) -> ArrayLike: ...

    # ----- Provided automatically: full V -----
    def V(self, phi: ArrayLike) -> ArrayLike:
        return 0.5 * (self.mass**2) * (phi**2) + self.U(phi) # U is part of potential without mass

    def dV(self, phi: ArrayLike) -> ArrayLike:
        return (self.mass**2) * phi + self.dU(phi) # dU no mass term

    def d2V(self, phi: ArrayLike) -> ArrayLike:
        return self.mass**2 + self.d2U(phi) # d2U no mass term


#=======  the phi^4 potential class =========================================
class QuarticPotential(ScalarPotential):
    """
    A class implementing a phi^4 potential for a scalar field 
    and its derivatives.

    V(phi) includes mass term, this is inherited from parent class.
    U(phi) does *not* include mass term -- useful for solving field equations.

    Units are not specified here.
    """

    def __init__(self,
                 V0=0.0, # constant part
                 mass=0.0, # mass, default is zero
                 lam=1.0e-10): # coupling constant

        super().__init__(mass=mass) # initiate parent class, which includes mass
        self.V0 = V0                  
        self.lam = lam
        
        return None

    
    def U(self,phi):
        phi=np.asarray(phi)
        u = self.V0 + 0.25*self.lam*(phi**4)
        return u

    def dU(self,phi):
        phi=np.asarray(phi)
        du = self.lam*(phi**3)
        return du

    def d2U(self,phi):
        phi=np.asarray(phi)
        d2u = 3.0*self.lam*(phi**2)
        return d2u

    def forcing_v(self,v):
        """ 
        v = a*phi - forcing function for background solver
        """
        f = -self.lam*(v**3)
        return f
    

#=============================================================
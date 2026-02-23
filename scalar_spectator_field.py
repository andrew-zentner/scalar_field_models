import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


# Define a class for a mean field of a scalar field
class ScalarSpectatorField:
    """
    A mean field of a spectator scalar field.

    This accepts a potential class to specify the potential 
    and a cosmology class to specify a background cosmology.

    The units are assumed to be the units of H_I, the hubble rate 
    during some early phase.

    So, phi is in units of H_I. 

    V(phi) is in units of H_I^4, and so on.
    """

    def __init__(self,
                 cosmo=None,       # the background cosmology
                 potential=None,   # an object that computes the potential and its derivatives
                 phi0=0.0,         # initial field value at early times
                 xi=0.0,           # coupling to gravity
                 mplanck=4.87e4    # reduced planck mass (8piG)^{-1/2}, sets the unit system
                 #-----------------  EoM is in Hubble units. mplanck = 4.87e4 maximizes hubble
                 #----------------- at inflation to about 5.0e13 GeV.
                 ):   
        """
        Initiate the scalar field.
        """

        self._check_cosmology(cosmo)
        self.cosmo=cosmo

        self._check_potential(potential)
        self.potential=potential

        self.phi0=phi0

        self.xi=xi

        self.mplanck=mplanck   # the planck scale in units of the Hubble, H_I of the cosmology
                               # this sets the scale of the unit system.

        self.phi_array=None    # this will hold the background evolution of the field when computed
        self.phiN_array=None   # the field derivative dphi/dN
        self.N_array=None      # this will be N corresponding to field solution
        self.a_array=None      # this will be a corresponding to field solution
        self.eta_array=None    # this will be eta corresponding to field solution

        return None
#------------------------------------------------
# Done initializing class
#------------------------------------------------

#==============================================================
#== derivative of scalar field EoM, compatible with solve_ivp =
#
#==============================================================
    def dphidN(self,
               N,           # number of efolds
               phi_state    # the state variables
              ):
        """
        The state variable phi_state = [phi,dphi/dN].

        """

        N = min( max(N,-200.0), 20.0 ) # clamps N
        
        hubble = self.cosmo.hubble_N(N)
        ricci = self.cosmo.ricci_N(N)
        alpha = self.cosmo.dlnhubble_dN(N)

        if ( hubble < 1.0e-32 ): 
            hubble = 1.0e-32
            
        phi = phi_state[0] # the field
        u = phi_state[1]   # its first derivative

        dphi = u           # first derivative of the field, by definition

        dv = self.potential.dV(phi) # derivative of potential
        
        ddphi = -(3.0 + alpha)*u - (dv - self.xi*ricci*phi)/(hubble**2)

        derivs = np.array([dphi,ddphi],dtype=float)
    
        return derivs
#---------------------------------------------------------
# End of the derivatives
#---------------------------------------------------------


    def phi_jac(self,
                N,
                phi_state):
        """
        Provides the jacobian for use with Radau integration.
        """
        hubble = self.cosmo.hubble_N(N)
        ricci = self.cosmo.ricci_N(N)
        alpha = self.cosmo.dlnhubble_dN(N)

        phi=phi_state[0]
        phiN=phi_state[1]
        
        d2v = self.potential.d2V(phi) # second derivative of potential
        
        J11 = 0.0
        J12 = 1.0
        J21 = -(d2v-self.xi*ricci)/(hubble**2)
        J22 = -(3.0+alpha)

        jac = np.array([[J11,J12],[J21,J22]],dtype=float)

        return jac
#--------------------------------------------------------
    
###########################################################################
#== Solve for mean field evolution using solve ivp
#   This will store the evolution of the mean field.
#==========================================================================
    def solve_field_evolution(self,
                              N_init=-20.0, # number of efolds before end of inflation to start
                              N_final=10.0,  # number of efolds after inflation to end
                              n_out=4001,  # number of points at which to store solution
                              dense_output=False,
                              method='Radau' # solve_ivp method to use.
                             ):
        """
        Wrapper to solve the equations of motion.
        """

        # set up the initial conditions.
        phi_i = self.phi0
        phiN_i = self.slow_roll_dphi_dN(phi_i,N_init)

        f_i = 1.0e-2 # factor by which these should be satisfied
        rho_i = self.energy_density(N_init,phi_i,phiN_i)
        rho_infl = 3.0*(self.mplanck**2)*(self.cosmo.hubble_N(N_init)**2)

        if ( rho_i > f_i*rho_infl ):
            print(' Warning: this is not a spectator field with these initial conditions.')
            print('         phi_i = ',phi_i)
            print('         rho_i = ',rho_i)
            print(' rho_inflation = ',rho_infl)

        if ( self.xi*(phi_i**2) > f_i*(self.mplanck**2) ):
            print(' Warning: this is not a spectator field. Mplanck rescaling is large.')

        N_span = (N_init,N_final)
        first_step = 1.0e-3*(N_final-N_init)
        phi_start = [phi_i,phiN_i]

        N_eval = np.linspace(N_init,N_final,n_out)

        #print("N_span =", N_span)
        #print("N_eval[min,max] =", N_eval.min(), N_eval.max())
        #print("method =", method)
        
        field_sol = solve_ivp(self.dphidN,
                              N_span,
                              phi_start,
                              method=method,
                              t_eval=N_eval,
                              first_step=first_step,
                              max_step=1.0,
                              jac=self.phi_jac,
                             )

        self.N_array=field_sol.t
        self.phi_array=field_sol.y[0]
        self.phiN_array=field_sol.y[1]
        self.a_array=self.cosmo.a_of_N(self.N_array)
        
        return None
#===============================================================


    
#== slow roll value of dphi/dN, useful for initial conditions ===
    def slow_roll_dphi_dN(self,
                          phi, # value of field
                         N     # value of N(phi)
                         ):

        hubble=self.cosmo.hubble_N(N)
        ricci=self.cosmo.ricci_N(N)

        dv = self.potential.dV(phi)

        dphi_dN = -(dv - self.xi*ricci*phi)/(3.0*(hubble**2))

        return dphi_dN
#---------------------------------------------------------------


#===
# Energy
#===
    def energy_density(self,
                       N,     # e-fold number (time variable)
                       phi,   # field value
                       phiN   # dphi/dN
                      ):

        """
        For minimally-coupled field!
        """
        hubble=self.cosmo.hubble_N(N)
        v=self.potential.V(phi)

        rho = 0.5*(hubble**2)*(phiN**2) + v

        return rho
#===

#===
# pressure
#===
    def pressure(self,
                 N,
                 phi,
                 phiN
                ):
        """
        For minimally coupled field!
        """
        hubble=self.cosmo.hubble_N(N)
        v=self.potential.V(phi)

        p = 0.5*(hubble**2)*(phiN**2) - v

        return p

#===
# EoS
#===
    def field_eos(self,
                  N,
                  phi,
                  phiN
                 ):
        """
        For minimally coupled field.
        """
        hubble=self.cosmo.hubble_N(N)
        v=self.potential.V(phi)

        t = 0.5*(hubble**2)*(phiN**2)

        rho = t+v
        p   = t-v
        w = p/rho

        return w, rho, p # returns all of w, rho, and p
#====

        
        
#============== Check the cosmology class being passed ========================= 
    @staticmethod
    def _check_cosmology(cosmo):
        """
        check that the background cosmology provides the necessary routines.
        """

        if ( cosmo is None ):
            raise ValueError("A cosmological model class must be used.")
        
        #print(' Checking that background cosmology function is sufficient.')
        for name in ("a_of_eta", 
                     "eta_of_a", 
                     "ricci",
                     "ricci_N",
                     "dricci_da", 
                     "hubble",
                     "hubble_N",
                    "dlnhubble_dN",
                    "a_of_N",
                    "N_of_a"):
            if not hasattr(cosmo, name):
                raise TypeError(
                    f"Background object must define `{name}()`"
                )
        
        return None
#==================================================================================

#============== Check the potential class being passed ========================= 
    @staticmethod
    def _check_potential(potential):
        """
        check that the potential provides the necessary routines.
        """

        if ( potential is None ):
            raise ValueError("A potential model class must be used.")
        
        #print(' Checking that background cosmology function is sufficient.')
        for name in ("V", 
                     "dV", 
                     "d2V"):
            if not hasattr(potential, name):
                raise TypeError(
                    f"Potential object must define `{name}()`"
                )
        
        return None
#==================================================================================

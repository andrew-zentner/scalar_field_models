# The usual stuff
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
# Define a class for a mean field of a scalar field
import sys
import os
module_path=os.path.abspath('/Users/zentner/Work/ScalarCosmo/ToyModels/oscillatory_solvers')
if module_path not in sys.path:
    sys.path.append(module_path)

from scipy.interpolate import PchipInterpolator
import oscillatory_solvers as solvers

class ConformalSpectatorScalar:
    """
    A mean field of a spectator scalar field.

    This is for a "canonical field" often v=a*phi, where 
    phi is the field that appears in the 4D canonical action.

    This accepts a potential class to specify the potential 
    and a cosmology class to specify a background cosmology. 

    The potential classes accept phi=v/a and not v!

    The units are assumed to be the units of H_I, the hubble rate 
    during some early phase.

    So, phi is in units of H_I. 

    V(phi) is in units of H_I^4, and so on.
    """

    def __init__(self,
                 cosmo=None,       # the background cosmology
                 potential=None,   # an object that computes the potential and its derivatives
                 v0=0.0,           # initial field value at early times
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

        self.v0=v0

        self.xi=xi

        self.mplanck=mplanck   # the planck scale in units of the Hubble, H_I of the cosmology
                               # this sets the scale of the unit system.

        # --  Forcing whether provided by potential class or internally
        if callable(getattr(self.potential, "forcing_v", None)):
            self.forcing = self._forcing_override
        else:
            self.forcing = self._forcing_impl
        
        self.solver=None       # solver object used to integrate diff eq
        self.v_array=None      # this will hold the background evolution of the field when computed
        self.dv_array=None     # the field derivative dv/deta
        self.phi_array=None    # store the original scalar field (not conformally scaled)
        self.N_array=None      # this will be N corresponding to field solution
        self.a_array=None      # this will be a corresponding to field solution
        self.eta_array=None    # this will be eta corresponding to field solution

        self.dense_sol=None    # An object that stores information to compute a more densely sampled v(eta) if needed.

        return None
#------------------------------------------------
# Done initializing class
#------------------------------------------------




    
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
                       a,     # scale factor (time variable)
                       v,     # field value
                       dv     # dv/deta
                      ):

        """
        For minimally-coupled field!
        """
        a=np.asarray(a)
        v=np.asarray(v)
        dv=np.asarray(dv)

        phi=v/a # potential in 4d action
        
        hubble=np.asarray( self.cosmo.hubble(a) )
        pot=self.potential.V(phi)

        rho = 0.5*(dv - a*hubble*v)**2 /(a**4) + pot

        return rho
#===

#===
# Pressure
#===
    def pressure(self,
                       a,     # scale factor (time variable)
                       v,     # field value
                       dv     # dv/deta
                      ):

        """
        For minimally-coupled field!
        """
        a=np.asarray(a)
        v=np.asarray(v)
        dv=np.asarray(dv)

        phi=v/a # potential in 4d action
        
        hubble=np.asarray( self.cosmo.hubble(a) )
        pot=self.potential.V(phi)

        p = 0.5*(dv - a*hubble*v)**2 /(a**4) - pot

        return p
#===

#===
# field equation of state, but returns density and pressure too
#===
    def field_eos(self,
                       a,     # scale factor (time variable)
                       v,     # field value
                       dv     # dv/deta
                      ):

        """
        For minimally-coupled field!
        """
        a=np.asarray(a)
        v=np.asarray(v)
        dv=np.asarray(dv)

        phi=v/a # potential in 4d action
        
        hubble=np.asarray( self.cosmo.hubble(a) )
        pot=self.potential.V(phi)

        t = 0.5*(dv - a*hubble*v)**2 /(a**4)

        rho = t + pot
        p = t - pot
        w = p/rho

        return w, rho, p
#===


#=================== Necessary for solving the field EoM =======================
#
#                     Field EoM Block
#
##==============================================================================
    def omega2(self,
               eta
              ):
        """
        squared effective frequency
        """

        eta = np.asarray(eta)
        a = self.cosmo.a_of_eta(eta)
        ricci = self.cosmo.ricci(a)
        
        m = self.potential.mass
        xi = self.xi

        w2 = (a**2) * (m**2 + (1.0/6.0-xi)*ricci)

        return w2
#--------------- End of omega^2(eta) ---------------

    
#--------------- Forcing Implementation -------------
    def _forcing_impl(self,
                v,       # value of the conformally scaled field, v=a*phi
                eta
               ):
        """
        The forcing term for an ERKN-style solver.
        """

        eta=np.asarray(eta)
        a = self.cosmo.a_of_eta(eta)
        phi = v/a
        
        f = -(a**3)*self.potential.dU(phi)
        
        return f
#---------------------------------------------------

    
#----------- Forcing from potential ----------------
    def _forcing_override(self,
                          v,
                          eta
                         ):
        """
        Call forcing from potential.
        """

        f = self.potential.forcing_v(v)
    
        return f
#---------- End forcing from potential --------------


    
#---------- compute dv/deta in slow roll given eta --
    def dv_deta_sr(self,
                   a, 
                   v):
        """
        dv/deta in slow roll at a.
        """

        a=np.asarray(a)
        v=np.asarray(v)
        phi = v/a
        
        h = self.cosmo.hubble(a)
        r = self.cosmo.ricci(a)
        dpot = self.potential.dV(phi) - self.xi*r*phi

        deriv = a*h*v - (a**2)*dpot/(3.0*h)
        
        return deriv
#------------------------------------------------------


 #--------- Solve the field equation and populate solution arrays --------------
    def solve_field_evolution(self,
                              a_init=1.0e-3,
                              a_final=1.0e3,
                              v0=0.0,        # initial value of v = a*phi0
                              dv0=None,      # initial dv/deta, if none use slow roll
                              n_out=5001,    # number of output points
                              method='ERKN'
                            ):
        """ 
        Solve the field equation and store solution.

        Can build a dense output version.
        
        """

        allowed_methods={"ERKN","Magnus"}

        if method not in allowed_methods:
            raise ValueError(f"Unknown method '{method}' passed to solve_field_evolution.")
        
        #--- Set initial conditions
        eta_i = self.cosmo.eta_of_a(a_init)
        eta_f = self.cosmo.eta_of_a(a_final)

        #--- guess initial step size
        w_max = np.max(np.sqrt(np.abs(self.omega2(np.linspace(eta_i,eta_f,n_out)))))
        h0 = 0.1/w_max
        
        if ( dv0 is None ): 
            dv0 = self.dv_deta_sr(a_init,v0)

        if ( method == 'ERKN' ):
            field_solver = solvers.ERKNSolver(omega2=self.omega2,
                                    forcing=self.forcing)
        else:
            field_solver = solvers.MagnusSolver(omega2=self.omega2,
                                                forcing=self.forcing)

        etas, v_sol, v_eta = field_solver.integrate_adaptive(eta_i, eta_f, v0, dv0, h0)
        
        self.v_array = v_sol
        self.dv_array = v_eta
        self.eta_array = etas
        self.a_array = self.cosmo.a_of_eta(etas)
        self.phi_array = (v_sol/self.a_array) # phi = v/a
        self.N_array = np.log(self.a_array)

        return None
#------------------ End of field solver ---------------------------------------|
#------------------------------------------------------------------------------|
#------------------------------------------------------------------------------|

#================ Build an informed way of sampling V''(phi) for use with -----|
#---------------- a mode function solver --------------------------------------|
    def build_eta_dense_from_Upp(
        self,
        *,
        n_probe: int = 20_000,           # coarse probe samples (only used if dense_sol exists)
        frac_tol: float = 5.0e-3,
        abs_tol: float = 1.0e-10,
        dt_min: float | None = None,
        dt_max: float | None = None,
        growth: float = 1.5,
        max_points: int = 50_000_000,
            ):
        """
        Construct a nonuniform eta grid such that successive samples satisfy
    
            |ΔUpp| <= abs_tol + frac_tol * max(|Upp_i|, |Upp_{i+1}|)
    
        Works with or without dense output:
          - If dense_sol exists: probe Upp(eta) on an evenly spaced probe grid via dense.eval.
          - Else: probe Upp on your stored coarse solution arrays (eta_array, phi_array).
        """
    
        if self.eta_array is None or self.phi_array is None:
            raise ValueError("You must solve the field evolution first (eta_array/phi_array missing).")
    
        t0 = float(self.eta_array[0])
        t1 = float(self.eta_array[-1])
        if t1 <= t0:
            raise ValueError("Require eta_array to be increasing with eta_final > eta_init.")
    
        # ---------------------------------------------------------------------
        # Build a probe representation Upp(eta) = d2U(phi(eta))
        # ---------------------------------------------------------------------
        if self.dense_sol is not None:
            # probe on a uniform grid using dense eval
            t_probe = np.linspace(t0, t1, int(n_probe))
            v_probe, _ = self.dense_sol.eval(t_probe)
            a_probe = self.cosmo.a_of_eta(t_probe)
            phi_probe = v_probe / a_probe
            Upp_probe = np.asarray(self.potential.d2U(phi_probe), dtype=float)
        else:
            # fallback: use coarse stored arrays directly
            t_probe = np.asarray(self.eta_array, dtype=float)
            phi_probe = np.asarray(self.phi_array, dtype=float)          
            Upp_probe = np.asarray(self.potential.d2U(phi_probe), dtype=float)
    
            # Ensure monotone increasing probe grid for np.interp
            if not np.all(np.diff(t_probe) > 0):
                idx = np.argsort(t_probe)
                t_probe = t_probe[idx]
                Upp_probe = Upp_probe[idx]
    
        def Upp_t(t):
            return np.interp(t, t_probe, Upp_probe)
    
        # ---------------------------------------------------------------------
        # Choose dt bounds
        # ---------------------------------------------------------------------
        T = t1 - t0
        if dt_min is None:
            dt_min = T / 2.0e6      # much saner default than T/1e9
        if dt_max is None:
            dt_max = T / 2.0e4
    
        dt_min = float(dt_min)
        dt_max = float(dt_max)
        if dt_min <= 0 or dt_max <= 0 or dt_min > dt_max:
            raise ValueError("Bad dt_min/dt_max.")
    
        # ---------------------------------------------------------------------
        # March forward choosing dt so Upp doesn't change too much
        # ---------------------------------------------------------------------
        t_list = [t0]
        t = t0
        dt = min(dt_max, max(dt_min, T / 200_000.0))
        Upp_curr = float(Upp_t(t))
    
        for _ in range(max_points):
            if t >= t1:
                break
    
            dt = min(dt, t1 - t)
            t_try = t + dt
            Upp_try = float(Upp_t(t_try))
    
            dU = abs(Upp_try - Upp_curr)
            tol = abs_tol + frac_tol * max(abs(Upp_curr), abs(Upp_try))
    
            if dU <= tol:
                t = t_try
                Upp_curr = Upp_try
                t_list.append(t)
                dt = min(dt_max, max(dt_min, dt * growth))
                continue
    
            # shrink dt using bisection
            dt_hi = dt
            dt_lo = max(dt_min, dt * 0.2)
    
            # if even dt_min fails, accept dt_min (hard bound)
            t_min_try = t + dt_min
            Upp_min_try = float(Upp_t(t_min_try))
            dU_min = abs(Upp_min_try - Upp_curr)
            tol_min = abs_tol + frac_tol * max(abs(Upp_curr), abs(Upp_min_try))
            if dU_min > tol_min and dt_min <= (t1 - t):
                t = t_min_try
                Upp_curr = Upp_min_try
                t_list.append(t)
                dt = dt_min
                continue
    
            for _bis in range(30):
                dt_mid = 0.5 * (dt_lo + dt_hi)
                t_mid = t + dt_mid
                Upp_mid = float(Upp_t(t_mid))
                dU_mid = abs(Upp_mid - Upp_curr)
                tol_mid = abs_tol + frac_tol * max(abs(Upp_curr), abs(Upp_mid))
    
                if dU_mid <= tol_mid:
                    dt_lo = dt_mid
                else:
                    dt_hi = dt_mid
    
                if (dt_hi - dt_lo) <= 1e-12 * max(1.0, abs(dt_lo)):
                    break
    
            dt = dt_lo
            t = t + dt
            Upp_curr = float(Upp_t(t))
            t_list.append(t)
    
        if t_list[-1] < t1:
            t_list.append(t1)
    
        return np.array(t_list, dtype=float)
#--------------- end  of -----------------------------------------------------|
#--------------- building an informed fine grid of eta for sampling V'' ------|



#--------------- Block of code to refine solutions when V'' is varying -------|
    def find_Upp_refinement_windows(
        self,
        *,
        frac_tol: float = 5e-3,
        abs_tol: float = 1e-10,
        r_trigger: float = 1.0,          # refine where r_i > r_trigger
        pad_steps: int = 5,              # pad window by this many coarse intervals on each side
        min_width_steps: int = 2,        # ignore tiny 1-interval spikes
        max_windows: int = 2000,         # safety
    ):
        """
        Returns a list of windows [(eta_L, eta_R), ...] (inclusive in the sense of covering intervals).
    
        Uses the coarse solution already stored in:
          self.eta_array, self.v_array, self.a_array (or uses cosmo.a_of_eta)
        and defines Upp_i = d2U(phi_i) with phi_i = v_i / a_i.
        """
        if self.eta_array is None or self.v_array is None:
            raise ValueError("Solve field evolution first.")
    
        eta = np.asarray(self.eta_array, dtype=float)
        if not np.all(np.diff(eta) > 0):
            raise ValueError("eta_array must be strictly increasing.")
    
        a = np.asarray(self.a_array, dtype=float) if self.a_array is not None else self.cosmo.a_of_eta(eta)
        v = np.asarray(self.v_array, dtype=float)
        phi = v / a
    
        Upp = np.asarray(self.potential.d2U(phi), dtype=float)
    
        dU = np.abs(np.diff(Upp))
        scale = abs_tol + frac_tol * np.maximum(np.abs(Upp[1:]), np.abs(Upp[:-1]))
        r = dU / np.maximum(scale, 1e-300)
    
        refine = r > r_trigger
    
        # Optional: remove isolated singletons
        if min_width_steps > 1:
            # keep runs of True of length >= min_width_steps
            keep = np.zeros_like(refine, dtype=bool)
            i = 0
            while i < refine.size:
                if not refine[i]:
                    i += 1
                    continue
                j = i
                while j < refine.size and refine[j]:
                    j += 1
                if (j - i) >= min_width_steps:
                    keep[i:j] = True
                i = j
            refine = keep
    
        # Build windows from runs
        windows = []
        i = 0
        while i < refine.size:
            if not refine[i]:
                i += 1
                continue
            j = i
            while j < refine.size and refine[j]:
                j += 1
        
            # run covers interval indices [i, j-1]
            i0 = max(0, i - pad_steps)
        
            # refine has length N-1, valid interval indices are 0..(N-2)
            j0 = min(refine.size - 1, (j - 1) + pad_steps)
        
            eta_L = float(eta[i0])
            eta_R = float(eta[j0 + 1])  # safe: j0+1 <= N-1
        
            windows.append((eta_L, eta_R))
            if len(windows) > max_windows:
                raise RuntimeError(
                    "Too many refinement windows; loosen thresholds or increase pad_steps."
                )
        
            i = j

    
        # Merge overlapping/adjacent windows
        if not windows:
            return []
    
        windows.sort(key=lambda w: w[0])
        merged = [windows[0]]
        for L, R in windows[1:]:
            L0, R0 = merged[-1]
            if L <= R0:  # overlap/adjacent
                merged[-1] = (L0, max(R0, R))
            else:
                merged.append((L, R))
    
        return merged

#-----------------------------------------------------
    def refine_background_in_Upp_windows(
        self,
        *,
        windows: list[tuple[float, float]] | None = None,
        frac_tol: float = 5e-3,
        abs_tol: float = 1e-10,
        r_trigger: float = 1.0,
        pad_steps: int = 5,
        method: str = "ERKN",
        # refinement controls
        max_refine_factor: int = 50,    # max splitting of a coarse interval
        min_substeps: int = 5,          # ensure some refinement once inside a window
        rtol: float = 1e-8,
        atol_x: float = 1e-8,
        atol_v: float = 1e-8,
    ):
        """
        Produces a refined (eta, v, dv) solution by re-integrating only in flagged windows.
    
        Returns:
          eta_ref, v_ref, dv_ref
        and also stores them back into the object (and updates a_array, phi_array, N_array).
        """
        if self.eta_array is None or self.v_array is None or self.dv_array is None:
            raise ValueError("Solve field evolution first.")
    
        # determine windows if not provided
        if windows is None:
            windows = self.find_Upp_refinement_windows(
                frac_tol=frac_tol, abs_tol=abs_tol, r_trigger=r_trigger, pad_steps=pad_steps
            )
        if not windows:
            # nothing to do
            return self.eta_array, self.v_array, self.dv_array
    
        # choose solver
        if method == "ERKN":
            solver = solvers.ERKNSolver(omega2=self.omega2, forcing=self.forcing)
        elif method == "Magnus":
            solver = solvers.MagnusSolver(omega2=self.omega2, forcing=self.forcing)
        else:
            raise ValueError("method must be 'ERKN' or 'Magnus'.")
    
        eta0 = np.asarray(self.eta_array, dtype=float)
        v0 = np.asarray(self.v_array, dtype=float)
        dv0 = np.asarray(self.dv_array, dtype=float)
    
        # helper: get coarse state at eta via PCHIP (shape-preserving)
        from scipy.interpolate import PchipInterpolator
        v_of_eta = PchipInterpolator(eta0, v0, extrapolate=False)
        dv_of_eta = PchipInterpolator(eta0, dv0, extrapolate=False)
    
        # also need coarse Upp to set a local dt cap
        a0 = np.asarray(self.a_array, dtype=float) if self.a_array is not None else self.cosmo.a_of_eta(eta0)
        phi0 = v0 / a0
        Upp0 = np.asarray(self.potential.d2U(phi0), dtype=float)
        Upp_of_eta = PchipInterpolator(eta0, Upp0, extrapolate=True)
    
        # Build refined arrays by stitching: coarse outside windows, refined inside
        eta_ref_parts = []
        v_ref_parts = []
        dv_ref_parts = []
    
        # iterate over windows in increasing eta
        windows = sorted(windows, key=lambda w: w[0])
    
        # current pointer on coarse grid
        cursor = eta0[0]
    
        def append_coarse_segment(eta_L, eta_R):
            # include coarse points in [eta_L, eta_R]
            mask = (eta0 >= eta_L) & (eta0 <= eta_R)
            if np.any(mask):
                eta_ref_parts.append(eta0[mask])
                v_ref_parts.append(v0[mask])
                dv_ref_parts.append(dv0[mask])
    
        for (L, R) in windows:
            L = max(L, float(eta0[0]))
            R = min(R, float(eta0[-1]))
            if R <= L:
                continue
    
            # add coarse segment from cursor up to L
            append_coarse_segment(cursor, L)
    
            # initial conditions at L from coarse interpolants
            xL = float(v_of_eta(L))
            vL = float(dv_of_eta(L))
    
            # choose a refinement output grid inside [L,R]
            # We cap substep size based on expected change in Upp:
            # dt_cap ~ (abs_tol + frac_tol*|Upp|) / |dUpp/dt|
            # Estimate dUpp/dt from coarse interpolant derivative.
            dUpp_deta = Upp_of_eta.derivative()
            # local conservative cap sampled on a probe
            probe = np.linspace(L, R, 200)
            Upp_p = Upp_of_eta(probe)
            dU_p = np.abs(dUpp_deta(probe))
            cap = (abs_tol + frac_tol*np.maximum(np.abs(Upp_p), 0.0)) / np.maximum(dU_p, 1e-300)
            dt_cap = float(np.clip(np.min(cap), (R-L)/ (max_refine_factor*len(probe)), (R-L)))
    
            # enforce at least min_substeps
            n_sub = max(min_substeps, int(np.ceil((R - L) / max(dt_cap, 1e-300))))
            eta_win = np.linspace(L, R, n_sub + 1)
    
            # integrate exactly to these eta points (short interval => not too costly)
            # h0 can be dt_cap or (R-L)/n_sub
            h0 = (R - L) / n_sub
            eta_win, v_win, dv_win = solver.integrate_to_grid(
                t_eval=eta_win,
                x0=xL, v0=vL,
                h0=h0,
                rtol=rtol, atol_x=atol_x, atol_v=atol_v,
            )
    
            # append window results (avoid duplicate at boundary)
            if eta_ref_parts and eta_ref_parts[-1].size > 0 and np.isclose(eta_ref_parts[-1][-1], eta_win[0]):
                eta_win = eta_win[1:]
                v_win = v_win[1:]
                dv_win = dv_win[1:]
    
            eta_ref_parts.append(eta_win)
            v_ref_parts.append(v_win)
            dv_ref_parts.append(dv_win)
    
            cursor = R
    
        # append remaining coarse segment
        append_coarse_segment(cursor, float(eta0[-1]))
    
        eta_ref = np.concatenate(eta_ref_parts)
        v_ref = np.concatenate(v_ref_parts)
        dv_ref = np.concatenate(dv_ref_parts)
    
        # de-duplicate / ensure sorted unique
        idx = np.argsort(eta_ref)
        eta_ref = eta_ref[idx]; v_ref = v_ref[idx]; dv_ref = dv_ref[idx]
        keep = np.ones_like(eta_ref, dtype=bool)
        keep[1:] = np.diff(eta_ref) > 0
        eta_ref = eta_ref[keep]; v_ref = v_ref[keep]; dv_ref = dv_ref[keep]
    
        # store back
        self.eta_array = eta_ref
        self.v_array = v_ref
        self.dv_array = dv_ref
        self.a_array = self.cosmo.a_of_eta(eta_ref)
        self.phi_array = v_ref / self.a_array
        self.N_array = np.log(self.a_array)
    
        return eta_ref, v_ref, dv_ref

#===============================================================================
#===============================================================================
        
        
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
                     "dricci_da", 
                     "hubble"
                    ):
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
                     "d2V",
                     "U",
                     "dU",
                     "d2U"):
            if not hasattr(potential, name):
                raise TypeError(
                    f"Potential object must define `{name}()`"
                )
        
        return None
#==================================================================================
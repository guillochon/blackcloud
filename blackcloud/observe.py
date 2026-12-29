"""What a distant, unresolved observer receives.

A shell element at unit position x arrives early by (R/c) mu, mu = x . n. How much each mu contributes
depends on the shell's radial optical depth tau. For sources spread uniformly in depth, the near side
(mu > 0) contributes mu (1 - e^(-tau/mu)). The inner face of the far side shines across the cavity and
is attenuated once more by the near side, e^(-tau/|mu|). Limits: tau -> 0 weights the whole sphere
equally (delays uniform over 2R/c, transfer |sinc(2fR/c)|); tau >> 1 leaves the near hemisphere
weighted by projected area, 2 mu on [0, 1], with delays spread over R/c.
"""
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import eval_legendre, roots_legendre
from .params import c, k_B, h, LN2
from .thermo import planck_nu


# --- time domain ------------------------------------------------------------------
@lru_cache(maxsize=None)
def _nodes(n):
    """Gauss-Legendre nodes and weights on [-1, 1]."""
    return roots_legendre(n)


def visibility(mu, tau):
    """Relative flux from shell elements at mu = x . n, normalized to a mean of 1 over the sphere."""
    g = lambda m: _visibility(m, tau)
    x, w = _nodes(400)
    m = (x + 1) / 2
    norm = np.sum(w / 2 * (g(m) + g(-m))) / 2
    return g(np.asarray(mu, float)) / norm


def _visibility(mu, tau):
    a = np.maximum(np.abs(mu), 1e-12)
    return a * -np.expm1(-tau / a) * np.where(mu > 0, 1.0, np.exp(-tau / a))


def observed_burst(x, t_arrival, n_hat, R, t_grid, width, tau):
    """Unresolved light curve of a relay wave: each cell emits a Gaussian burst of
    traffic leakage centered on its arrival time; observer along unit vector n_hat."""
    mu = x @ n_hat
    t_obs = t_arrival - R * mu / c
    dt = t_grid[1] - t_grid[0]
    hist, _ = np.histogram(t_obs, bins=np.append(t_grid, t_grid[-1] + dt), weights=visibility(mu, tau))
    lc = gaussian_filter1d(hist.astype(float), width / dt, mode='constant')
    return lc / len(x)


def multipole_transfer(f, R, tau, ell=0, n=4000):
    """Complex transfer G_ell = (1/2) int V(mu) P_ell(mu) e^(i x mu) dmu, x = 2 pi f R / c, of activity
    with angular scale ell. For a transparent shell |G_ell| = |j_ell(x)|. Valid for x < n."""
    q, w = _nodes(n)
    m = (q + 1) / 2
    mu, w = np.concatenate([m, -m]), np.concatenate([w, w]) / 2
    x = 2 * np.pi * np.atleast_1d(f) * R / c
    assert x.max() < n, 'too few quadrature nodes'
    a = w * visibility(mu, tau) * eval_legendre(ell, mu) / 2
    return np.array([np.sum(a * np.exp(1j * xi * mu)) for xi in x])


def shell_transfer(f, R, tau):
    """Amplitude transfer of a frame-simultaneous modulation at frequency f."""
    H = np.abs(multipole_transfer(f, R, tau))
    return H if np.ndim(f) else float(H[0])


def transparent_transfer(f, R):
    """The tau -> 0 limit of shell_transfer."""
    return np.abs(np.sinc(2 * np.asarray(f) * R / c))


def modulation_amplitude(x, n_hat, R, f, tau):
    """Observed fractional amplitude of a frame-simultaneous sinusoidal modulation at
    frequencies f, summed over shell elements at unit positions x (Monte Carlo shell_transfer)."""
    mu = x @ n_hat
    v = visibility(mu, tau)
    return np.abs((v * np.exp(-2j * np.pi * np.outer(f, R * mu / c))).sum(axis=1) / v.sum())


# --- sub-mm communication band ------------------------------------------------------
def doppler_kernel(v_exp, optically_thick, n=401):
    """Line-of-sight velocity distribution of the radiating surface of an expanding shell.
    Thick: only the approaching hemisphere is seen, weight ∝ mu -> p(v) ∝ v on [0, v_exp].
    Thin: whole shell, flat on [-v_exp, v_exp]."""
    if optically_thick:
        v = np.linspace(0, v_exp, n)
        w = v.copy()
    else:
        v = np.linspace(-v_exp, v_exp, n)
        w = np.ones_like(v)
    return v, w / w.sum()


def comm_band_spectrum(nu, p):
    """Brightness temperature seen from outside: the thermal surface at T_out, plus the traffic
    leaking from the outermost tau~1 layer. The excess snr*T_out inside the band is an upper limit: it
    assumes that traffic fills every outgoing mode (see comm_mode_filling for directed links),
    with band edges Doppler-smeared by the outflow (approaching side = blueshift)."""
    v, w = doppler_kernel(p.v_exp, p.tau > 1)
    lo, hi = p.nu_comm - p.B_comm / 2, p.nu_comm + p.B_comm / 2
    excess = np.zeros_like(nu)
    for vi, wi in zip(v, w):
        s = 1 + vi / c  # approaching -> blueshift
        excess += wi * ((nu >= lo * s) & (nu <= hi * s))
    T_cont = h * nu / k_B / np.expm1(h * nu / (k_B * p.T_out))  # Planck brightness temp
    return T_cont, T_cont + p.snr_design * p.T_out * excess


def comm_leak_power(p):
    """Upper limit on the power escaping in the comm band (Rayleigh-Jeans excess over the outer
    surface), reached only if traffic fills every outgoing mode."""
    return 4 * np.pi * p.R_out**2 * np.pi * 2 * k_B * p.snr_design * p.T_out * p.nu_comm**2 / c**2 * p.B_comm


def comm_mode_filling(lam, d, coupling):
    """Fraction of the outgoing modes that the spill of Fresnel-matched nearest-neighbor links fills.
    Links received at per-mode power snr*kT radiate snr*kT*B/coupling, of which 1 - coupling misses the
    receiver. With n S dR = 4 tau and an escape fraction 1/(4 tau), the emergent flux is
    (1 - coupling)/coupling * snr*kT*B/(lam d), against 2 pi snr*kT*B/lam^2 for filled modes."""
    return (1 - coupling) / coupling * lam / (2 * np.pi * d)


def flux_density(L_nu, d):
    return L_nu / (4 * np.pi * d**2)


# Rough point-source sensitivities (order of magnitude only; Jy).
SENSITIVITY_JY = {
    'WISE W3 12um (5sig, AllWISE)': 0.7e-3,
    'WISE W4 22um (5sig, AllWISE)': 5e-3,
    'JWST MIRI F2100W (10sig, 10ks)': 2e-5,
    'ALMA Band 7 continuum (1 hr rms)': 5e-5,
}

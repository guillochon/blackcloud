"""Check the light-travel kernel of blackcloud.observe: S_obs(f) ~ sum (2l+1) C_l |G_l(2 pi f R/c)|^2."""
import sys, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from scipy.special import spherical_jn
from blackcloud.params import CloudParams, c
from blackcloud.observe import multipole_transfer, visibility
p = CloudParams(); R = p.R_out; f_of_x = lambda x: x * c / (2 * np.pi * R)
# 1) transparent limit: |G_l| = |j_l|
for l in [0, 1, 2, 5]:
    x = np.array([0.5, 3.0, 10.0])
    assert np.allclose(np.abs(multipole_transfer(f_of_x(x), R, 1e-7, l)), np.abs(spherical_jn(l, x)), atol=1e-5)
print("transparent limit |G_l| = |j_l|: ok")
# 2) angularly white activity: sum (2l+1)|G_l|^2 is the same at every x -> incoherent cells are not filtered
for tau in (1e-7, p.tau):
    s = [sum((2*l+1)*abs(multipole_transfer(f_of_x(x), R, tau, l, n=600)[0])**2 for l in range(200)) for x in (0.1, 3, 30)]
    print(f"tau={tau:.3g}: sum(2l+1)|G_l|^2 = {s}"); assert np.ptp(s) < 1e-4
# 3) Monte Carlo: 20000 independent cells against sum V^2 / N^2
rng = np.random.default_rng(1); N = 20000; mu = rng.uniform(-1, 1, N); V = visibility(mu, p.tau)
x = 2*np.pi*np.array([0.02, 0.2, 1.0, 2.0])*R/c/86400; E = np.exp(1j*np.outer(x, mu))*V
sim = np.mean([np.abs(E @ (rng.normal(size=N) + 1j*rng.normal(size=N)))**2/2 for _ in range(400)], 0)
print("uncorrelated cells, simulated/predicted:", sim/np.sum(V**2))

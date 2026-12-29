import numpy as np
h,c,k=6.626e-34,2.998e8,1.381e-23
lam=np.linspace(0.3e-6,3e-6,20000)
B=lam**-5/np.expm1(h*c/(lam*k*2800))
R=np.interp(lam*1e9,[580,650,900,1050],[0,1,1,0],left=0,right=0)   # crude TESS response
phiT=np.trapezoid(B*R,lam)/np.trapezoid(B,lam)            # fraction of L* in TESS (resp-weighted)
band=(lam>0.95e-6)&(lam<1.05e-6)
gC=np.trapezoid(R[band],lam[band])/(0.1e-6)                 # mean TESS response over the comm band
print(f"2800 K: response-weighted fraction of L* in TESS band = {phiT:.3f}; mean response over 0.95-1.05 um = {gC:.2f}")
import json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from blackcloud.cells import escape_fraction, fresnel_spill
from blackcloud.params import CloudParams
_opt = json.load(open(ROOT / 'outputs' / 'cells.json'))['optimum']
out = {'tess_fraction_of_L': phiT, 'mean_response_in_band': gC, 'leak_over_tess_flux': {}}
for beta in ('1e-08', '1e-06'):      # the designs whose 1 um band falls inside the TESS bandpass
    assert abs(_opt[beta]['lam'] - 1e-6) < 1e-9
    for fc in [0.995, 0.5, 0.1]:
        # a partial covering has a smaller optical depth, so a larger share of the spill escapes
        leak = _opt[beta]['eta_radiated'] * fc * fresnel_spill(1.0) * escape_fraction(-np.log(1 - fc))
        r = leak * gC / ((1 - fc) * phiT)
        out['leak_over_tess_flux'][f'beta={beta} fc={fc}'] = r
        print(f"beta={beta} f_c={fc:5}: leak/L = {leak:.2e}, leak / transmitted starlight in TESS = {r:.2e}  "
              f"(host dimmed by {-2.5*np.log10(1-fc):.1f} mag)")
json.dump(out, open(ROOT / 'outputs' / 'tess_leak.json', 'w'), indent=2)
# relay ceiling: coordination that has to be communicated at scale l can't vary faster than its relay-crossing time
Rc = CloudParams().light_radius_time / 86400
v = json.load(open(ROOT / 'outputs' / 'cells.json'))['workloads']['cloud']['mesh_speed_c']
for name, v in [("NIR mesh", v), ("backbone ~c", 1.0)]:
    print(f"{name} {v:.2f}c: v/(pi R) = {v/(np.pi*Rc):.3f} 1/d  (P > {np.pi*Rc/v:.0f} d)")

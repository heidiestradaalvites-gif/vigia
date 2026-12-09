import os; _RAIZ = os.path.join(os.environ.get('VIGIA_RAIZ', '.'), '')   # raíz configurable (antes: ruta absoluta de la máquina de trabajo)
# EOF / reduced-rank regression member. Usage: python3 run.py  -> val.npy (June, fit Feb-May only), test.npy (fit Feb-June)
"""Global (field-level) member. Per-variable EOFs (M=60) of the WRF target anomaly (Y - CL[h], or Y - G - CLd[h] if DELTA)
fitted on the fit hours; per UTC hour (pooling hours of the same WRF run within +-12 h, weight 0.2, 00Z alone) and per
variable ridge regression of the EOF coefficients on standardized global predictors: 40 PCs of the 17x13x4 GFS anomaly
field at t, 15 PCs at t-3, t+3, 00Z of the day and UTC-day mean, and the projection of the bilinear GFS anomaly onto the
first 30 WRF EOFs (at t, t-3, t+3, 00Z, day mean). Prediction = CL[h] (+G) + EOF reconstruction. Config chosen on A3 (1st half June)."""
import os, sys
os.environ.setdefault('OMP_NUM_THREADS', '2'); os.environ.setdefault('MKL_NUM_THREADS', '2'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from core import Basis, Prep, ridge_hourly, hora

S = _RAIZ + ''; D = S + 'real/data/'
CFG = dict(K=40, Kx=15, offs=(-3, 3), z00=1, dm=1, gp=1, gp00=1, gpd=1, rad=12, wpool=0.2, gpoffs=(-3, 3), lamv=(1.0, 0.5, 5.0, 5.0), M=60, DELTA=0)

def fit_predict(Y, G, X, h, t, fit, Gp, Xp, tp, sel, cfg):
    M = cfg['M']; T = (Y - G) if cfg['DELTA'] else Y
    b = Basis(T, G, X, h, fit, K=60, M=M)
    pr = Prep(G, X, t, b, Mg=30); pp = pr if Gp is None else Prep(Gp, Xp, tp, b, Mg=30)
    Ftr = pr.feats(cfg)[fit]; Fp = pp.feats(cfg)[sel]; hp = pp.h[sel]
    Ctr = b.coefs(T[fit], h[fit])
    Cp = np.zeros((sel.sum(), 4, M))
    for v in range(4):
        Cp[:, v] = ridge_hourly(Ftr, Ctr[:, v], h[fit], Fp, hp, dict(cfg, lam=cfg['lamv'][v]))
    P = b.recon(Cp, hp)
    if cfg['DELTA']: P = P + (G[sel] if Gp is None else Gp[sel])
    P[..., 0] = P[..., 0].clip(0, 100)
    return P.astype(np.float32)

if __name__ == '__main__':
    tr = np.load(D + 'train.npz'); te = np.load(D + 'test.npz')
    Y = tr['Y'].astype(np.float32); X = tr['X'].astype(np.float32); t = tr['times'].astype(str); h = hora(t)
    Xte = te['X'].astype(np.float32); tte = te['times'].astype(str)
    G = np.load(S + 'real/Gtr.npy').astype(np.float32); Gte = np.load(S + 'ideas/analogs_verify/Gte.npy').astype(np.float32)
    fit = t < '2024060100'
    Pv = fit_predict(Y, G, X, h, t, fit, None, None, None, ~fit, CFG)
    np.save(HERE + '/val.npy', Pv); print('val', Pv.shape, np.isnan(Pv).sum(), flush=True)
    fit = np.ones(len(t), bool)
    Pt = fit_predict(Y, G, X, h, t, fit, Gte, Xte, tte, np.ones(len(tte), bool), CFG)
    np.save(HERE + '/test.npy', Pt); print('test', Pt.shape, np.isnan(Pt).sum(), Pt.mean((0, 1, 2)).round(2), flush=True)

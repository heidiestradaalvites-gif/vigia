import os; _RAIZ = os.path.join(os.environ.get('VIGIA_RAIZ', '.'), '')   # raíz configurable (antes: ruta absoluta de la máquina de trabajo)
# wind member: per-pixel/per-hour ridge (hours pooled within the same WRF run, like linear_plus) with the LOCAL GFS
# STENCIL around each WRF pixel as extra features (see core.py). Outputs all 4 variables.
# python3 run.py [val] [test]  (both by default; they can run as two processes) -> val.npy (June, fit Feb-May only) and test.npy (test.npz order, same method refit on all train hours Feb-June)
import os, sys
os.environ.setdefault('OMP_NUM_THREADS', '2'); os.environ.setdefault('MKL_NUM_THREADS', '2')
import numpy as np
O = _RAIZ + 'ideas/wind/'; S = _RAIZ + ''; D = S + 'real/data/'
sys.path.insert(0, O); import core
CFG = dict(st=4, stv=[0, 1, 2, 3], sto=[0], lam=0.3, rad=12, wpool=0.2, dm=1, offs=[-3, 3], pca=20)   # 4x4 GFS stencil (RH,T,U,V anomalies) at t; selected on A3 (1st half June) among 3x3/4x4, UV/all vars, lam, time offsets
if __name__ == '__main__':
    tr = np.load(D + 'train.npz'); te = np.load(D + 'test.npz'); st = np.load(D + 'static.npz')
    Y = tr['Y'].astype(np.float32); X = tr['X'].astype(np.float32); t = tr['times'].astype(str)
    Xte = te['X'].astype(np.float32); tte = te['times'].astype(str)
    G = np.load(S + 'real/Gtr.npy').astype(np.float32); Gte = np.load(S + 'ideas/analogs_verify/Gte.npy').astype(np.float32)
    h = core.hora(t)
    modes = sys.argv[1:] or ['val', 'test']
    if 'val' in modes:
        fit = t < '2024060100'; c = core.Clim(Y, G, X, h, fit); pr = core.Prep(G, X, t, c, st)
        P = core.fit_predict(Y, c, pr, fit, pr, ~fit, CFG)
        assert np.isfinite(P).all(); np.save(O + 'val.npy', P.astype(np.float32)); print('val', P.shape, flush=True)
        del pr
    if 'test' in modes:
        fit = np.ones(len(t), bool); c = core.Clim(Y, G, X, h, fit); pr = core.Prep(G, X, t, c, st); pte = core.Prep(Gte, Xte, tte, c, st)
        P = core.fit_predict(Y, c, pr, fit, pte, np.ones(len(tte), bool), CFG)
        assert np.isfinite(P).all(); np.save(O + 'test.npy', P.astype(np.float32)); print('test', P.shape, P.mean((0, 1, 2)).round(2), flush=True)

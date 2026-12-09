import os; _RAIZ = os.path.join(os.environ.get('VIGIA_RAIZ', '.'), '')   # raíz configurable (antes: ruta absoluta de la máquina de trabajo)
# linear_plus: richer per-pixel/per-hour ridge. Usage: python3 run.py [val] [test]  -> val.npy (June, fit Feb-May), test.npy (fit Feb-June)
"""Richer per-pixel/per-hour ridge. Features per pixel (shared by the 4 targets): intercept, standardized GFS anomaly at t, at 00Z, UTC-day mean, t-3, t+3 (4 vars each), top-20 PCA of the 17x13x4 GFS anomaly field. Hours pooled within the same WRF run (|dk|<=12, weight 0.2, no 23Z->00Z crossing; 00Z fitted alone). Ridge lam=0.3 relative."""
import numpy as np, pandas as pd

def hora(t): return np.array([int(s[-2:]) for s in t])

def idx_offset(t, o):
    p = pd.to_datetime(t, format='%Y%m%d%H'); pos = {k: i for i, k in enumerate(p)}
    return np.array([pos.get(k + pd.Timedelta(hours=o), i) for i, k in enumerate(p)])

def idx_00z(t):
    p = pd.to_datetime(t, format='%Y%m%d%H'); pos = {k: i for i, k in enumerate(p)}
    return np.array([pos.get(k.normalize(), i) for i, k in enumerate(p)])

def day_mean(a, t):
    p = pd.to_datetime(t, format='%Y%m%d%H'); d = p.normalize().values
    out = np.empty_like(a)
    for u in np.unique(d):
        m = d == u; out[m] = a[m].mean(0)
    return out

class Clim:
    """Climatologies / normalizations from fit hours only."""
    def __init__(self, Y, G, X, h, fit, K=20):
        self.cl = np.stack([Y[fit & (h == k)].mean(0) for k in range(24)]).astype(np.float32)
        self.gc = np.stack([G[fit & (h == k)].mean(0) for k in range(24)]).astype(np.float32)
        self.xc = np.stack([X[fit & (h == k)].mean(0) for k in range(24)]).astype(np.float32)
        ag = G[fit] - self.gc[h[fit]]
        self.gsd = ag.std((0, 1, 2)).astype(np.float32)                    # per-variable std of pixel GFS anomaly
        ax = X[fit] - self.xc[h[fit]]
        self.xsd = ax.std((0, 1, 2)).astype(np.float32)
        Z = (ax / self.xsd).reshape(len(ax), -1)
        self.zm = Z.mean(0)
        U, s, Vt = np.linalg.svd(Z - self.zm, full_matrices=False)
        self.V = Vt[:K].T.astype(np.float32); self.psd = (s[:K] / np.sqrt(len(Z))).astype(np.float32)
        self.evr = (s ** 2 / (s ** 2).sum())[:K]

class Prep:
    """Anomaly arrays + index arrays for one contiguous dataset (train or test)."""
    def __init__(self, G, X, t, c, std=True):
        self.t = t; self.h = hora(t)
        sd = c.gsd if std else np.ones(4, np.float32)
        self.ag = ((G - c.gc[self.h]) / sd).astype(np.float32)
        self.i00 = idx_00z(t)
        self.off = {o: idx_offset(t, o) for o in (-6, -3, 3, 6)}
        self.dm = day_mean(self.ag, t)
        Z = (((X - c.xc[self.h]) / c.xsd).reshape(len(X), -1) - c.zm)
        self.pc = (Z @ c.V / c.psd).astype(np.float32)

    def feats(self, idx, cfg):
        n = len(idx); P = 70 * 35
        L = [np.ones((n, P, 1), np.float32), self.ag[idx].reshape(n, P, 4), self.ag[self.i00[idx]].reshape(n, P, 4)]
        if cfg.get('dm'): L.append(self.dm[idx].reshape(n, P, 4))
        for o in cfg.get('offs', ()): L.append(self.ag[self.off[o][idx]].reshape(n, P, 4))
        K = cfg.get('pca', 0)
        if K: L.append(np.broadcast_to(self.pc[idx, None, :K], (n, P, K)))
        return np.concatenate(L, -1)                                            # (n, P, F)

def fit_predict(Ytr, c, prep_tr, fit, prep_p, sel, cfg):
    """Fit on prep_tr rows with fit mask; predict prep_p rows with sel mask. Returns (sel.sum(),70,35,4)."""
    lam = cfg.get('lam', 0.1); rad = cfg.get('rad', 0); wp = cfg.get('wpool', 0.5)
    h = prep_tr.h; hp = prep_p.h[sel]; isel = np.where(sel)[0]
    out = np.zeros((len(isel), 70, 35, 4), np.float32)
    for k in range(24):
        idx_l, w_l = [], []
        for dk in range(-rad, rad + 1):
            kk = k + dk
            if kk < 0 or kk > 23: continue                                       # do not cross 23Z->00Z (WRF re-init)
            if cfg.get('no_pool0') and (k == 0) != (kk == 0): continue
            ii = np.where(fit & (h == kk))[0]; idx_l.append(ii)
            wv = np.exp(-0.5 * (dk / cfg['sig']) ** 2) if cfg.get('sig') else (1.0 if dk == 0 else wp)
            w_l.append(np.full(len(ii), wv, np.float32))
        ii = np.concatenate(idx_l); sw = np.concatenate(w_l)
        Xt = prep_tr.feats(ii, cfg)                                             # (n,P,F)
        ay = (Ytr[ii] - c.cl[h[ii]]).reshape(len(ii), -1, 4)                   # anomaly wrt own hour clim
        Xw = Xt * sw[:, None, None]
        Xp = np.ascontiguousarray(Xt.transpose(1, 2, 0)); Xwp = np.ascontiguousarray(Xw.transpose(1, 0, 2))
        Gm = Xp @ Xwp                                                           # (P,F,F)
        b = Xp @ np.ascontiguousarray((ay * sw[:, None, None]).transpose(1, 0, 2))  # (P,F,4)
        if cfg.get('sp'):                                                       # spatial pooling of normal equations
            from scipy.ndimage import uniform_filter
            sz = (2 * cfg['sp'] + 1, 2 * cfg['sp'] + 1, 1, 1)
            Gm = uniform_filter(Gm.reshape(70, 35, *Gm.shape[1:]), sz, mode='nearest').reshape(Gm.shape)
            b = uniform_filter(b.reshape(70, 35, *b.shape[1:]), sz, mode='nearest').reshape(b.shape)
        F_ = Gm.shape[-1]; R = lam * sw.sum() * np.eye(F_, dtype=np.float32); R[0, 0] = 0
        W = np.linalg.solve(Gm + R, b)                                          # (P,F,4)
        mv = hp == k
        if mv.any():
            Xv = prep_p.feats(isel[mv], cfg)
            out[mv] = c.cl[k] + np.einsum('npf,pfv->npv', Xv, W).reshape(-1, 70, 35, 4)
    out[..., 0] = out[..., 0].clip(0, 100)
    return out

# ---------------------------------------------------------------- main
if __name__ == '__main__':
    import sys, torch, torch.nn.functional as F
    S = _RAIZ + ''; D = S + 'real/data/'; OUT = S + 'ideas/linear_plus/'
    CFG = dict(lam=0.3, dm=1, offs=[-3, 3], pca=20, rad=12, wpool=0.2, no_pool0=1)   # selected on 1st half of June (mask A)
    tr = np.load(D + 'train.npz'); te = np.load(D + 'test.npz'); st = np.load(D + 'static.npz')
    Y = tr['Y'].astype(np.float32); X = tr['X'].astype(np.float32); t = tr['times'].astype(str)
    Xte = te['X'].astype(np.float32); tt = te['times'].astype(str)
    glat, glon, wlat, wlon = [st[k].astype(np.float64) for k in ('gfs_lats', 'gfs_lons', 'wrf_lats', 'wrf_lons')]
    LAT, LON = np.meshgrid(wlat, wlon, indexing='ij')
    gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1; gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
    GRID = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32)
    def bil(Xa):
        x = torch.tensor(Xa).permute(0, 3, 1, 2)
        return F.grid_sample(x, GRID.expand(len(x), -1, -1, -1), align_corners=True).permute(0, 2, 3, 1).numpy()
    G = bil(X); Gte = bil(Xte); h = hora(t)
    modes = sys.argv[1:] or ['val', 'test']
    if 'val' in modes:                                            # fit Feb-May only, predict June
        fit = t < '2024060100'
        c = Clim(Y, G, X, h, fit, K=20); pr = Prep(G, X, t, c)
        P = fit_predict(Y, c, pr, fit, pr, ~fit, CFG)
        np.save(OUT + 'val.npy', P.astype(np.float32)); print('val', P.shape, flush=True)
        try:
            sys.path.insert(0, S + 'ideas'); import evalkit as ek
            R = ek.cargar_referencias()
            print('standalone B', ek.skill(P, 'B'), '| blend NN+LIN+new B', ek.mezcla_skill({'NN': R['NN'], 'LIN': R['LIN'], 'new': P})[0])
        except Exception as e: print('eval skipped', e)
    if 'test' in modes:                                           # refit on all training hours (Feb-June), predict test
        fit = np.ones(len(t), bool)
        c = Clim(Y, G, X, h, fit, K=20); pr = Prep(G, X, t, c); pte = Prep(Gte, Xte, tt, c)
        P = fit_predict(Y, c, pr, fit, pte, np.ones(len(tt), bool), CFG)
        np.save(OUT + 'test.npy', P.astype(np.float32)); print('test', P.shape, P.mean((0, 1, 2)).round(2), flush=True)

import os; _RAIZ = os.path.join(os.environ.get('VIGIA_RAIZ', '.'), '')   # raíz configurable (antes: ruta absoluta de la máquina de trabajo)
"""dayseq: per-pixel / per-hour ridge on GFS anomalies over the whole UTC day (WRF restarts at 00Z each day).
Features per pixel (shared for the 4 targets): intercept, GFS anomaly at t (4 vars, cross-variable), anomalies at
a set of day hours S (e.g. 00,03,...,21Z) or block means over the day, optional day mean and large-scale PCs
(of the 17x13x4 GFS anomaly field) at t and at day hours. Features standardized per variable (TRN std).
Optional pooling of neighbouring hours of the same run (no crossing 23Z->00Z)."""
import numpy as np, pandas as pd

def hora(t): return np.array([int(s[-2:]) for s in t])

def day_index(t):
    """didx[i, j] = index of hour j of the same UTC day as row i (nearest available hour of that day if missing)."""
    p = pd.to_datetime(t, format='%Y%m%d%H'); d = p.normalize().values; h = p.hour.values
    pos = {(dd, hh): i for i, (dd, hh) in enumerate(zip(d, h))}
    out = np.empty((len(t), 24), np.int64)
    days = {}
    for i, dd in enumerate(d): days.setdefault(dd, []).append(i)
    for dd, ii in days.items():
        hs = h[ii]
        for j in range(24):
            k = pos.get((dd, j))
            if k is None: k = ii[int(np.argmin(np.abs(hs - j)))]
            out[ii, j] = k
    return out

class Clim:
    def __init__(self, Y, G, X, h, fit, K=20):
        self.cl = np.stack([Y[fit & (h == k)].mean(0) for k in range(24)]).astype(np.float32)
        self.gc = np.stack([G[fit & (h == k)].mean(0) for k in range(24)]).astype(np.float32)
        self.xc = np.stack([X[fit & (h == k)].mean(0) for k in range(24)]).astype(np.float32)
        self.gsd = (G[fit] - self.gc[h[fit]]).std((0, 1, 2)).astype(np.float32)
        ax = X[fit] - self.xc[h[fit]]; self.xsd = ax.std((0, 1, 2)).astype(np.float32)
        Z = (ax / self.xsd).reshape(len(ax), -1); self.zm = Z.mean(0)
        U, s, Vt = np.linalg.svd(Z - self.zm, full_matrices=False)
        self.V = Vt[:K].T.astype(np.float32); self.psd = (s[:K] / np.sqrt(len(Z))).astype(np.float32)

class Prep:
    def __init__(self, G, X, t, c):
        self.t = t; self.h = hora(t)
        self.ag = ((G - c.gc[self.h]) / c.gsd).astype(np.float32)            # (n,70,35,4)
        self.didx = day_index(t)
        Z = ((X - c.xc[self.h]) / c.xsd).reshape(len(X), -1) - c.zm
        self.pc = (Z @ c.V / c.psd).astype(np.float32)                       # (n,K)

    def feats(self, idx, k, cfg):
        """Features for rows idx used by the model of target hour k."""
        n = len(idx); P = 70 * 35; L = [np.ones((n, P, 1), np.float32), self.ag[idx].reshape(n, P, 4)]
        S = cfg.get('seq', [0])
        if cfg.get('causal'): S = [s for s in S if s <= k]
        S = [s for s in S if not (cfg.get('skip_self') and s == k)]
        for s in S: L.append(self.ag[self.didx[idx, s]].reshape(n, P, 4))
        for (a, b) in cfg.get('blocks', []):                                  # block means over day hours [a,b)
            L.append(self.ag[self.didx[idx][:, a:b]].mean(1).reshape(n, P, 4))
        K = cfg.get('pca', 0)
        if K:
            L.append(np.broadcast_to(self.pc[idx, None, :K], (n, P, K)))
        Ks = cfg.get('pca_seq', 0)
        if Ks:
            for s in cfg.get('pseq', [0, 6, 12, 18]):
                L.append(np.broadcast_to(self.pc[self.didx[idx, s], None, :Ks], (n, P, Ks)))
        return np.concatenate(L, -1)

def fit_predict(Ytr, c, prep_tr, fit, prep_p, sel, cfg):
    lam = cfg.get('lam', 0.3); rad = cfg.get('rad', 0); wp = cfg.get('wpool', 0.5)
    h = prep_tr.h; hp = prep_p.h[sel]; isel = np.where(sel)[0]
    out = np.zeros((len(isel), 70, 35, 4), np.float32)
    for k in range(24):
        idx_l, w_l = [], []
        for dk in range(-rad, rad + 1):
            kk = k + dk
            if kk < 0 or kk > 23: continue
            if (k == 0) != (kk == 0) and cfg.get('no_pool0', 1): continue           # 00Z is special (re-init)
            ii = np.where(fit & (h == kk))[0]; idx_l.append(ii)
            w_l.append(np.full(len(ii), 1.0 if dk == 0 else wp, np.float32))
        ii = np.concatenate(idx_l); sw = np.concatenate(w_l)
        Xt = prep_tr.feats(ii, k, cfg)
        ay = (Ytr[ii] - c.cl[h[ii]]).reshape(len(ii), -1, 4)
        Xp = np.ascontiguousarray(Xt.transpose(1, 2, 0))                         # (P,F,n)
        Xw = np.ascontiguousarray((Xt * sw[:, None, None]).transpose(1, 0, 2))   # (P,n,F)
        Gm = Xp @ Xw
        b = Xp @ np.ascontiguousarray((ay * sw[:, None, None]).transpose(1, 0, 2))
        del Xt, Xw
        F_ = Gm.shape[-1]; R = lam * sw.sum() * np.eye(F_, dtype=np.float32); R[0, 0] = 0
        W = np.linalg.solve(Gm + R, b)                                          # (P,F,4)
        mv = hp == k
        if mv.any():
            Xv = prep_p.feats(isel[mv], k, cfg)
            out[mv] = c.cl[k] + np.einsum('npf,pfv->npv', Xv, W).reshape(-1, 70, 35, 4)
    out[..., 0] = out[..., 0].clip(0, 100)
    return out

# ---------------- main: regenerate val.npy (fit Feb-May, predict June) and test.npy (fit Feb-June, predict test) ----------
if __name__ == '__main__':
    import torch, torch.nn.functional as F
    S = _RAIZ + ''; D = S + 'real/data/'; O = S + 'ideas/dayseq/'
    tr = np.load(D + 'train.npz'); te = np.load(D + 'test.npz'); st = np.load(D + 'static.npz')
    Y = tr['Y'].astype(np.float32); X = tr['X'].astype(np.float32); t = tr['times'].astype(str)
    Xte = te['X'].astype(np.float32); tte = te['times'].astype(str)
    glat, glon, wlat, wlon = [st[k].astype(np.float64) for k in ('gfs_lats', 'gfs_lons', 'wrf_lats', 'wrf_lons')]
    LAT, LON = np.meshgrid(wlat, wlon, indexing='ij')
    gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1; gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
    GRID = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32)
    def bil(Xa):
        x = torch.tensor(Xa).permute(0, 3, 1, 2)
        return F.grid_sample(x, GRID.expand(len(x), -1, -1, -1), align_corners=True).permute(0, 2, 3, 1).numpy()
    G = bil(X); Gte = bil(Xte)
    CFG = {"lam": 0.3, "seq": [0], "blocks": [[0, 6], [6, 12], [12, 18], [18, 24]], "pca": 20, "pca_seq": 5, "rad": 6, "wpool": 0.3}
    h = hora(t)
    # validation: fit only on t < 2024060100
    fit = t < '2024060100'; c = Clim(Y, G, X, h, fit); pr = Prep(G, X, t, c)
    Pv = fit_predict(Y, c, pr, fit, pr, ~fit, CFG); np.save(O + 'val.npy', Pv.astype(np.float32)); print('val', Pv.shape)
    # test: same method refit on all training hours (Feb-June); climatologies/PCA from all training hours
    fit = np.ones(len(t), bool); c = Clim(Y, G, X, h, fit); pr = Prep(G, X, t, c); pte = Prep(Gte, Xte, tte, c)
    Pt = fit_predict(Y, c, pr, fit, pte, np.ones(len(tte), bool), CFG); np.save(O + 'test.npy', Pt.astype(np.float32))
    print('test', Pt.shape, Pt.mean((0, 1, 2)).round(2))

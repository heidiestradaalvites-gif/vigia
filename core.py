"""EOF / reduced-rank regression member.
Target: WRF anomaly A = Y - CL[h] (CL = per-hour climatology of fit hours) -> per-variable EOFs (M comps, fit hours only).
Predictors (global, per hour): PCs of the standardized 17x13x4 GFS anomaly field at t, t-3, t+3, 00Z of the day, UTC-day mean,
optionally block means; plus projection of the bilinear-GFS anomaly (G - GC[h]) onto the WRF EOFs ("GFS-implied coefficients")
at t / 00Z / day mean. Model: per UTC hour ridge (pooling neighbouring hours of the same WRF run, 00Z alone) on the
standardized predictors -> EOF coefficients. Prediction = CL[h] + reconstruction."""
import numpy as np, pandas as pd

def hora(t): return np.array([int(s[-2:]) for s in t])

def idx_offset(t, o):
    p = pd.to_datetime(t, format='%Y%m%d%H'); pos = {k: i for i, k in enumerate(p)}
    return np.array([pos.get(k + pd.Timedelta(hours=o), i) for i, k in enumerate(p)])

def idx_00z(t):
    p = pd.to_datetime(t, format='%Y%m%d%H'); pos = {k: i for i, k in enumerate(p)}
    return np.array([pos.get(k.normalize(), i) for i, k in enumerate(p)])

def day_mean(a, t, hours=None):
    p = pd.to_datetime(t, format='%Y%m%d%H'); d = p.normalize().values; hh = p.hour.values
    out = np.empty_like(a)
    for u in np.unique(d):
        m = d == u; mm = m if hours is None else m & np.isin(hh, hours)
        if not mm.any(): mm = m
        out[m] = a[mm].mean(0)
    return out

class Basis:
    """Climatologies, GFS PCA and WRF EOFs from fit hours only."""
    def __init__(self, Y, G, X, h, fit, K=40, M=60):
        self.cl = np.stack([Y[fit & (h == k)].mean(0) for k in range(24)]).astype(np.float32)
        self.gc = np.stack([G[fit & (h == k)].mean(0) for k in range(24)]).astype(np.float32)
        self.xc = np.stack([X[fit & (h == k)].mean(0) for k in range(24)]).astype(np.float32)
        ax = X[fit] - self.xc[h[fit]]; self.xsd = ax.std((0, 1, 2)).astype(np.float32)
        Z = (ax / self.xsd).reshape(len(ax), -1).astype(np.float64); self.zm = Z.mean(0)
        U, s, Vt = np.linalg.svd(Z - self.zm, full_matrices=False)
        self.V = Vt[:K].T; self.psd = s[:K] / np.sqrt(len(Z))
        self.E = []; self.esd = []; self.evr = []
        for v in range(4):
            A = (Y[fit][..., v] - self.cl[h[fit]][..., v]).reshape(fit.sum(), -1).astype(np.float64)
            U, s, Vt = np.linalg.svd(A, full_matrices=False)          # anomaly mean ~0 per pixel by construction
            self.E.append(Vt[:M].T); self.esd.append(s[:M] / np.sqrt(len(A))); self.evr.append((s ** 2 / (s ** 2).sum())[:M])
        self.K, self.M = K, M

    def coefs(self, Y, h):
        """EOF coefficients of the WRF anomaly: (n, 4, M)."""
        out = np.empty((len(Y), 4, self.M))
        for v in range(4):
            out[:, v] = (Y[..., v] - self.cl[h][..., v]).reshape(len(Y), -1) @ self.E[v]
        return out

    def recon(self, C, h):
        """C (n,4,M) -> field (n,70,35,4) = CL[h] + sum."""
        out = np.empty((len(C), 70, 35, 4), np.float32)
        for v in range(4):
            out[..., v] = self.cl[h][..., v] + (C[:, v] @ self.E[v].T).reshape(len(C), 70, 35)
        return out

class Prep:
    """Global per-hour predictors for one contiguous dataset."""
    def __init__(self, G, X, t, b, Mg=20):
        self.t = t; self.h = hora(t); n = len(t)
        Z = ((X - b.xc[self.h]) / b.xsd).reshape(n, -1) - b.zm
        self.pc = (Z @ b.V / b.psd)                                           # (n,K) standardized
        ag = G - b.gc[self.h]
        gp = np.stack([(ag[..., v].reshape(n, -1) @ b.E[v][:, :Mg]) / b.esd[v][:Mg] for v in range(4)], 1)
        self.gp = gp.reshape(n, -1)                                           # (n,4*Mg)
        self.i00 = idx_00z(t); self.off = {o: idx_offset(t, o) for o in (-6, -3, 3, 6)}
        self.pcd = day_mean(self.pc, t); self.gpd = day_mean(self.gp, t)

    def feats(self, cfg):
        K = cfg.get('K', 40); Kx = cfg.get('Kx', 15); L = [self.pc[:, :K]]
        for o in cfg.get('offs', (-3, 3)): L.append(self.pc[self.off[o], :Kx])
        if cfg.get('z00', 1): L.append(self.pc[self.i00, :Kx])
        if cfg.get('dm', 1): L.append(self.pcd[:, :Kx])
        if cfg.get('gp', 1):
            L.append(self.gp)
            if cfg.get('gp00', 1): L.append(self.gp[self.i00])
            if cfg.get('gpd', 1): L.append(self.gpd)
            for o in cfg.get('gpoffs', ()): L.append(self.gp[self.off[o]])
        return np.concatenate(L, 1)

def ridge_hourly(Ftr, Ctr, htr, Fp, hp, cfg):
    """Per-hour ridge on coefficients with pooling. Ftr (n,F), Ctr (n,T). Returns (len(Fp),T)."""
    lam = cfg.get('lam', 1.0); rad = cfg.get('rad', 6); wp = cfg.get('wpool', 0.3)
    mu = Ftr.mean(0); sd = Ftr.std(0) + 1e-6; Ftr = (Ftr - mu) / sd; Fp = (Fp - mu) / sd
    out = np.zeros((len(Fp), Ctr.shape[1]))
    for k in range(24):
        mv = hp == k
        if not mv.any(): continue
        idx, w = [], []
        for dk in range(-rad, rad + 1):
            kk = k + dk
            if kk < 0 or kk > 23 or ((k == 0) != (kk == 0)): continue
            ii = np.where(htr == kk)[0]; idx.append(ii); w.append(np.full(len(ii), 1.0 if dk == 0 else wp))
        ii = np.concatenate(idx); sw = np.concatenate(w)
        Xk = np.concatenate([np.ones((len(ii), 1)), Ftr[ii]], 1); Xw = Xk * sw[:, None]
        R = lam * sw.sum() * np.eye(Xk.shape[1]); R[0, 0] = 0
        W = np.linalg.solve(Xk.T @ Xw + R, Xw.T @ Ctr[ii])
        out[mv] = np.concatenate([np.ones((mv.sum(), 1)), Fp[mv]], 1) @ W
    return out

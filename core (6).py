"""wind member core: per-pixel / per-hour ridge (hours pooled within the same WRF run, like linear_plus) whose
features add the LOCAL GFS STENCIL (nearest GFS points around each WRF pixel) and nonlinear wind features.
All arrays float32; features built per pixel chunk to keep RAM low."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2'); os.environ.setdefault('MKL_NUM_THREADS', '2')
import numpy as np, pandas as pd, torch
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '2')))

def hora(t): return np.array([int(s[-2:]) for s in t])

def idx_offset(t, o):
    p = pd.to_datetime(t, format='%Y%m%d%H'); pos = {k: i for i, k in enumerate(p)}
    return np.array([pos.get(k + pd.Timedelta(hours=o), i) for i, k in enumerate(p)])

def idx_00z(t):
    p = pd.to_datetime(t, format='%Y%m%d%H'); pos = {k: i for i, k in enumerate(p)}
    return np.array([pos.get(k.normalize(), i) for i, k in enumerate(p)])

def day_mean(a, t):
    d = pd.to_datetime(t, format='%Y%m%d%H').normalize().values; out = np.empty_like(a)
    for u in np.unique(d):
        m = d == u; out[m] = a[m].mean(0)
    return out

def stencil(static, size=3):
    """(P, size*size) flat indices into the 17x13 GFS grid of the GFS points around each WRF pixel (row-major WRF, row 0 = south)."""
    glat, glon, wlat, wlon = [static[k].astype(np.float64) for k in ('gfs_lats', 'gfs_lons', 'wrf_lats', 'wrf_lons')]
    LAT, LON = np.meshgrid(wlat, wlon, indexing='ij')
    fr = (LAT - glat[0]) / (glat[1] - glat[0]); fc = (LON - glon[0]) / (glon[1] - glon[0])
    if size % 2: r0 = np.rint(fr).astype(int) - size // 2; c0 = np.rint(fc).astype(int) - size // 2
    else: r0 = np.floor(fr).astype(int) - (size // 2 - 1); c0 = np.floor(fc).astype(int) - (size // 2 - 1)
    dr, dc = np.meshgrid(np.arange(size), np.arange(size), indexing='ij')
    R = (r0[..., None, None] + dr).clip(0, 16); C = (c0[..., None, None] + dc).clip(0, 12)
    return (R * 13 + C).reshape(70 * 35, size * size)

class Clim:
    def __init__(self, Y, G, X, h, fit, K=20):
        self.cl = np.stack([Y[fit & (h == k)].mean(0) for k in range(24)]).astype(np.float32)
        self.gc = np.stack([G[fit & (h == k)].mean(0) for k in range(24)]).astype(np.float32)
        self.xc = np.stack([X[fit & (h == k)].mean(0) for k in range(24)]).astype(np.float32)
        self.gsd = np.stack([(G[fit][..., v] - self.gc[h[fit]][..., v]).std() for v in range(4)]).astype(np.float32)
        ax = X[fit] - self.xc[h[fit]]; self.xsd = ax.std((0, 1, 2)).astype(np.float32)
        Z = (ax / self.xsd).reshape(len(ax), -1); self.zm = Z.mean(0)
        U, s, Vt = np.linalg.svd(Z - self.zm, full_matrices=False)
        self.V = Vt[:K].T.astype(np.float32); self.psd = (s[:K] / np.sqrt(len(Z))).astype(np.float32)
        # nonlinear wind feature normalisation (raw bilinear GFS wind of fit hours)
        Uf, Vf = G[fit][..., 2], G[fit][..., 3]; Sf = np.sqrt(Uf ** 2 + Vf ** 2)
        self.ssd = float(Sf.std()); self.smean = float(Sf.mean()); self.usd = float(G[fit][..., 2:].std())

class Prep:
    def __init__(self, G, X, t, c, static):
        self.t = t; self.h = hora(t); n = len(t)
        self.G = G
        self.ag = ((G - c.gc[self.h]) / c.gsd).astype(np.float32)                 # (n,70,35,4)
        self.ax = ((X - c.xc[self.h]) / c.xsd).astype(np.float32).reshape(n, 17 * 13, 4)
        self.i00 = idx_00z(t); self.off = {o: idx_offset(t, o) for o in (-6, -3, 3, 6)}
        self.dm = day_mean(self.ag, t)
        Z = self.ax.reshape(n, -1) - c.zm; self.pc = (Z @ c.V / c.psd).astype(np.float32)
        self.st = {s: stencil(static, s) for s in (2, 3, 4)}
        self.c = c

    def _tidx(self, idx, o):
        if o == 0: return idx
        if o == 'z': return self.i00[idx]
        return self.off[o][idx]

    def feats(self, idx, pix, cfg):
        """(n, len(pix), F) features for rows idx and flat pixel indices pix."""
        n = len(idx); Pc = len(pix); ag = self.ag.reshape(len(self.ag), -1, 4)
        I = lambda a, r: a[r[:, None], pix[None, :]]
        L = [np.ones((n, Pc, 1), np.float32), I(ag, idx)]
        L.append(I(ag, self.i00[idx]))
        if cfg.get('dm', 1): L.append(I(self.dm.reshape(len(self.dm), -1, 4), idx))
        for o in cfg.get('offs', (-3, 3)): L.append(I(ag, self.off[o][idx]))
        K = cfg.get('pca', 20)
        if K: L.append(np.broadcast_to(self.pc[idx, None, :K], (n, Pc, K)))
        ss = cfg.get('st', 0)
        if ss:
            sidx = self.st[ss][pix]                                                  # (Pc, S)
            vv = cfg.get('stv', [2, 3])
            for o in cfg.get('sto', [0]):
                A = self.ax[self._tidx(idx, o)][:, :, vv]                            # (n, 221, nv)
                L.append(A[:, sidx].reshape(n, Pc, -1))                              # (n,Pc,S*nv)
        if cfg.get('nl'):
            for o in cfg.get('nlo', [0]):
                Gr = I(self.G.reshape(len(self.G), -1, 4), self._tidx(idx, o))
                U, V = Gr[..., 2], Gr[..., 3]; Sp = np.sqrt(U ** 2 + V ** 2)
                c = self.c; f = [(Sp - c.smean) / c.ssd, U * Sp / c.usd ** 2, V * Sp / c.usd ** 2]
                if cfg['nl'] >= 2: f += [np.maximum(U, 0) / c.usd, np.maximum(V, 0) / c.usd]
                if cfg['nl'] >= 3:
                    rh = Gr[..., 0] / 100.; f += [rh * U / c.usd, rh * V / c.usd]
                L.append(np.stack(f, -1).astype(np.float32))
        return np.concatenate(L, -1)

def fit_predict(Ytr, c, ptr, fit, pp, sel, cfg, hours=range(24), nchunk=10):
    lam = cfg.get('lam', 0.3); rad = cfg.get('rad', 12); wp = cfg.get('wpool', 0.2); delta = cfg.get('delta', 0)
    h = ptr.h; hp = pp.h[sel]; isel = np.where(sel)[0]
    out = np.full((len(isel), 70 * 35, 4), np.nan, np.float32)
    chunks = np.array_split(np.arange(70 * 35), nchunk)
    Yf = Ytr.reshape(len(Ytr), -1, 4); clf = c.cl.reshape(24, -1, 4)
    Gtr = ptr.G.reshape(len(ptr.G), -1, 4); Gp = pp.G.reshape(len(pp.G), -1, 4)
    for k in hours:
        mv = hp == k
        if not mv.any(): continue
        idx_l, w_l = [], []
        for dk in range(-rad, rad + 1):
            kk = k + dk
            if kk < 0 or kk > 23: continue
            if (k == 0) != (kk == 0): continue
            ii = np.where(fit & (h == kk))[0]; idx_l.append(ii)
            w_l.append(np.full(len(ii), 1.0 if dk == 0 else wp, np.float32))
        ii = np.concatenate(idx_l); sw = np.concatenate(w_l); iv = isel[mv]
        for pix in chunks:
            Xt = ptr.feats(ii, pix, cfg)                                                 # (n,Pc,F)
            J = lambda a, r: a[r[:, None], pix[None, :]]
            if delta: ay = J(Yf, ii) - J(Gtr, ii)
            else: ay = J(Yf, ii) - clf[h[ii][:, None], pix[None, :]]
            tX = torch.from_numpy(np.ascontiguousarray(Xt.transpose(1, 0, 2)))           # (Pc,n,F)
            tw = torch.from_numpy(sw)[None, :, None]
            Gm = torch.bmm(tX.transpose(1, 2), tX * tw)
            b = torch.bmm(tX.transpose(1, 2), torch.from_numpy(np.ascontiguousarray(ay.transpose(1, 0, 2))) * tw)
            del Xt, tX
            F_ = Gm.shape[-1]; R = lam * float(sw.sum()) * torch.eye(F_); R[0, 0] = 0
            W = torch.linalg.solve((Gm + R).double(), b.double()).float()                # (Pc,F,4)
            Xv = torch.from_numpy(np.ascontiguousarray(pp.feats(iv, pix, cfg)))
            base = J(Gp, iv) if delta else clf[k][pix][None]
            out[np.where(mv)[0][:, None], pix[None, :]] = base + torch.einsum('npf,pfv->npv', Xv, W).numpy()
    out = out.reshape(len(isel), 70, 35, 4); out[..., 0] = out[..., 0].clip(0, 100)
    return out

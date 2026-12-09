import os; _RAIZ = os.path.join(os.environ.get('VIGIA_RAIZ', '.'), '')   # raíz configurable (antes: ruta absoluta de la máquina de trabajo)
# Analog ensemble of the downscaling delta (WRF - bilinear GFS) per UTC hour.
# For each target hour: descriptor = GFS anomalies (vs per-hour GFS climatology of the fit set, standardized per variable,
# wind weighted x1.5) on a box around the WRF domain (GFS rows 5:12, cols 3:9) at t-2..t+2 and at 00Z of the same day,
# PCA(20) fitted on the fit set. Find the K=15 nearest fit hours with the same UTC hour, Gaussian weights
# exp(-(d/median d)^2), prediction = bilinear GFS(t) + weighted mean of (Y - bilinear GFS) of the analogs.
# Usage: python3 run.py            -> val.npy (fit Feb-May, predict June)  and  test.npy (fit Feb-June, predict test)
import numpy as np, pandas as pd, torch, torch.nn.functional as F, os
S = _RAIZ + ''; D = S + 'real/data/'; OUT = S + 'ideas/analogs/'
K, NCOMP, BOX, VW, OFFS = 15, 20, (5, 12, 3, 9), (1, 1, 1.5, 1.5), (-2, -1, 0, 1, 2)
tr = np.load(D + 'train.npz'); te = np.load(D + 'test.npz'); st = np.load(D + 'static.npz')
X = tr['X'].astype(np.float32); Y = tr['Y'].astype(np.float32); t = tr['times'].astype(str)
Xte = te['X'].astype(np.float32); tte = te['times'].astype(str)
glat, glon, wlat, wlon = [st[k].astype(np.float64) for k in ('gfs_lats', 'gfs_lons', 'wrf_lats', 'wrf_lons')]
LAT, LON = np.meshgrid(wlat, wlon, indexing='ij')
gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1; gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
GRID = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32)
def bil(A):
    x = torch.tensor(A).permute(0, 3, 1, 2); return F.grid_sample(x, GRID.expand(len(x), -1, -1, -1), align_corners=True).permute(0, 2, 3, 1).numpy()
def hora(ts): return np.array([int(s[-2:]) for s in ts])
def idx_offset(ts, horas):
    p = pd.to_datetime(ts, format='%Y%m%d%H'); pos = {k: i for i, k in enumerate(p)}
    return np.array([pos.get(k + pd.Timedelta(hours=horas), i) for i, k in enumerate(p)])
def idx_00z(ts):
    p = pd.to_datetime(ts, format='%Y%m%d%H'); pos = {k: i for i, k in enumerate(p)}
    return np.array([pos.get(k.normalize(), i) for i, k in enumerate(p)])
def descriptors(XX, ts, gc, sd):
    AX = (XX - gc[hora(ts)]) / sd * np.asarray(VW, np.float32); r0, r1, c0, c1 = BOX; AX = AX[:, r0:r1, c0:c1]
    parts = [AX[idx_offset(ts, o)] for o in OFFS] + [AX[idx_00z(ts)]]
    return np.concatenate([p.reshape(len(XX), -1) for p in parts], 1).astype(np.float32)
def predict(fit_m, Xq, tq, Gq):
    """fit on train hours fit_m; predict the hours of (Xq, tq) whose bilinear GFS is Gq."""
    h = hora(t); hq = hora(tq)
    gc = np.stack([X[fit_m & (h == k)].mean(0) for k in range(24)])
    sd = np.array([(X[fit_m] - gc[h[fit_m]])[..., v].std() for v in range(4)], np.float32)
    Dt = descriptors(X, t, gc, sd); Dq = descriptors(Xq, tq, gc, sd)
    fi = np.where(fit_m)[0]; mu = Dt[fi].mean(0); V = np.linalg.svd(Dt[fi] - mu, full_matrices=False)[2][:NCOMP]
    Zf = (Dt[fi] - mu) @ V.T; Zq = (Dq - mu) @ V.T
    Dl = (Y[fi] - G[fi]).astype(np.float32); hf = h[fi]
    P = np.zeros(Gq.shape, np.float32)
    for k in range(24):
        mq = np.where(hq == k)[0]; cand = np.where(hf == k)[0]
        if len(mq) == 0: continue
        d2 = ((Zq[mq, None, :] - Zf[None, cand, :]) ** 2).sum(-1)
        for j, q in enumerate(mq):
            o = np.argsort(d2[j])[:K]; d = np.sqrt(d2[j, o]); w = np.exp(-(d / (np.median(d) + 1e-6)) ** 2); w /= w.sum()
            P[q] = Gq[q] + np.tensordot(w, Dl[cand[o]], 1)
    P[..., 0] = P[..., 0].clip(0, 100)
    return P
G = bil(X)
VAL = t >= '2024060100'
Pv = predict(~VAL, X[VAL], t[VAL], G[VAL]); np.save(OUT + 'val.npy', Pv); print('val', Pv.shape)
Pt = predict(np.ones(len(t), bool), Xte, tte, bil(Xte)); np.save(OUT + 'test.npy', Pt); print('test', Pt.shape, Pt.mean((0, 1, 2)).round(2))
try:
    import sys; sys.path.insert(0, S + 'ideas'); from evalkit import skill, cargar_referencias, mezcla_skill
    R = cargar_referencias(); print('standalone A', skill(Pv, 'A'), 'B', skill(Pv, 'B'))
    print('blend NN+LIN+AN (B)', mezcla_skill({'NN': R['NN'], 'LIN': R['LIN'], 'AN': Pv}))
    print('blend NN+LIN (B)', mezcla_skill({'NN': R['NN'], 'LIN': R['LIN']})[0])
except Exception as e: print('eval skipped', e)

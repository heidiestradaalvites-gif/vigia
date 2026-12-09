# GFS de cada hora llevado a la grilla de 3 km por interpolación bilineal (misma función bil() de ana2.py y de los miembros).
# Escribe real/Gtr.npy (train, 2935 h) e ideas/analogs_verify/Gte.npy (test, 792 h), que usan evalkit, eof, wind y make_v47.
# Antes salían de ana2.py (Gtr) e ideas/analogs_verify/v2.py (Gte); aquí van juntos y sin los experimentos de esos scripts.
# Uso: VIGIA_RAIZ=. python3 gfs_bilineal.py
import os, numpy as np, torch, torch.nn.functional as F
_RAIZ = os.path.join(os.environ.get('VIGIA_RAIZ', '.'), '')
d = _RAIZ + 'real/data'
tr = np.load(d + '/train.npz'); te = np.load(d + '/test.npz'); st = np.load(d + '/static.npz')
glat, glon, wlat, wlon = [st[k].astype(np.float64) for k in ('gfs_lats', 'gfs_lons', 'wrf_lats', 'wrf_lons')]
LAT, LON = np.meshgrid(wlat, wlon, indexing='ij')
gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1; gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
GRID = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32)
def bil(X):
    x = torch.tensor(X).permute(0, 3, 1, 2); return F.grid_sample(x, GRID.expand(len(x), -1, -1, -1), align_corners=True).permute(0, 2, 3, 1).numpy()
os.makedirs(_RAIZ + 'ideas/analogs_verify', exist_ok=True)
np.save(_RAIZ + 'real/Gtr.npy', bil(tr['X'])); np.save(_RAIZ + 'ideas/analogs_verify/Gte.npy', bil(te['X']))
print('Gtr y Gte listos')

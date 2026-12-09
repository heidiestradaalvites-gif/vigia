import os; _RAIZ = os.path.join(os.environ.get('VIGIA_RAIZ', '.'), '')   # raíz configurable (antes: ruta absoluta de la máquina de trabajo)
# Modelo lineal por píxel y hora (GFS de t y de las 00Z del día, 4 variables cruzadas, ridge 0.1).
# Uso: lin_final.py val   -> ajusta hasta mayo y predice junio (val_lin.npy)
#      lin_final.py test  -> ajusta con todo el train y predice el test (test_lin.npy)
import numpy as np, pandas as pd, sys, torch, torch.nn.functional as F
d=_RAIZ + 'real/data'; out=_RAIZ + ''
tr=np.load(d+'/train.npz'); te=np.load(d+'/test.npz'); st=np.load(d+'/static.npz')
Y=tr['Y'].astype(np.float32); t=tr['times'].astype(str); tt=te['times'].astype(str)
glat,glon,wlat,wlon=[st[k].astype(np.float64) for k in ('gfs_lats','gfs_lons','wrf_lats','wrf_lons')]
LAT,LON=np.meshgrid(wlat,wlon,indexing='ij')
gy=(LAT-glat[0])/(glat[-1]-glat[0])*2-1; gx=(LON-glon[0])/(glon[-1]-glon[0])*2-1
GRID=torch.tensor(np.stack([gx,gy],-1)[None],dtype=torch.float32)
def bil(X):
    x=torch.tensor(X).permute(0,3,1,2); return F.grid_sample(x,GRID.expand(len(x),-1,-1,-1),align_corners=True).permute(0,2,3,1).numpy()
Gtr=bil(tr['X']); Gte=bil(te['X'])
def hora(ts): return np.array([int(s[-2:]) for s in ts])
def i00(ts):
    p=pd.to_datetime(ts,format='%Y%m%d%H'); pos={k:i for i,k in enumerate(p)}
    return np.array([pos.get(k.normalize(), i) for i,k in enumerate(p)])
modo=sys.argv[1]
if modo=='val':
    fit_m = t<'2024060100'; Gp, tp = Gtr[t>='2024060100'], t[t>='2024060100']; Gp_full, tp_full = Gtr, t; sel = t>='2024060100'
else:
    fit_m = np.ones(len(t),bool); Gp_full, tp_full, sel = Gte, tt, np.ones(len(tt),bool)
h=hora(t); hp=hora(tp_full)
cl=np.stack([Y[fit_m&(h==k)].mean(0) for k in range(24)]); gc=np.stack([Gtr[fit_m&(h==k)].mean(0) for k in range(24)])
ay=Y-cl[h]; ag=Gtr-gc[h]; ag0=ag[i00(t)]
agp=Gp_full-gc[hp]; agp0=agp[i00(tp_full)]
def feats(a,a0): return [np.repeat(a[...,j:j+1],4,-1) for j in range(4)]+[np.repeat(a0[...,j:j+1],4,-1) for j in range(4)]
Ft=feats(ag,ag0); Fp=feats(agp,agp0)
lam=0.1
P=np.zeros((sel.sum(),70,35,4),np.float32); hs=hp[sel]
for k in range(24):
    mt=fit_m&(h==k); mv=hs==k
    Xt=np.stack([np.ones_like(ay[mt])]+[f[mt] for f in Ft],-1)
    Xv=np.stack([np.ones((mv.sum(),70,35,4),np.float32)]+[f[sel][mv] for f in Fp],-1)
    R=lam*len(Xt)*np.eye(Xt.shape[-1]); R[0,0]=0
    w=np.linalg.solve(np.einsum('npqvf,npqvg->pqvfg',Xt,Xt)+R, np.einsum('npqvf,npqv->pqvf',Xt,ay[mt])[...,None])[...,0]
    P[mv]=cl[k]+np.einsum('npqvf,pqvf->npqv',Xv,w)
P[...,0]=P[...,0].clip(0,100)
np.save(out+f'{modo}_lin.npy',P); print(modo,'lineal listo',P.shape, P.mean((0,1,2)).round(2))

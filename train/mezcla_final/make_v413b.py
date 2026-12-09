import os; _RAIZ = os.path.join(os.environ.get('VIGIA_RAIZ', '.'), '')   # raíz configurable (antes: ruta absoluta de la máquina de trabajo)
# NN_total (792 h) = (1-beta)*ensamble v4 (12 redes, reconstruido) + beta*promedio(redes nuevas con snapshots);
# suavizado temporal dentro del mismo día UTC (coef. por variable elegidos en validación); luego receta v4.11: 0.64*mezcla(v4.8 con NN_total) + 0.36*NN_total.
# Uso: python3 make_v413b.py NOMBRE beta cRH,cT,cU,cV [alfa=0.64] nnf/E5_s1000.npy ...
import sys, os, hashlib, subprocess, numpy as np, pandas as pd
S=_RAIZ + ''; E=_RAIZ + 'entrega/'; VARS=['RH','T','U','V']
nombre=sys.argv[1]; beta=float(sys.argv[2]); cs=[float(x) for x in sys.argv[3].split(',')]
rest=sys.argv[4:]; alfa=0.64
if rest and rest[0].startswith('alfa='): alfa=float(rest[0][5:]); rest=rest[1:]
files=rest
te=np.load(S+'real/data/test.npz'); tte=te['times'].astype(str)
P=np.load(S+'v4models/v4_ens.npy').astype(np.float64)
hh=np.array([int(x[-2:]) for x in tte])
if files and beta>0:
    new=np.mean([np.load(S+f) for f in files],0)
    if os.environ.get('IGUALAR_MEDIA')=='1':   # las redes nuevas solo aportan variación: se les quita la diferencia de media (por variable y hora UTC) con el ensamble v4
        for k in range(24):
            m=hh==k
            if m.any(): new[m]-= (new[m]-P[m]).mean((0,1,2))
    P=(1-beta)*P+beta*new
p=pd.to_datetime(tte,format='%Y%m%d%H'); pos={k:i for i,k in enumerate(p)}
def nb(o): return np.array([pos.get(k+pd.Timedelta(hours=o),i) if (k+pd.Timedelta(hours=o)).normalize()==k.normalize() else i for i,k in enumerate(p)])
im,ip=nb(-1),nb(1); Q=P.copy()
for v,c in enumerate(cs): Q[...,v]=c*P[im,...,v]+(1-2*c)*P[...,v]+c*P[ip,...,v]
if os.environ.get('SIN_00Z')=='1': Q[hh==0]=P[hh==0]                 # sin suavizar a las 00Z (reinicio del WRF)
Q[...,0]=Q[...,0].clip(0,100)
sub=pd.read_csv(E+'v4_kaggle/submission.csv'); tpos={k:i for i,k in enumerate(tte)}
pp=sub['id'].str.split('_',expand=True); ti=pp[0].map(tpos).values.astype(int); r=pp[1].astype(int).values; c=pp[2].astype(int).values
nn=sub[['id']].copy()
for k,v in enumerate(VARS): nn[v]=Q[ti,r,c,k].round(3)
print('NN_total vs ensamble v4 (RMS):',{v:round(float(np.sqrt(((nn[v]-sub[v])**2).mean())),3) for v in VARS})
os.makedirs(E+nombre,exist_ok=True); fnn=E+nombre+'/redes_'+nombre+'.csv'; nn.to_csv(fnn,index=False)
out=subprocess.run(['python3',S+'make_v47.py',nombre+'_m',"NN+LIN+LP+AN+DS+G+EOF+WIND",'nn=v4c','nncsv='+fnn],capture_output=True,text=True,env=dict(os.environ,OMP_NUM_THREADS='2'))
assert out.returncode==0, out.stderr[-1500:]
m=pd.read_csv(E+nombre+'_m/submission_'+nombre+'_m.csv'); assert (m['id']==nn['id']).all()
o=nn[['id']].copy()
for v in VARS: o[v]=(alfa*m[v]+(1-alfa)*nn[v]).round(3)
o['RH']=o['RH'].clip(0,100); assert np.isfinite(o[VARS].values).all() and o.shape==(646800,5)
f=E+nombre+'/submission_'+nombre+'.csv'; o.to_csv(f,index=False); print('ok',f,hashlib.sha256(open(f,'rb').read()).hexdigest()[:16])
v411=pd.read_csv(E+'v411/submission_v411.csv'); print('RMS vs v4.11', {v:round(float(np.sqrt(((o[v]-v411[v])**2).mean())),3) for v in VARS})

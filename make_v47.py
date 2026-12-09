import os; _RAIZ = os.path.join(os.environ.get('VIGIA_RAIZ', '.'), '')   # raíz configurable (antes: ruta absoluta de la máquina de trabajo)
# v4.7: mezcla de miembros ajustada SOLO en las horas que evalúa Kaggle (00,03,...,21Z), pesos por variable y 00Z/resto.
# Uso: python3 make_v47.py NOMBRE MIEMBROS [pix=0.5] [split=1] [nn=v4|v5]
import sys, os, hashlib, numpy as np, pandas as pd
sys.path.insert(0,_RAIZ + 'ideas'); sys.path.insert(0,_RAIZ)
from evalkit import *
import blendlib as bl
sys.path.insert(0,_RAIZ + 'ideas/stack')
try: import stack as st          # solo se usa con stack=W35 (no en la v4.11)
except ImportError: st = None
nombre=sys.argv[1]; combo=sys.argv[2].split('+'); opt=dict(a.split('=') for a in sys.argv[3:])
pix=float(opt.get('pix',0)); split=opt.get('split','0')=='1'; nnsrc=opt.get('nn','v4')
M3=h_val%3==0; Yv=Y_val[M3]; Cv=C_val[M3]; hv=h_val[M3]; tv=t_val[M3]; dv=np.array([s[:8] for s in tv]); Av=A[M3]; Bv=B[M3]
def sk(P,m):
    r=np.sqrt(((P[m]-Yv[m])**2).mean((0,1,2))); rc=np.sqrt(((Cv[m]-Yv[m])**2).mean((0,1,2))); return round(float(1-(r/rc).mean()),4)
# ---- validación (junio, modelos entrenados hasta mayo)
if nnsrc in ('v4','v4c'):
    NNv=(np.load(S+'app_run/val_E5.npy')+np.load(S+'app_run/val_E8.npy')+np.load(S+'app_run/val_E9_snap.npy'))/3
else:
    z=np.load(opt['npz']); assert (z['t_val'].astype(str)==t_val).all(); NNv=z['nn_val'].astype(np.float32)
mv={'NN':NNv,'LIN':np.load(S+'val_lin.npy'),'LP':np.load(S+'ideas/linear_plus/val.npy'),'AN':np.load(S+'ideas/analogs/val.npy'),'DS':np.load(S+'ideas/dayseq/val.npy'),'G':G_tr[VAL]}
for k in combo:
    if k not in mv: mv[k]=np.load(S+f'ideas/{k.lower()}/val.npy')     # miembros nuevos: ideas/<nombre>/val.npy
mv={k:mv[k][M3] for k in combo}
STK=None
if opt.get('stack')=='W35': STK=dict(pix=dict(within=True,lam=0.35))
if STK is not None:
    class _B: pass
    def _aj(pv,Y,C,h,d,fm,*a): return st.fit(pv,Y,C,h,d,fm,**STK)
    def _ap(p,pv,C,h,d): return st.apply(p,pv,C,h,d)
    bl=_B(); bl.ajustar=_aj; bl.aplicar=_ap; bl.pesos_txt=st.weights_txt
par=bl.ajustar(mv,Yv,Cv,hv,dv,Av,'00z',split,pix>0,pix or 1); Ph=bl.aplicar(par,mv,Cv,hv,dv)
pi=bl.ajustar(mv,Yv,Cv,hv,dv,Bv,'00z',split,pix>0,pix or 1)
print(nombre,'honesta (ajusta 1.a quincena, mide 2.a, horas cada 3h):',sk(Ph,Bv),'| inversa (2.a->1.a):',sk(bl.aplicar(pi,mv,Cv,hv,dv),Av),'| NN solo:',sk(mv['NN'],Bv) if 'NN' in mv else '-')
par=bl.ajustar(mv,Yv,Cv,hv,dv,np.ones(len(hv),bool),'00z',split,pix>0,pix or 1)
for k,v in bl.pesos_txt(par).items(): print(' ',k,v)
# ---- test
te=np.load(D+'test.npz'); tte=te['times'].astype(str); pos={k:i for i,k in enumerate(tte)}
sub=pd.read_csv(_RAIZ + 'entrega/v4_kaggle/submission.csv')
p=sub['id'].str.split('_',expand=True); tid=p[0].values; r=p[1].astype(int).values; c=p[2].astype(int).values
te_t=np.array(sorted(set(tid))); ti=np.array([pos[x] for x in te_t]); it={x:i for i,x in enumerate(te_t)}; ri=np.array([it[x] for x in tid])
assert len(te_t)==264
def de_csv(df):
    A_=np.zeros((264,70,35,4),np.float32)
    for v,n in enumerate(VARS): A_[ri,r,c,v]=df[n].values
    return A_
if nnsrc=='v4': NNt=de_csv(sub)
elif 'nncsv' in opt:                                   # redes de la v5 en CSV (3 decimales, sin la pérdida del float16)
    o=pd.read_csv(opt['nncsv']); assert (o['id'].values==sub['id'].values).all(); NNt=de_csv(o)
else:
    z=np.load(opt['npz']); tt_=z['t_test'].astype(str); NNt=z['nn_test'].astype(np.float32)[[list(tt_).index(x) for x in te_t]]
mt={'NN':NNt,'LIN':np.load(S+'test_lin.npy')[ti],'LP':np.load(S+'ideas/linear_plus/test.npy')[ti],'AN':np.load(S+'ideas/analogs/test.npy')[ti],'DS':np.load(S+'ideas/dayseq/test.npy')[ti],'G':np.load(S+'ideas/analogs_verify/Gte.npy')[ti]}
for k in combo:
    if k not in mt: mt[k]=np.load(S+f'ideas/{k.lower()}/test.npy')[ti]
mt={k:mt[k] for k in combo}
for k,v in mt.items(): assert v.shape==(264,70,35,4) and np.isfinite(v).all(),k
ht=np.array([int(x[-2:]) for x in te_t]); Ct=CLIM[ht]; dt=np.array([x[:8] for x in te_t])
Pt=bl.aplicar(par,mt,Ct,ht,dt)
out=sub[['id']].copy()
for v,n in enumerate(VARS): out[n]=Pt[ri,r,c,v].round(3)
assert out.shape==(646800,5) and np.isfinite(out[VARS].values).all() and 200<out['T'].min() and out['T'].max()<330 and out[['U','V']].abs().values.max()<60 and out['RH'].between(0,100).all()
os.makedirs(_RAIZ + 'entrega/'+nombre,exist_ok=True); f=_RAIZ + f'entrega/{nombre}/submission_{nombre}.csv'; out.to_csv(f,index=False)
print('ok',f,'sha',hashlib.sha256(open(f,'rb').read()).hexdigest()[:16])
for ref in ['v45/submission_v45.csv','v46/submission_v46.csv','v47/submission_v47.csv']:
    if not os.path.exists(_RAIZ + 'entrega/'+ref): continue   # solo informativo: compara con envíos anteriores si existen
    o=pd.read_csv(_RAIZ + 'entrega/'+ref); print(' cambio RMS vs',ref.split('/')[0],dict(zip(VARS,np.sqrt(((out[VARS].values-o[VARS].values)**2).mean(0)).round(3))))

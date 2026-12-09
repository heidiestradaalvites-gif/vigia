"""Mezcla lineal de miembros: pred = C[h] + c_g,v(+por píxel) + sum_k w_k,g,v * (P_k - C[h]).
Grupos: '00z' (00Z / resto) u 'hora'. split: cada miembro se separa en media diaria (horas evaluadas) y desvío intradiario."""
import numpy as np
VARS=['RH','T','U','V']
def grupos(h, modo):
    if modo=='00z': return {'00Z':h==0,'resto':h!=0}
    if modo=='hora': return {f'{x:02d}':h==x for x in np.unique(h)}
    return {'todas':np.ones(len(h),bool)}
def dmean(P, dia):
    out=np.empty_like(P)
    for d in np.unique(dia): m=dia==d; out[m]=P[m].mean(0)
    return out
def columnas(preds, C, dia, split):
    cols={}
    for k,P in preds.items():
        P=(P-C).astype(np.float64)
        if split: d=dmean(P,dia); cols[k+'_d']=d; cols[k+'_i']=P-d
        else: cols[k]=P
    return cols
def ajustar(preds, Y, C, h, dia, fit, modo='00z', split=False, pix=False, shrink_pix=1.0):
    cols=columnas(preds,C,dia,split); names=list(cols); Ya=(Y-C).astype(np.float64); par={'names':names,'modo':modo,'split':split,'w':{},'b':{}}
    for g,mh in grupos(h,modo).items():
        for v in range(4):
            mm=fit&mh
            Xr=np.stack([cols[n][mm][...,v] for n in names],-1); yr=Ya[mm][...,v]     # (n,70,35,K), (n,70,35)
            if pix: Xm=Xr.mean(0); ym=yr.mean(0)
            else: Xm=Xr.mean((0,1,2),keepdims=True)[0]; ym=yr.mean()
            X=(Xr-Xm).reshape(-1,len(names)); y=(yr-ym).ravel()
            w=np.linalg.solve(X.T@X+1e-9*np.eye(len(names)),X.T@y)
            b=ym-np.tensordot(Xm,w,1)
            if pix:
                bg=float(np.mean(b)); b=bg+shrink_pix*(b-bg)
            par['w'][(g,v)]=w; par['b'][(g,v)]=b
    return par
def aplicar(par, preds, C, h, dia):
    cols=columnas(preds,C,dia,par['split']); out=np.zeros(C.shape,np.float64)
    for g,mh in grupos(h,par['modo']).items():
        for v in range(4):
            w=par['w'][(g,v)]; b=par['b'][(g,v)]
            out[mh,...,v]=C[mh][...,v]+b+sum(wi*cols[n][mh][...,v] for wi,n in zip(w,par['names']))
    out[...,0]=out[...,0].clip(0,100)
    return out.astype(np.float32)
def pesos_txt(par):
    return {f'{g} {VARS[v]}':dict(zip(par['names'],np.round(w,3).tolist())) for (g,v),w in par['w'].items()}

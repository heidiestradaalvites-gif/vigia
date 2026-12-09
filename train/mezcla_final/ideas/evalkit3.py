import os; _RAIZ = os.path.join(os.environ.get('VIGIA_RAIZ', '.'), '')   # raíz configurable (antes: ruta absoluta de la máquina de trabajo)
"""Protocolo v3 (igual al de Kaggle): se mide SOLO en las horas que Kaggle evalúa (00,03,...,21Z).
- Ajuste de cualquier modelo: solo t < 2024060100 (feb–may). Junio = validación (696 horas en el orden de train.npz).
- Mezcla: blendlib (pesos por variable y 00Z/resto, con intercepto), ajustada en la 1.a quincena de junio (A3), medida en la 2.a (B3).
- Referencia actual a superar (mezcla honesta B3): MEJOR = NN+LIN+LP+AN+DS+G+EOF+WIND = 0.4031 (antes 0.3834 sin EOF ni WIND).
Uso:
    import sys; sys.path.insert(0,_RAIZ + 'ideas'); from evalkit3 import *
    P = ...   # (696,70,35,4) junio, unidades físicas (o ya recortado a M3: (232,70,35,4))
    print(solo(P))                 # skill B3 del modelo solo
    print(ganancia(P))             # (mezcla MEJOR + nuevo en B3, ganancia sobre 0.4031)
    print(ganancia(P, reemplaza='DS'))   # si el nuevo reemplaza a un miembro
"""
import sys, numpy as np
sys.path.insert(0, _RAIZ + 'ideas'); sys.path.insert(0, _RAIZ)
from evalkit import *
import blendlib as bl
M3 = h_val % 3 == 0
Yv = Y_val[M3]; Cv = C_val[M3]; hv = h_val[M3]; tv = t_val[M3]; dv = np.array([s[:8] for s in tv]); A3 = A[M3]; B3 = B[M3]
def _m3(P): return P[M3] if len(P) == len(h_val) else P
def sk(P, m=None):
    m = B3 if m is None else m; P = _m3(P)
    r = np.sqrt(((P[m] - Yv[m]) ** 2).mean((0, 1, 2))); rc = np.sqrt(((Cv[m] - Yv[m]) ** 2).mean((0, 1, 2)))
    return round(float(1 - (r / rc).mean()), 4), dict(zip(VARS, (r / rc).round(3).tolist()))
def solo(P): return sk(P)
def miembros():
    E5 = np.load(S + 'app_run/val_E5.npy'); E8 = np.load(S + 'app_run/val_E8.npy'); E9s = np.load(S + 'app_run/val_E9_snap.npy')
    m = {'NN': (E5 + E8 + E9s) / 3, 'LIN': np.load(S + 'val_lin.npy'), 'LP': np.load(S + 'ideas/linear_plus/val.npy'),
         'AN': np.load(S + 'ideas/analogs/val.npy'), 'DS': np.load(S + 'ideas/dayseq/val.npy'), 'G': G_tr[VAL],
         'EOF': np.load(S + 'ideas/eof/val.npy'), 'WIND': np.load(S + 'ideas/wind/val.npy')}
    return {k: v[M3].astype(np.float32) for k, v in m.items()}
_MEM = None
def mezcla_B3(preds, split=False, pix=False, shrink=1.0):
    par = bl.ajustar(preds, Yv, Cv, hv, dv, A3, '00z', split, pix, shrink)
    return sk(bl.aplicar(par, preds, Cv, hv, dv))
def ganancia(P, reemplaza=None, nombre='NUEVO'):
    global _MEM
    if _MEM is None: _MEM = miembros()
    pv = dict(_MEM)
    if reemplaza: pv.pop(reemplaza)
    pv[nombre] = _m3(P).astype(np.float32)
    s = mezcla_B3(pv); return s, round(s[0] - 0.4031, 4)

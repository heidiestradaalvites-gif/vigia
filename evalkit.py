import os; _RAIZ = os.path.join(os.environ.get('VIGIA_RAIZ', '.'), '')   # raíz configurable (antes: ruta absoluta de la máquina de trabajo)
"""Kit común para probar ideas de mejora con la MISMA validación honesta.

Protocolo (no cambiarlo):
- Ajuste/entrenamiento SOLO con horas t < 2024060100 (febrero–mayo). Nada de junio puede entrar al ajuste.
- Se predice junio completo (696 horas, en el orden de train.npz).
- Métrica: skill = 1 - promedio sobre RH,T,U,V de RMSE / RMSE de la climatología por hora (calculada con feb–may).
- Mezcla: pesos por variable (y aparte para las 00Z) ajustados en la 1.a quincena de junio, medidos en la 2.a quincena.
  Referencia actual a superar: mezcla NN + LIN = ~0.361 en la 2.a quincena.

Uso:
    import sys; sys.path.insert(0, _RAIZ + 'ideas'); from evalkit import *
    P = ...  # (696, 70, 35, 4) predicción de junio en unidades físicas
    print(skill(P, 'B'))                       # skill en la 2.a quincena
    print(mezcla_skill({'NN': NN, 'LIN': LIN, 'nueva': P}))
"""
import numpy as np, pandas as pd
S = _RAIZ + ''
D = S + 'real/data/'
_tr = np.load(D + 'train.npz'); _te = np.load(D + 'test.npz'); _st = np.load(D + 'static.npz')
X_tr = _tr['X']; Y_tr = _tr['Y']; t_tr = _tr['times'].astype(str)          # X: (2935,17,13,4) fila0=norte · Y: (2935,70,35,4) fila0=sur
X_te = _te['X']; t_te = _te['times'].astype(str)                           # (792,17,13,4)
DEM = _st['dem']; GFS_LATS, GFS_LONS = _st['gfs_lats'], _st['gfs_lons']; WRF_LATS, WRF_LONS = _st['wrf_lats'], _st['wrf_lons']
G_tr = np.load(S + 'real/Gtr.npy')                                         # GFS de cada hora llevado a 3 km (bilineal), (2935,70,35,4)
VARS = ['RH', 'T', 'U', 'V']

def hora(t): return np.array([int(s[-2:]) for s in t])
h_tr = hora(t_tr)
VAL = t_tr >= '2024060100'          # junio (validación)
TRN = ~VAL                          # feb–may (único periodo para ajustar)
Y_val = Y_tr[VAL]; h_val = h_tr[VAL]; t_val = t_tr[VAL]
A = t_val < '2024061600'            # 1.a quincena de junio (para pesos de mezcla)
B = ~A                              # 2.a quincena de junio (para medir)
CLIM = np.stack([Y_tr[TRN & (h_tr == k)].mean(0) for k in range(24)])       # (24,70,35,4) climatología feb–may
C_val = CLIM[h_val]

def indice_00z(t):
    """Para cada hora, el índice (en el mismo arreglo) de las 00Z del mismo día UTC (inicio de la corrida del WRF)."""
    p = pd.to_datetime(t, format='%Y%m%d%H'); pos = {k: i for i, k in enumerate(p)}
    return np.array([pos.get(k.normalize(), i) for i, k in enumerate(p)])

def indice_offset(t, horas):
    p = pd.to_datetime(t, format='%Y%m%d%H'); pos = {k: i for i, k in enumerate(p)}
    return np.array([pos.get(k + pd.Timedelta(hours=horas), i) for i, k in enumerate(p)])

def skill(P, cual='B'):
    """cual: 'B' = 2.a quincena de junio, 'A' = 1.a, 'todo' = junio completo. Devuelve (skill, ratios por variable)."""
    m = {'A': A, 'B': B, 'todo': np.ones(len(Y_val), bool)}[cual]
    r = np.sqrt(((P[m] - Y_val[m]) ** 2).mean((0, 1, 2))); rc = np.sqrt(((C_val[m] - Y_val[m]) ** 2).mean((0, 1, 2)))
    return round(float(1 - (r / rc).mean()), 4), dict(zip(VARS, (r / rc).round(3).tolist()))

def cargar_referencias():
    """NN = promedio de 2 redes (E5 y E8, entrenadas hasta mayo, última época). LIN = modelo lineal por píxel y hora."""
    NN = (np.load(S + 'app_run/val_E5.npy') + np.load(S + 'app_run/val_E8.npy')) / 2
    LIN = np.load(S + 'val_lin.npy')
    return {'NN': NN, 'LIN': LIN}

def mezcla(preds, ajustar='A', grupos_00z=True):
    """Combinación lineal por variable (y aparte para las 00Z) ajustada con mínimos cuadrados en 'ajustar'. Devuelve la mezcla en todo junio y los pesos."""
    ma = {'A': A, 'B': B, 'todo': np.ones(len(Y_val), bool)}[ajustar]
    grupos = {'00Z': h_val == 0, 'resto': h_val != 0} if grupos_00z else {'todas': np.ones(len(h_val), bool)}
    nombres = list(preds); out = np.zeros_like(Y_val, dtype=np.float32); W = {}
    for g, mh in grupos.items():
        for v in range(4):
            mm = ma & mh
            Xm = np.stack([preds[n][mm][..., v].ravel() for n in nombres], 1); y = Y_val[mm][..., v].ravel()
            w = np.linalg.lstsq(Xm, y, rcond=None)[0]; W[(g, VARS[v])] = dict(zip(nombres, np.round(w, 3).tolist()))
            out[mh, ..., v] = sum(wi * preds[n][mh][..., v] for wi, n in zip(w, nombres))
    return out, W

def mezcla_skill(preds):
    """Skill en la 2.a quincena de la mezcla ajustada en la 1.a."""
    P, W = mezcla(preds, 'A')
    return skill(P, 'B'), W

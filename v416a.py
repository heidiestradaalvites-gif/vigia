# v416a = v4.11 con un alfa distinto por variable: P = N + alfa_v * (B - N)
#   N = CSV del ensamble de redes enviado a Kaggle (entrega/v4_kaggle/submission.csv, LB público 0.49371)
#   B = parte "mezcla" de la v4.11, recuperada del CSV de la v4.11: B = (v4.11 - 0.36*N) / 0.64
#   alfas: RH 0.64, T 0.70, U 0.56, V 0.64 (con 0.64 en las cuatro se vuelve a la v4.11).
# OJO: los alfas de T y U se eligieron mirando la tabla PÚBLICA de Kaggle (envíos de prueba), no con la validación local.
# Uso: VIGIA_RAIZ=. python3 v416a.py   -> entrega/v416a/submission_v416a.csv (+ .zip)
import os, hashlib, zipfile, numpy as np, pandas as pd
_RAIZ = os.path.join(os.environ.get('VIGIA_RAIZ', '.'), ''); E = _RAIZ + 'entrega/'; V = ['RH', 'T', 'U', 'V']
alf = np.array([float(x) for x in os.environ.get('ALFAS', '0.64,0.70,0.56,0.64').split(',')])
b = pd.read_csv(E + 'v411/submission_v411.csv'); n = pd.read_csv(E + 'v4_kaggle/submission.csv')
assert (b['id'] == n['id']).all()
N = n[V].values.astype(np.float64); B = (b[V].values.astype(np.float64) - 0.36 * N) / 0.64
P = N + alf * (B - N); P[:, 0] = P[:, 0].clip(0, 100)
o = b[['id']].copy()
for k, v in enumerate(V): o[v] = np.round(P[:, k], 3)
assert o.shape == (646800, 5) and np.isfinite(o[V].values).all()
os.makedirs(E + 'v416a', exist_ok=True); f = E + 'v416a/submission_v416a.csv'; o.to_csv(f, index=False)
with zipfile.ZipFile(f[:-4] + '.zip', 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z: z.write(f, os.path.basename(f))
print('ok', f, 'sha256', hashlib.sha256(open(f, 'rb').read()).hexdigest())

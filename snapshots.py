# Entrena E5 y E8 con la validación de la v4 (junio) guardando la predicción de validación de cada época.
# Mide: mejor época (lo que reporta el notebook), última época (lo que hacen las redes finales) y promedios de épocas (snapshots).
import json, os, sys, time
import numpy as np
import matplotlib; matplotlib.use('Agg')
nb = json.load(open(sys.argv[1])); src = [''.join(c['source']) for c in nb['cells']]
g = {}
for i in (1, 3, 5, 7, 9, 11):
    print(f'##### celda {i}', flush=True); exec(src[i], g)
exec(src[13][:src[13].index('est_trn = estadisticas(idx_trn)')], g)
exec("est_trn = estadisticas(idx_trn)", g)

capt = []
orig = g['predecir_red']
def espia(redes, W, t, est, G, cfg, bs=128):
    p = orig(redes, W, t, est, G, cfg, bs)
    capt.append(p.astype(np.float32))
    return p
g['predecir_red'] = espia

def skill(p):
    r = g['rmse'](p, g['Yval']); return float(1 - (r / g['clim_rmse_val']).mean()), r
out = {}
for nombre in sys.argv[2:]:
    cfg = [e for e in g['EXPERIMENTOS'] if e['nombre'].startswith(nombre)][0]
    capt.clear(); t0 = time.time()
    red, info = g['entrenar'](cfg, g['idx_trn'], g['est_trn'], g['SEED'], g['idx_val'])
    P = np.stack(capt)                         # (épocas, horas_val, 70, 35, 4)
    n = len(P)
    res = {'mejor_epoca': info['mejor_epoca'], 'mejor': skill(P[info['mejor_epoca'] - 1])[0], 'ultima': skill(P[-1])[0]}
    for a in (n // 2, int(n * 0.6), int(n * 0.7), int(n * 0.8)):
        res[f'promedio_ep{a + 1}-{n}'] = skill(P[a:].mean(0))[0]
    s_b, r_b = skill(P[info['mejor_epoca'] - 1])
    res['rmse_mejor'] = {v: round(float(r_b[k]), 4) for k, v in enumerate(g['VARS'])}
    res['minutos'] = round((time.time() - t0) / 60, 1)
    out[cfg['nombre']] = res
    print(json.dumps({cfg['nombre']: res}, ensure_ascii=False), flush=True)
    np.save(f'val_{nombre}.npy', P[-1]); np.save(f'val_{nombre}_snap.npy', P[n // 2:].mean(0)); del P
json.dump(out, open('snapshots.json', 'w'), ensure_ascii=False, indent=1)

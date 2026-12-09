import os; _RAIZ = os.path.join(os.environ.get('VIGIA_RAIZ', '.'), '')   # raíz configurable (antes: ruta absoluta de la máquina de trabajo)
# Corre las 12 redes finales de la v4 (pesos de Kaggle) en TODAS las horas del test. Carga solo tensores (weights_only=True).
import json, sys, numpy as np, torch
import matplotlib; matplotlib.use('Agg')
nb = json.load(open(_RAIZ + 'entrega/vigia_v4_kaggle.ipynb')); src = [''.join(c['source']) for c in nb['cells']]
g = {}
for i in (1, 3, 5, 7, 9, 11): exec(src[i], g)
exec(src[13][:src[13].index('est_trn = estadisticas(idx_trn)')], g)
exec("""
idx_todo = np.arange(len(ttr)); est_todo = estadisticas(idx_todo)
preds = {}
for i in (0, 1, 3, 4):
    cfg = EXPERIMENTOS[i]; _, Wte_cfg = ventanas(cfg['offs']); redes = []
    for s_ in range(3):
        red = Red(cfg).to(dev)
        sd_ = torch.load(f'models_kaggle/receta{i}_semilla{s_}.pt', map_location='cpu', weights_only=True)
        red.load_state_dict(sd_); red.eval(); redes.append(red)
    preds[i] = predecir_red(redes, Wte_cfg, tte, est_todo, Gte, cfg).astype(np.float32)
    np.save(f'v4_receta{i}.npy', preds[i]); print('receta', i, cfg['nombre'], preds[i].shape, flush=True)
""", g)

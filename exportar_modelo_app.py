#!/usr/bin/env python3
"""
Vigía · exporta a la app EL MISMO ensamble que se envió a Kaggle (v4, LB público 0.49371).

12 redes = recetas 0, 1, 3, 4 del notebook vigia_v4_kaggle.ipynb (E3, E5, E7, E8) × 3 semillas, con los
pesos exactos de la corrida de Kaggle (models_kaggle/receta{i}_semilla{s}.pt). Todo va dentro de un solo
ONNX con el contrato de la app:

    entrada  x    float32 (n, K, 17, 13, 4): GFS físico (RH %, T K, U m/s, V m/s), fila 0 = norte,
                  horas t+offsets (offsets = unión ordenada de las 4 recetas)
    entrada  hora int64   (n,): hora UTC de t
    salida   y    float32 (n, 70, 35, 4): campo de 3 km físico, fila 0 = sur, RH en 0–100 %

Dentro, cada receta toma de x sus horas y corre la clase Producto de la celda 21 del notebook (la MISMA
clase, ejecutada desde el notebook: normalización, promedio de sus 3 redes, base clim o ancla GFS con β,
escala y recorte de RH). Luego se promedian las 4 recetas con pesos iguales y se vuelve a recortar RH,
igual que el submission.csv de Kaggle. Los buffers idénticos entre recetas (mu, sd, clim, gclim, beta,
Mt, fijos) se comparten para que el ONNX pese poco.

Uso, desde la raíz del repositorio (las rutas por defecto son relativas a ella):
    python train/exportar_modelo_app.py --data data --pesos models_kaggle \
        --notebook train/submission_notebook.ipynb --csv-kaggle submission.csv --salida models
--data: carpeta con train.npz, test.npz, static.npz y sample_submission.csv (data oficial de Kaggle).
--pesos: carpeta models_kaggle/ que deja el notebook en Kaggle (12 archivos receta{i}_semilla{s}.pt).
"""
import argparse, copy, hashlib, json, os, sys, time

# ---------------------------------------------------------------- configuración
ap = argparse.ArgumentParser(description='Exporta el ensamble v4 de Kaggle a ONNX para la app Vigía')
ap.add_argument('--data', default='data',
                help='carpeta con train.npz, test.npz, static.npz y sample_submission.csv')
ap.add_argument('--pesos', default='models_kaggle',
                help='carpeta con receta{i}_semilla{s}.pt (pesos de la corrida de Kaggle)')
ap.add_argument('--notebook', default='train/submission_notebook.ipynb',
                help='notebook de Kaggle que entrenó el ensamble (de ahí se toma la clase Producto)')
ap.add_argument('--csv-kaggle', default='submission.csv',
                help='submission.csv que se envió a Kaggle (LB público 0.49371)')
ap.add_argument('--ref-ens', default='',
                help='predicción de referencia del ensamble (792x70x35x4); opcional')
ap.add_argument('--ref-recetas', default='',
                help='carpeta con v4_receta{i}.npy; opcional')
ap.add_argument('--salida', default='models', help='carpeta donde se escriben vigia.onnx, vigia.json, paridad.json y modelo.pt')
ap.add_argument('--resultados', default='train/resultados_exportacion.json',
                help='JSON con tiempos y diferencias contra el CSV de Kaggle')
ap.add_argument('--hilos', type=int, default=2)
ap.add_argument('--lb', type=float, default=0.49371, help='puntaje público en Kaggle del CSV')
args = ap.parse_args()

os.environ['OMP_NUM_THREADS'] = str(args.hilos)
os.environ['MKL_NUM_THREADS'] = str(args.hilos)
os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np
import pandas as pd
import torch, torch.nn as nn

torch.set_num_threads(args.hilos)
torch.set_num_interop_threads(1)

RECETAS = (0, 1, 3, 4)          # recetas del ensamble de Kaggle (pesos iguales)
SEMILLAS = 3
NOMBRE = 'Ensamble de Kaggle · 12 redes (4 recetas × 3 semillas)'
os.makedirs(args.salida, exist_ok=True)
os.makedirs(os.path.dirname(args.resultados), exist_ok=True)
R = {}                          # todo lo medido, para el informe


def sha256(ruta):
    h = hashlib.sha256()
    with open(ruta, 'rb') as f:
        for trozo in iter(lambda: f.read(1 << 20), b''):
            h.update(trozo)
    return h.hexdigest()


# ---------------------------------------------------------------- 1. notebook: data, Red, estadisticas, Producto
nb = json.load(open(args.notebook, encoding='utf-8'))
src = [''.join(c['source']) for c in nb['cells']]
g = {}
exec(src[1], g)
g['find'] = lambda name: os.path.join(args.data, name)          # la data viene de --data
for i in (3, 5, 7, 9, 11):
    exec(src[i], g)
exec(src[13][:src[13].index('est_trn = estadisticas(idx_trn)')], g)
# Clase Producto de la celda 21 (solo la clase; el resto de la celda usa variables del entrenamiento)
c21 = src[21]
exec(c21[c21.index('class Producto'):c21.index('def predecir(')], g)
Red, Producto, windows, hour, costo_gflop = g['Red'], g['Producto'], g['windows'], g['hour'], g['costo_gflop']
EXPERIMENTOS, VARS, UNITS = g['EXPERIMENTOS'], g['VARS'], g['UNITS']
Xte, tte, ttr = g['Xte'], g['tte'], g['ttr']
print('notebook', g['NOTEBOOK_VERSION'], '· torch', torch.__version__, '· hilos', torch.get_num_threads(), flush=True)

est_todo = g['estadisticas'](np.arange(len(ttr)))                # mismas estadísticas que la celda 17 (todas las horas)
MT, FIJOS = g['MT'].cpu(), g['FIJOS'].cpu()

# ---------------------------------------------------------------- 2. las 12 redes con los pesos de Kaggle
cfgs = {i: EXPERIMENTOS[i] for i in RECETAS}
OFFS = sorted(set(int(d) for i in RECETAS for d in cfgs[i]['offs']))   # unión ordenada
K = len(OFFS)
print('offsets de cada receta:', {cfgs[i]['nombre']: cfgs[i]['offs'] for i in RECETAS}, '→ unión', OFFS, flush=True)

redes, sds, archivos_pt = {}, {}, {}
for i in RECETAS:
    redes[i], sds[i], archivos_pt[i] = [], [], []
    for s in range(SEMILLAS):
        ruta = os.path.join(args.pesos, f'receta{i}_semilla{s}.pt')
        sd = torch.load(ruta, map_location='cpu', weights_only=True)
        red = Red(cfgs[i]).cpu()
        red.load_state_dict(sd)          # estricto: deben estar todas las claves
        red.eval()
        redes[i].append(red); sds[i].append({k: v.detach().cpu().clone() for k, v in sd.items()})
        archivos_pt[i].append({'archivo': os.path.basename(ruta), 'sha256': sha256(ruta)})


# ---------------------------------------------------------------- 3. módulo del ensamble
class ProductoEnsamble(nn.Module):
    """GFS físico (n, K, 17, 13, 4) con las horas OFFS + hora UTC → campo de 3 km físico (n, 70, 35, 4).

    Cada receta es la clase Producto del notebook aplicada a sus horas de x; el ensamble es el promedio
    simple de las recetas con RH recortado a 0–100 %, como el submission.csv de Kaggle."""

    def __init__(self, productos, posiciones):
        super().__init__()
        self.productos = nn.ModuleList(productos)
        self.cortes = []
        for pos in posiciones:           # las horas de cada receta son un tramo contiguo de la unión
            assert list(pos) == list(range(pos[0], pos[0] + len(pos))), pos
            self.cortes.append((int(pos[0]), int(pos[0] + len(pos))))

    def por_receta(self, x, hora):
        return [p(x[:, a:b], hora) for p, (a, b) in zip(self.productos, self.cortes)]

    @staticmethod
    def combinar(ys):
        y = ys[0]
        for yr in ys[1:]:
            y = y + yr
        y = y / len(ys)
        return torch.cat([y[..., :1].clamp(0.0, 100.0), y[..., 1:]], -1)                 # RH dentro de 0–100 %

    def forward(self, x, hora):
        return self.combinar(self.por_receta(x, hora))


productos, posiciones = [], []
for i in RECETAS:
    p = Producto(redes[i], est_todo, MT, FIJOS, cfgs[i]).eval()
    productos.append(p)
    posiciones.append([OFFS.index(int(d)) for d in cfgs[i]['offs']])
COMPARTIDOS = ('mu', 'sd', 'clim', 'gclim', 'beta', 'Mt', 'fijos')
compartidos = []
for p in productos[1:]:
    for nombre in COMPARTIDOS:
        a, b = getattr(productos[0], nombre), getattr(p, nombre)
        if a.shape == b.shape and torch.equal(a, b):
            p._buffers[nombre] = a            # el mismo tensor: el ONNX lo guarda una sola vez
            compartidos.append(nombre)
compartidos = sorted(set(compartidos))
print('buffers compartidos entre recetas:', compartidos, flush=True)
modulo = ProductoEnsamble(productos, posiciones).eval()
for prm in modulo.parameters():
    prm.requires_grad_(False)

GFLOP = {cfgs[i]['nombre']: round(costo_gflop(cfgs[i]) * SEMILLAS, 3) for i in RECETAS}
GFLOP_TOTAL = sum(costo_gflop(cfgs[i]) * SEMILLAS for i in RECETAS)
n_anc = sum(1 for i in RECETAS if cfgs[i].get('ancla') == 'gfs')
GFLOP_ANCLA = n_anc * 2 * 4 * 221 * 2450 / 1e9                  # GFS de la hora t a 3 km (ancla GFS)
R['gflop_por_hora'] = {'redes': round(GFLOP_TOTAL, 3), 'por_receta_3_semillas': GFLOP, 'ancla_gfs': round(GFLOP_ANCLA, 4),
                       'total': round(GFLOP_TOTAL + GFLOP_ANCLA, 3)}
print('GFLOP por hora:', R['gflop_por_hora'], flush=True)

# ---------------------------------------------------------------- 4. ventanas del test (función windows de la celda 9)
W = windows(Xte, tte, OFFS)                                      # (792, K, 17, 13, 4)
H = hour(tte).astype(np.int64)
print('ventanas del test:', W.shape, flush=True)

# PyTorch en las 792 horas (mismo camino que forward: por_receta + combinar)
t0 = time.time()
P_torch, P_rec = [], {i: [] for i in RECETAS}
with torch.no_grad():
    for s in range(0, len(W), 24):
        ys = modulo.por_receta(torch.as_tensor(W[s:s + 24]), torch.as_tensor(H[s:s + 24]))
        for i, yr in zip(RECETAS, ys):
            P_rec[i].append(yr.numpy())
        P_torch.append(modulo.combinar(ys).numpy())
    # forward completo == por_receta + combinar (sobre un lote)
    assert torch.equal(modulo(torch.as_tensor(W[:4]), torch.as_tensor(H[:4])), torch.as_tensor(P_torch[0][:4]))
P_torch = np.concatenate(P_torch); P_rec = {i: np.concatenate(v) for i, v in P_rec.items()}
R['tiempo_pytorch_792h_s'] = round(time.time() - t0, 1)
print(f'PyTorch 792 h: {R["tiempo_pytorch_792h_s"]} s', flush=True)

dmax = lambda a, b: {v: float(np.abs(a[..., k] - b[..., k]).max()) for k, v in enumerate(VARS)}
if os.path.exists(args.ref_ens):
    ref = np.load(args.ref_ens)
    R['torch_vs_v4_ens'] = dmax(P_torch, ref)
    print('PyTorch vs v4_ens.npy · dif. máx:', R['torch_vs_v4_ens'], flush=True)
R['torch_receta_vs_v4_receta'] = {}
for i in RECETAS:
    ruta = os.path.join(args.ref_recetas, f'v4_receta{i}.npy')
    if os.path.exists(ruta):
        R['torch_receta_vs_v4_receta'][cfgs[i]['nombre']] = dmax(P_rec[i], np.load(ruta))
print('PyTorch por receta vs v4_receta{i}.npy:', R['torch_receta_vs_v4_receta'], flush=True)
del P_rec

# ---------------------------------------------------------------- 5. exportar a ONNX (TorchScript, opset 17, como la celda 22)
ruta_onnx = os.path.join(args.salida, 'vigia.onnx')
for f in (ruta_onnx, ruta_onnx + '.data'):
    if os.path.exists(f):
        os.remove(f)
x_ej, h_ej = torch.as_tensor(W[:2]), torch.as_tensor(H[:2])
torch.onnx.export(modulo, (x_ej, h_ej), ruta_onnx, input_names=['x', 'hora'], output_names=['y'], opset_version=17,
                  dynamic_axes={'x': {0: 'n'}, 'hora': {0: 'n'}, 'y': {0: 'n'}}, dynamo=False)
assert not os.path.exists(ruta_onnx + '.data'), 'el exportador dejó los pesos en un archivo aparte'
import onnx
m = onnx.load(ruta_onnx)
onnx.checker.check_model(m)
inits = m.graph.initializer
R['onnx'] = {'bytes': os.path.getsize(ruta_onnx), 'MB': round(os.path.getsize(ruta_onnx) / 1e6, 2),
             'MiB': round(os.path.getsize(ruta_onnx) / 2 ** 20, 2), 'sha256': sha256(ruta_onnx),
             'ir_version': int(m.ir_version), 'opset': [(o.domain or 'ai.onnx', int(o.version)) for o in m.opset_import],
             'producer': f'{m.producer_name} {m.producer_version}', 'inicializadores': len(inits),
             'parametros': int(sum(int(np.prod(t.dims)) for t in inits)),
             'operadores': sorted(set(n.op_type for n in m.graph.node)), 'nodos': len(m.graph.node),
             'entradas': [(i.name, [d.dim_param or d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input],
             'salidas': [(o.name, [d.dim_param or d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output]}
grandes = sorted(((int(np.prod(t.dims)), t.name, list(t.dims)) for t in inits), reverse=True)[:6]
R['onnx']['inicializadores_mayores'] = [{'nombre': n, 'forma': d, 'elementos': e} for e, n, d in grandes]
print('ONNX:', {k: R['onnx'][k] for k in ('MB', 'MiB', 'ir_version', 'opset', 'inicializadores', 'parametros', 'nodos')}, flush=True)
print('   operadores:', R['onnx']['operadores'], flush=True)
print('   mayores:', R['onnx']['inicializadores_mayores'], flush=True)
assert R['onnx']['bytes'] < 24 * 10 ** 6, 'vigia.onnx pesa 24 MB o más'
del m

# ---------------------------------------------------------------- 6. paridad: ONNX Runtime CPU en las 792 horas
import onnxruntime as ort
so = ort.SessionOptions(); so.intra_op_num_threads = args.hilos; so.inter_op_num_threads = 1
ses = ort.InferenceSession(ruta_onnx, sess_options=so, providers=['CPUExecutionProvider'])
t0 = time.time()
P_onnx = np.concatenate([ses.run(['y'], {'x': W[s:s + 24].astype(np.float32), 'hora': H[s:s + 24]})[0] for s in range(0, len(W), 24)])
R['tiempo_onnx_792h_s_2hilos'] = round(time.time() - t0, 1)
assert P_onnx.shape == (len(tte), 70, 35, 4) and np.isfinite(P_onnx).all()
R['onnx_vs_torch'] = dmax(P_onnx, P_torch)
print('ONNX vs PyTorch · dif. máx:', R['onnx_vs_torch'], flush=True)
if os.path.exists(args.ref_ens):
    R['onnx_vs_v4_ens'] = dmax(P_onnx, ref)
    print('ONNX vs v4_ens.npy · dif. máx:', R['onnx_vs_v4_ens'], flush=True)
    del ref

sample = pd.read_csv(os.path.join(args.data, 'sample_submission.csv'))
sub = pd.read_csv(args.csv_kaggle)
assert list(sub.columns) == ['id'] + VARS and len(sub) == len(sample) and (sub['id'].values == sample['id'].values).all()
partes = sub['id'].str.split('_', expand=True)
pos = {k: i for i, k in enumerate(tte)}
ti = partes[0].map(pos).values.astype(int); rr = partes[1].astype(int).values; cc = partes[2].astype(int).values
R['csv'] = {'filas': int(len(sub)), 'horas': int(len(np.unique(ti))), 'sha256': sha256(args.csv_kaggle)}
par = {}
for k, v in enumerate(VARS):
    d = P_onnx[ti, rr, cc, k].astype(np.float64) - sub[v].values
    d3 = np.round(P_onnx[ti, rr, cc, k].astype(np.float64), 3) - sub[v].values
    par[v] = {'dif_max': float(np.abs(d).max()), 'dif_rms': float(np.sqrt((d ** 2).mean())),
              'filas_iguales_al_redondear_3_decimales': float((np.abs(d3) < 5e-7).mean())}
pasa = all(par[v]['dif_max'] < 0.02 for v in VARS) and all(R['onnx_vs_v4_ens'][v] < 0.02 for v in VARS)
R['paridad_onnx_csv'] = {'pasa': bool(pasa), 'tolerancia': 0.02, 'horas_test': int(len(tte)), 'filas_csv': int(len(sub)),
                         'dif_max': {v: par[v]['dif_max'] for v in VARS}, 'dif_rms': {v: par[v]['dif_rms'] for v in VARS},
                         'filas_iguales_al_redondear_3_decimales': {v: par[v]['filas_iguales_al_redondear_3_decimales'] for v in VARS},
                         'dif_max_vs_prediccion_792h': R['onnx_vs_v4_ens']}
print('ONNX vs submission.csv de Kaggle:', json.dumps(R['paridad_onnx_csv'], ensure_ascii=False), flush=True)
print('PARIDAD ONNX–CSV:', 'PASA' if pasa else 'FALLA', flush=True)
assert pasa, 'El ONNX no reproduce el CSV de Kaggle'
del sub, partes, P_torch

# ---------------------------------------------------------------- 7. paridad.json (4 horas reales del test) y modelo.pt
DIA = '20240715'
casos = [DIA + f'{h:02d}' for h in (0, 9, 15, 21)]
idx_par = [pos[c] for c in casos]
x_par = W[idx_par]
x_lista = [float(f'{v:.3f}') for v in x_par.ravel()]
x_par = np.array(x_lista, dtype=np.float32).reshape(x_par.shape)
h_par = H[idx_par]
with torch.no_grad():
    y_par = modulo(torch.as_tensor(x_par), torch.as_tensor(h_par)).numpy()
y_par_onnx = ses.run(['y'], {'x': x_par, 'hora': h_par})[0]
R['paridad_json'] = {'casos': casos, 'onnx_vs_pytorch_dif_max': dmax(y_par_onnx, y_par)}
with open(os.path.join(args.salida, 'paridad.json'), 'w') as f:
    json.dump({'descripcion': f'Entrada: GFS real del test de la competencia (horas {", ".join(casos)} UTC; x con 3 decimales, '
                              f'horas t{OFFS[0]}…t+{OFFS[-1]}) y salida de PyTorch del ensamble de Kaggle (12 redes). La app debe reproducirla.',
               'tolerancia': 0.02, 'hora': [int(v) for v in h_par], 'forma_x': list(x_par.shape), 'forma_y': list(y_par.shape),
               'x': x_lista, 'y': [float(f'{v:.4f}') for v in y_par.ravel()]}, f)
print('paridad.json:', R['paridad_json'], flush=True)

ruta_pt = os.path.join(args.salida, 'modelo.pt')
torch.save({'formato': 'ensamble_kaggle_v4', 'notebook': g['NOTEBOOK_VERSION'], 'offsets': OFFS,
            'recetas': [{'indice': i, 'cfg': dict(cfgs[i]), 'peso': 1.0 / len(RECETAS), 'posiciones_en_x': posiciones[j],
                         'redes': sds[i], 'archivos': archivos_pt[i]} for j, i in enumerate(RECETAS)],
            'est': {k: torch.as_tensor(np.asarray(v)) for k, v in est_todo.items()}}, ruta_pt)
chk = torch.load(ruta_pt, map_location='cpu', weights_only=True)     # se puede leer solo con tensores
assert sum(len(r['redes']) for r in chk['recetas']) == 12
R['modelo_pt'] = {'bytes': os.path.getsize(ruta_pt), 'MB': round(os.path.getsize(ruta_pt) / 1e6, 2), 'sha256': sha256(ruta_pt)}
print('modelo.pt:', R['modelo_pt'], flush=True)

# ---------------------------------------------------------------- 8. tiempo: ONNX Runtime CPU, 1 hilo, 52 horas
so1 = ort.SessionOptions(); so1.intra_op_num_threads = 1; so1.inter_op_num_threads = 1
so1.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
ses1 = ort.InferenceSession(ruta_onnx, sess_options=so1, providers=['CPUExecutionProvider'])
W52, H52 = W[:52].astype(np.float32), H[:52]
ses1.run(['y'], {'x': W52[:1], 'hora': H52[:1]})                     # calentamiento
tiempos = {}
for lote in (8, 52):
    reps = []
    for _ in range(2):
        t0 = time.time()
        for s in range(0, 52, lote):
            ses1.run(['y'], {'x': W52[s:s + lote], 'hora': H52[s:s + lote]})
        reps.append(time.time() - t0)
    tiempos[f'lote_{lote}'] = {'segundos_52h': [round(r, 2) for r in reps], 'ms_por_hora_mejor': round(1000 * min(reps) / 52, 1)}
R['tiempo_onnx_1hilo_52h'] = tiempos
R['ort_version'] = ort.__version__
R['cpu'] = os.popen("lscpu | grep 'Model name' | head -1").read().strip()
print('tiempo ONNX Runtime CPU 1 hilo, 52 h:', tiempos, flush=True)

# ---------------------------------------------------------------- 9. vigia.json (todas las claves de la app + las nuevas)
static = np.load(os.path.join(args.data, 'static.npz'))
glat, glon, wlat, wlon = (static[k].astype(np.float64) for k in ('gfs_lats', 'gfs_lons', 'wrf_lats', 'wrf_lons'))
res_nb = g['resultados']
validacion = {n: {'skill_local': round(r['skill_local'], 4), 'rmse': {v: round(float(r['rmse'][k]), 4) for k, v in enumerate(VARS)}}
              for n, r in res_nb.items()}                                    # climatología y GFS interpolado, recalculados aquí
validacion.update({                                                          # log de la corrida en Kaggle (una red por receta)
    'E3 v3 (referencia)': {'skill_local': 0.3598, 'rmse': None},
    'E5 E3 + ancla GFS': {'skill_local': 0.3671, 'rmse': None},
    'E7 E3 + ancla GFS + recientes': {'skill_local': 0.3549, 'rmse': None},
    'E8 starter + ancla GFS': {'skill_local': 0.3625, 'rmse': None},
    'Ensamble de recetas (1 semilla c/u)': {'skill_local': 0.3925, 'rmse': {'RH': 9.878, 'T': 0.978, 'U': 1.674, 'V': 1.561}},
})
val = g['val']
meta = {
    'formato': 3,
    'nombre': NOMBRE,
    'equipo': 'Los migajeros de tokens',
    'notebook': 'vigia-2026-12-08b-kaggle', 'exportador': 'TorchScript',
    'archivo': 'vigia.onnx', 'sha256': R['onnx']['sha256'],
    'pesos_pt': 'modelo.pt', 'sha256_pt': R['modelo_pt']['sha256'],
    'submission_sha256': R['csv']['sha256'],
    'submission_nota': 'submission_sha256 es el submission.csv que se envió a Kaggle (ensamble v4, LB público 0.49371). '
                       'vigia.onnx es ese mismo ensamble: reproduce el CSV (ver paridad_onnx_csv).',
    'kaggle_submission_sha256': R['csv']['sha256'],
    'kaggle_lb_publico': args.lb,
    'paridad': 'paridad.json',
    'entradas': {'x': 'x', 'hora': 'hora'}, 'salida': 'y',
    'offsets': OFFS,
    'forma_x': [K, 17, 13, 4], 'forma_y': [70, 35, 4],
    'variables': VARS, 'unidades': UNITS,
    'ventana': (f'x trae las horas t{OFFS[0]:+d} … t{OFFS[-1]:+d} UTC (offsets {OFFS}) alrededor de la hora t, armadas por fecha y hora; '
                'si falta una hora (hueco en la serie, antes del inicio o después del final del pronóstico descargado) se pone la hora t '
                'en su lugar, igual que windows() del notebook. Las recetas E3, E5 y E7 usan las 5 horas; E8 usa solo t-2, t-1, t '
                '(las 3 primeras posiciones de x).'),
    'orientacion': 'x: fila 0 = norte; y: fila 0 = sur; columna 0 = oeste en ambas',
    'gfs_lats': [round(float(v), 5) for v in glat], 'gfs_lons': [round(float(v), 5) for v in glon],
    'wrf_lats': [round(float(v), 5) for v in wlat], 'wrf_lons': [round(float(v), 5) for v in wlon],
    'ensamble': {'recetas': [{'indice': i, 'nombre': cfgs[i]['nombre'], 'offsets': [int(d) for d in cfgs[i]['offs']],
                              'ancla': cfgs[i].get('ancla', 'clim'), 'semillas': SEMILLAS, 'peso': 1.0 / len(RECETAS),
                              'gflop_por_hora': GFLOP[cfgs[i]['nombre']]} for i in RECETAS],
                 'combinacion': 'promedio simple de las 4 recetas (cada una = promedio de sus 3 redes, RH 0–100) y RH recortado otra vez a 0–100',
                 'buffers_compartidos': compartidos},
    'recetas': [dict(cfgs[i]) for i in RECETAS], 'semillas': SEMILLAS, 'redes': SEMILLAS * len(RECETAS),
    'gflop_por_hora': round(GFLOP_TOTAL + GFLOP_ANCLA, 2),
    'entrenamiento': {'semilla': 0, 'semillas_por_receta': {cfgs[i]['nombre']: [100 + 10 * i + s for s in range(SEMILLAS)] for i in RECETAS},
                      'epocas': {cfgs[i]['nombre']: cfgs[i]['epocas'] for i in RECETAS}, 'rapido': False,
                      'final': 'todas las horas de train (incluida la validación)', 'horas': [str(ttr[0]), str(ttr[-1])],
                      'torch': 'no registrado (corrida de Kaggle, Latest Container Image)', 'dispositivo': 'cuda (Kaggle, GPU T4 x2)',
                      'pesos': {cfgs[i]['nombre']: archivos_pt[i] for i in RECETAS},
                      'exportado_con': {'torch': torch.__version__, 'onnx': onnx.__version__, 'onnxruntime': ort.__version__}},
    'validacion': validacion,
    'validacion_periodo': [str(ttr[val][0]), str(ttr[val][-1])],
    'validacion_nota': ('Validación local (junio completo, entrenando hasta mayo). Climatología y GFS interpolado: recalculados con la '
                        'misma data. Recetas y ensamble: del log de la corrida en Kaggle, una red por receta (sin RMSE por receta en el '
                        'log). Las 12 redes finales se reentrenaron con todas las horas, así que no tienen validación propia. '
                        'El puntaje real es el de Kaggle (kaggle_lb_publico).'),
    'paridad_onnx_csv': R['paridad_onnx_csv'],
    'creado_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
}
with open(os.path.join(args.salida, 'vigia.json'), 'w', encoding='utf-8') as f:
    json.dump(meta, f, indent=1, ensure_ascii=False)
R['vigia_json_sha256'] = sha256(os.path.join(args.salida, 'vigia.json'))
R['paridad_json_sha256'] = sha256(os.path.join(args.salida, 'paridad.json'))
R['paridad_json_bytes'] = os.path.getsize(os.path.join(args.salida, 'paridad.json'))
R['offsets'] = OFFS
with open(args.resultados, 'w', encoding='utf-8') as f:
    json.dump(R, f, indent=1, ensure_ascii=False)
print('LISTO ·', args.salida, flush=True)

# Mezcla final (v4.11 y v416a) · cómo reproducir nuestro mejor envío

Este directorio reproduce los dos envíos de Kaggle que van **más allá** del ensamble de redes:

| Envío | Qué es | LB público | Huella SHA-256 del CSV |
|---|---|---|---|
| `submission.csv` (v4) | Ensamble de 12 redes del notebook. **Es el modelo de la app** | 0.49371 | `f4b8c967dabab30e…` |
| `submission_v411.csv` | 0.64 × mezcla + 0.36 × ensamble de redes | **0.50954** | `aa159ebf6996ebe8…` |
| `submission_v416a.csv` | v4.11 con un peso distinto por variable | 0.50969 | `7f1dadfdafb2bad2…` |

**El núcleo de la v4.11 es el mismo ensamble de 12 redes que corre en la app.** Encima se agrega una capa estadística
que corre en Python (no en el navegador): regresión lineal por píxel, «análogos» (días parecidos del pasado),
EOF (patrones espaciales), un modelo de viento y el GFS interpolado. Una regresión lineal decide cuánto pesa cada uno.

Todo se calcula **solo con la data oficial** (`train.npz`, `test.npz`, `static.npz`, `sample_submission.csv`).
Ningún paso usa Open-Meteo ni otra fuente.

## Estructura

Las rutas son relativas a una carpeta raíz que se fija con la variable `VIGIA_RAIZ` (por defecto, la carpeta actual).
Lo más simple es correr todo **desde esta carpeta** con `VIGIA_RAIZ=.`.

```text
mezcla_final/                     ← VIGIA_RAIZ
├── real/data/                    ← poner aquí la data oficial de Kaggle (no se sube)
├── entrega/v4_kaggle/submission.csv   ← CSV del notebook (paso 1)
├── gfs_bilineal.py               ← GFS llevado a 3 km (bilineal): real/Gtr.npy, ideas/analogs_verify/Gte.npy
├── lin_final.py                  ← miembro LIN: val_lin.npy, test_lin.npy
├── ideas/
│   ├── evalkit.py, evalkit3.py   ← corte de validación y métrica (los usa make_v47.py)
│   ├── linear_plus/run.py        ← miembro LP
│   ├── analogs/run.py            ← miembro AN
│   ├── dayseq/run.py             ← miembro DS
│   ├── eof/run.py, core.py       ← miembro EOF
│   └── wind/run.py, core.py      ← miembro WIND
├── app_run/
│   ├── snapshots.py              ← redes de validación (entrenadas hasta mayo): val_E5, val_E8, val_E9_snap
│   └── notebook_validacion_E5_E8_E9.ipynb
├── v4models/
│   ├── v4infer.py                ← corre las 12 redes de Kaggle en las 792 horas del test
│   └── promedio_recetas.py       ← promedio de las 4 recetas: v4_ens.npy
├── blendlib.py                   ← mezcla lineal (pesos por variable y 00Z / resto)
├── make_v47.py                   ← ajusta la mezcla en junio y la aplica al test
├── make_v413b.py                 ← arma la v4.11 (0.64 × mezcla + 0.36 × redes)
└── v416a.py                      ← arma la v416a (alfa por variable)
```

Cada miembro produce dos arreglos: `val.npy` (junio, ajustado **solo con febrero–mayo**) y `test.npy`
(las 792 horas del test, ajustado con febrero–junio). Los pesos de la mezcla se ajustan con junio.

## Orden de comandos

Requisitos: `pip install -r requirements.txt` (en la raíz del repositorio). CPU basta; usamos 2 hilos.

```bash
cd train/mezcla_final
export VIGIA_RAIZ=. OMP_NUM_THREADS=2
mkdir -p real/data entrega/v4_kaggle
# 0. Data oficial de Kaggle en real/data/ (train.npz, test.npz, static.npz, sample_submission.csv)

# 1. Ensamble de redes (notebook de entrenamiento, en Kaggle con GPU T4, ~2 h):
#    train/submission_notebook.ipynb (notebook v4, versión «vigia-2026-12-08b-kaggle») genera
#    submission.csv (LB 0.49371) y models_kaggle/receta{0,1,3,4}_semilla{0,1,2}.pt
cp <salida del notebook>/submission.csv entrega/v4_kaggle/submission.csv
mkdir -p v4models/models_kaggle && cp <salida del notebook>/models_kaggle/*.pt v4models/models_kaggle/
cp ../submission_notebook.ipynb entrega/vigia_v4_kaggle.ipynb      # v4infer.py lo lee con este nombre

# 2. GFS interpolado a 3 km (segundos)
python3 gfs_bilineal.py

# 3. Miembros estadísticos (cada uno escribe val.npy y test.npy; minutos cada uno)
python3 lin_final.py val && python3 lin_final.py test
python3 ideas/linear_plus/run.py val test
python3 ideas/analogs/run.py
python3 ideas/dayseq/run.py
python3 ideas/eof/run.py
python3 ideas/wind/run.py val test

# 4. Redes de validación (entrenadas hasta mayo; solo sirven para ajustar los pesos de la mezcla; CPU, ~30 min)
(cd app_run && ln -sfn ../real/data data && python3 snapshots.py notebook_validacion_E5_E8_E9.ipynb E5 E8 E9)

# 5. Las 12 redes de Kaggle en todas las horas del test (CPU, ~1 min)
(cd v4models && ln -sfn ../real/data data && python3 v4infer.py && python3 promedio_recetas.py)

# 6. Mezcla y v4.11 (CPU, ~5 min)
python3 make_v413b.py v411 0 0,0,0,0
#    -> entrega/v411/submission_v411.csv  (con beta 0 y suavizado 0,0,0,0 las «redes» son exactamente v4_ens.npy)

# 7. v416a (segundos)
python3 v416a.py
#    -> entrega/v416a/submission_v416a.csv (+ .zip)
```

## Qué está comprobado y qué no

| Comprobación | Resultado |
|---|---|
| `gfs_bilineal.py` frente a los `Gtr.npy` y `Gte.npy` usados en los envíos | Idénticos (diferencia 0) |
| `promedio_recetas.py` frente al `v4_ens.npy` usado | Diferencia máxima 3e-5 (redondeo de float32) |
| Pasos 6 y 7 con **estos** scripts (rutas cambiadas) y los arreglos de los miembros ya calculados | v4.11: mismas 646 800 filas e ids; 99.7 % de los valores idénticos y el resto difiere en **0.001** (último decimal del redondeo); la huella SHA-256 no coincide byte a byte. v416a: **idéntica** (misma huella `7f1dadfd…`), partiendo del CSV original de la v4.11 |
| Pasos 3 a 5 desde cero con estos scripts | **No re-ejecutados** por falta de tiempo. Los scripts son los mismos que generaron los arreglos; solo cambiaron las rutas |
| Notebook de `app_run/` (redes de validación E5, E8, E9) | Es el único notebook nuestro que define la receta E9 y su versión coincide con el registro de esa corrida. **No re-ejecutado** |

Cambios hechos a los scripts originales (ninguno toca la lógica):

- Las rutas absolutas de la máquina de trabajo se cambiaron por `VIGIA_RAIZ` (primera línea de cada archivo).
- `make_v47.py`: el `import stack` (solo se usa con la opción `stack=W35`, que la v4.11 no usa) quedó opcional, y la
  comparación informativa con envíos anteriores (v45, v46, v47) se salta si esos archivos no están.
- `gfs_bilineal.py`, `promedio_recetas.py` y `v416a.py` son nuevos: hacen en un archivo lo que antes se hizo con
  `ana2.py` + `ideas/analogs_verify/v2.py`, con una línea de consola y con `lbfit/final.py` (variante sin corrección de
  sesgo), respectivamente. Se comprobó que dan lo mismo (tabla de arriba).

## Honestidad sobre cómo se eligieron los números

- **Pesos de la mezcla:** se ajustan por mínimos cuadrados en junio (validación local), por variable y aparte para las 00Z.
  No usan la tabla de Kaggle.
- **0.64 / 0.36 de la v4.11 y los alfas de la v416a:** se eligieron **mirando la tabla pública de Kaggle** (envíos de
  prueba con distintos pesos). En particular, los alfas de la v416a (RH 0.64, **T 0.70**, **U 0.56**, V 0.64; fórmula
  `N + alfa × (B − N)`, con N = ensamble de redes y B = mezcla) se ajustaron con la parte pública. Puede que en la parte
  privada ganen menos o pierdan algo.
- Por eso recomendamos elegir como segundo envío final el ensamble de redes (0.49371), que no depende de esos ajustes y
  es exactamente el modelo de la app.

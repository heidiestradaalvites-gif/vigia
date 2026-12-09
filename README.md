# Vigía · qué lugares de papa revisar primero

**Equipo:** Los migajeros de tokens · Hackathon IA PUCP 2026 (DSC PUCP × IA-PUCP)
**Integrantes:** Heidy, Angel, Marco y Roberto · ⚠️ PENDIENTE: apellidos
**Producto:** <https://heidiestradaalvites-gif.github.io/vigia/app/> · también corre en local (ver abajo)
**Video pitch:** ⚠️ PENDIENTE: link (máximo 5 minutos)

Vigía es una app web para el **técnico de campo** que atiende varias zonas paperas de Áncash. Responde una pregunta: **¿qué lugares reviso primero y por qué?**

Toma el pronóstico global GFS (~27 km), lo pasa por **el mismo modelo con el que competimos en Kaggle** para obtener mapas de 3 km de la Cordillera Blanca y, con ellos, ordena los lugares según qué tan favorable es el tiempo de hoy y mañana para la rancha (tizón tardío) de la papa. Muestra los números que lo explican, las horas con poco viento y sin lluvia, y un aviso listo para copiar o mandar por WhatsApp.

## Cómo ejecutarlo

La app es una página estática: no hay nada que compilar ni claves de API. Necesita internet (Open-Meteo, mosaicos del mapa y el motor ONNX).

**En línea:** abrir <https://heidiestradaalvites-gif.github.io/vigia/app/>.

**En local, con Python** (cualquier sistema), desde la raíz del repositorio:

```bash
python -m http.server 8765
```

y abrir <http://localhost:8765/app/>.

**En Windows sin instalar nada:** `powershell -ExecutionPolicy Bypass -File servir.ps1` y abrir la misma dirección.

La cabecera dice con qué está trabajando: «Modelo a 3 km · … · pesos `5b7a5123`» cuando usa el modelo del equipo, o «Base» (GFS interpolado, sin IA) si el modelo no carga, con el motivo. El detalle de estados y pruebas está en [app/README.md](app/README.md).

## El modelo

| | |
|---|---|
| Qué es | Ensamble de **12 redes convolucionales**: 4 recetas (E3, E5, E7, E8) × 3 semillas, con relieve y «ancla» en el GFS |
| Entrada | Ventana de **5 horas del GFS** (t−2 … t+2), grilla 17×13, RH, T, U y V, más la hora UTC |
| Salida | Campo de 3 km, 70×35, RH (%), T (K), U y V (m/s) |
| Tamaño | `vigia.onnx` 16.9 MB (~4.2 M de valores: pesos de las 12 redes, climatología, relieve e interpolación) · `modelo.pt` 14.6 MB |
| Kaggle | Este ensamble es nuestro envío **0.49371** (LB público). Nuestro mejor puntaje es la mezcla v4.11 (**0.50954**), cuyo núcleo es este mismo ensamble |
| Igual al de Kaggle | `vigia.onnx` frente al `submission.csv` enviado, en las 646 800 filas: diferencia máxima **0.0006** (los CSV llevan 3 decimales) |
| Velocidad | 52 horas de pronóstico en ~5 s en CPU, un solo hilo |

## Qué envíos elegir como finales en Kaggle (recomendación)

Kaggle deja elegir 2 envíos. Recomendamos:

1. **El de mejor puntaje público: la v416a (0.50969)**, que supera a la v4.11 (0.50954). Es el ensamble de la app más una capa estadística que corre en Python.
2. **El ensamble de redes (0.49371)**: es **exactamente** el modelo que corre la app.

Por qué: (1) maximiza el puntaje esperado; (2) asegura que una de las dos selecciones sea el mismo modelo del producto, como piden las bases (regla 7d), y es la opción más estable porque sus pesos no se ajustaron mirando la tabla pública. Los pesos 0.64 / 0.36 de la v4.11 y los alfas de la v416a sí se eligieron con la tabla pública, así que en la parte privada podrían rendir algo menos.

## Cómo reproducir el modelo y los envíos

Solo con la data oficial de Kaggle (`data/`, ver [data/README.md](data/README.md)).

1. **Ensamble de redes (envío 0.49371 y pesos de la app).** En Kaggle: pestaña *Code* de la competencia → *New Notebook* → *File → Import Notebook* → [train/submission_notebook.ipynb](train/submission_notebook.ipynb). *Accelerator → GPU T4*, *Save & Run All*. Sale `submission.csv` y `models_kaggle/` (12 archivos de pesos).
   > **Nota:** el notebook de este repositorio es el que generó el envío 0.49371, pero está **sin salidas** (sin los resultados de las celdas). Si tienen la versión **con salidas** de su corrida en Kaggle (en Kaggle: abrir la versión del notebook → *File → Download notebook*), conviene reemplazar `train/submission_notebook.ipynb` por esa, con el mismo nombre: así quien revise ve los resultados sin volver a correrlo.
2. **Modelo de la app.** `python train/exportar_modelo_app.py --data data --pesos models_kaggle --notebook train/submission_notebook.ipynb --csv-kaggle submission.csv --salida models` arma `models/vigia.onnx`, `vigia.json`, `paridad.json` y `modelo.pt`, y comprueba que el ONNX reproduce el `submission.csv`.
3. **Mejor envío (v4.11 y v416a).** Pasos y comandos en [train/mezcla_final/README.md](train/mezcla_final/README.md).

Instalación para los pasos en Python:

```bash
python -m venv .venv && source .venv/bin/activate   # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Cómo usa el producto al modelo

`GFS actual (Open-Meteo) → ventana de 5 horas 17×13 → models/vigia.onnx → 70×35 a 3 km → señal por lugar, mapa y aviso`

- La entrada sigue el contrato del script oficial `app/gfs_forecast.py` (misma API, variante, grilla, unidades y horas en UTC). La app lee en `models/vigia.json` qué horas necesita el modelo y pide al GFS las horas previas y siguientes.
- `vigia.onnx` es **el mismo ensamble que generó el `submission.csv` de 0.49371**. La app comprueba su huella SHA-256 antes de usarlo y la muestra en pantalla.
- El comparador «GFS base · ~27 km / Modelo · ~3 km» enseña las dos fuentes a la misma hora, con la misma variable y la misma escala.

## Estructura

```text
├── README.md
├── REPORTE_PRODUCTO.md
├── GUION_VIDEO.md
├── requirements.txt
├── .gitignore
├── index.html                  ← lleva a app/ (para GitHub Pages)
├── servir.ps1                  ← servidor local para Windows
├── data/                       ← data de Kaggle (no se sube)
├── train/
│   ├── starter_notebook.ipynb      ← el de la plantilla, sin cambios
│   ├── submission_notebook.ipynb   ← entrenamiento del ensamble de 12 redes (envío 0.49371)
│   ├── exportar_modelo_app.py      ← del ensamble de Kaggle al ONNX de la app
│   ├── validar_submission.ps1      ← revisa el submission.csv antes de subirlo (Windows)
│   └── mezcla_final/               ← mejor envío (v4.11 y v416a)
├── models/                     ← vigia.onnx, vigia.json, paridad.json, modelo.pt
└── app/                        ← el producto
    ├── index.html, app.js, config.js, pruebas.js
    ├── comprobar_modelo.py     ← opcional: corre vigia.onnx con gfs_forecast.py para comparar con la app
    ├── gfs_forecast.py         ← de la plantilla
    └── ejemplo_producto.py     ← de la plantilla
```

## Límites que conviene saber

- La señal describe **el tiempo previsto**, no el estado de la parcela. No diagnostica rancha ni indica productos o dosis.
- La regla (tipo Hutton) no está validada en Áncash; sus umbrales son parámetros en `app/config.js`.
- Los valores son estimaciones por celda de ~3 km. La lluvia viene del GFS a ~27 km y no pasa por el modelo.
- El modelo se entrenó con febrero–junio de 2024; fuera de esa temporada su desempeño no está medido.
- La API gratuita de Open-Meteo es para uso no comercial.

## Fuentes y créditos

Data de la competencia: proyecto AIRE-ANDINO (PUCP). Pronóstico: GFS de NOAA vía Open-Meteo (CC BY 4.0). Mapa base: © OpenStreetMap. Relieve del mapa: Mapzen Terrain Tiles. Motor del mapa: MapLibre GL JS. Inferencia: ONNX Runtime Web.

Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E., & Castromonte, M. (2025). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial Intelligence in Geosciences, 6, 100143.

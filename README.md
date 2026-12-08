# Vigía · qué lugares de papa revisar primero

**Equipo:** Los migajeros de tokens · Hackathon IA PUCP 2026 (DSC PUCP × IA-PUCP)
**Integrantes:** Heidy, Angel, Marco y Roberto *(completar apellidos)*
**Video pitch:** *(pegar link; máximo 3 minutos)*
**Producto:** *(pegar link público cuando el modelo esté publicado)* · también corre en local, ver abajo

Vigía es una app web para el **técnico de campo** que atiende varias zonas paperas de Áncash. Responde una pregunta: **¿qué lugares reviso primero y por qué?**

Toma el pronóstico global GFS (~27 km), lo pasa por el modelo del equipo para obtener mapas de 3 km de la Cordillera Blanca y, con ellos, ordena los lugares según qué tan favorable es el tiempo de hoy y mañana para la rancha (tizón tardío) de la papa. Muestra los números que lo explican, las horas con poco viento y sin lluvia, y un aviso listo para copiar.

> **Estado al 7 de diciembre.** El notebook y la app están escritos y la ruta de inferencia de la app está probada con un modelo de prueba. **Falta correr el notebook con la data oficial** para obtener el `submission.csv` y los pesos. Hasta que `models/` tenga esos archivos, la app corre en modo «Base» (GFS interpolado, sin IA) y lo dice en la cabecera.

## Cómo ejecutarlo

Necesita internet (Open-Meteo, mosaicos del mapa y el motor ONNX).

**Con Python** (cualquier sistema), desde la raíz del repositorio:

```bash
python -m http.server 8765
```

**En Windows sin instalar nada:**

```powershell
powershell -ExecutionPolicy Bypass -File servir.ps1
```

Luego abre <http://localhost:8765/app/>. No hay nada que compilar ni claves de API.

La cabecera dice con qué está trabajando: «Modelo a 3 km · … · pesos `xxxxxxxx`» cuando usa el modelo del equipo, o «Base» cuando no. El detalle de estados y pruebas está en [app/README.md](app/README.md).

## Cómo reproducir el modelo

1. En Kaggle, pestaña *Code* de la competencia → *New Notebook* → *File → Import Notebook* → sube [train/submission_notebook.ipynb](train/submission_notebook.ipynb).
2. *Settings → Accelerator → GPU T4*, *Internet* activado y *Save & Run All*. Solo usa la data oficial.
3. De *Output* sale `vigia_corrida.zip` con todo lo de esa corrida: `submission.csv` (el envío) y la carpeta `models/` (`modelo.pt`, `vigia.onnx`, `vigia.json`, `paridad.json`), que se copia a [models/](models/).

Los pasos completos, qué revisar en el registro y qué hacer con el zip están en [train/CORRIDA_KAGGLE.md](train/CORRIDA_KAGGLE.md).

El notebook comprueba el contrato de la data, valida con las últimas dos semanas de junio, compara contra la climatología y el GFS interpolado, y verifica que el archivo exportado para la app da lo mismo que el CSV. [train/validar_submission.ps1](train/validar_submission.ps1) revisa el CSV antes de subirlo y comprueba que el CSV y los archivos del modelo sean de la misma corrida.

## Cómo usa el producto al modelo

`GFS actual (Open-Meteo) → entrada 17×13 → models/vigia.onnx → 70×35 a 3 km → señal por lugar, mapa y aviso`

- La entrada sigue el contrato del script oficial `app/gfs_forecast.py` (misma API, variante, grilla, unidades y horas en UTC).
- `vigia.onnx` es **el mismo módulo que generó el `submission.csv`**, exportado por el notebook. La app comprueba su huella SHA-256 antes de usarlo y la muestra en pantalla.
- El comparador «GFS base · ~27 km / Modelo · ~3 km» enseña las dos fuentes a la misma hora, con la misma variable y la misma escala.

## Estructura

```text
├── README.md
├── REPORTE_PRODUCTO.md
├── GUION_VIDEO.md
├── requirements.txt
├── index.html                  ← lleva a app/ (para GitHub Pages)
├── servir.ps1                  ← servidor local para Windows
├── data/                       ← data de Kaggle (no se sube)
├── train/
│   ├── starter_notebook.ipynb      ← el de la plantilla, sin cambios
│   └── submission_notebook.ipynb   ← el de la entrega
├── models/                     ← pesos y archivo del producto
└── app/                        ← el producto
```

## Límites que conviene saber

- La señal describe **el tiempo previsto**, no el estado de la parcela. No diagnostica rancha ni indica productos o dosis.
- La regla (tipo Hutton) no está validada en Áncash; sus umbrales son parámetros en `app/config.js`.
- Los valores son estimaciones por celda de ~3 km. La lluvia viene del GFS a ~27 km y no pasa por el modelo.
- La API gratuita de Open-Meteo es para uso no comercial.

## Fuentes y créditos

Data de la competencia: proyecto AIRE-ANDINO (PUCP). Pronóstico: GFS de NOAA vía Open-Meteo (CC BY 4.0). Mapa base: © OpenStreetMap. Relieve del mapa: Mapzen Terrain Tiles. Motor del mapa: MapLibre GL JS. Inferencia: ONNX Runtime Web.

Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E., & Castromonte, M. (2025). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial Intelligence in Geosciences, 6, 100143.

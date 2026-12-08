# Estado de la entrega · lunes 7 de diciembre de 2026, noche (Lima)

**CSV listo para Kaggle: sí. Mapa con el modelo real: funciona en local.** Faltan pasos que solo puede dar el equipo: enviar el CSV a Kaggle, decidir qué archivos van al repositorio público y publicar.

## a) Corrida usada

- **Kaggle, versión 1**, ejecutada por Fine. Notebook `vigia-2026-12-07b`, terminado el 8/12 a las 00:40 UTC con torch 2.11 en GPU: 25 épocas, semilla 0. El ONNX salió con el exportador clásico (TorchScript).
- Llegó en `vigia_corrida.zip`, que se abrió en una carpeta privada. **No se sube al repositorio**: `submission.csv` va solo a Kaggle.
- **Validación local** (16 al 30 de junio de 2024; no es el score de Kaggle):

  | | Skill local | RMSE RH | RMSE T | RMSE U | RMSE V |
  |---|---|---|---|---|---|
  | Climatología por hora | 0 | 17.18 % | 2.01 °C | 2.26 m/s | 1.95 m/s |
  | GFS interpolado | −0.316 | 15.44 % | 3.76 °C | 2.55 m/s | 2.66 m/s |
  | **Modelo (CNN con relieve)** | **0.338** | 9.91 % | 0.97 °C | 1.72 m/s | 1.61 m/s |

## b) Archivos y huellas SHA-256 (verificadas)

| Archivo | Huella | Coincide con `vigia.json` |
|---|---|---|
| `submission.csv` | `1d55babec86d56071c8c85e30770407873e92446b7381a0ff7810df8883224e7` | sí |
| `models/modelo.pt` | `e6f3866e1f51636ad40f666e6ff45a62573051fed9d9a3f5016566f4909b9561` | sí |
| `models/vigia.onnx` | `6c207103d0e6b71405c59746e18275b4252b8e7adcb65aac14444d27d814a4ab` | sí |
| `models/vigia.json` | `805688a30f19f985…` | (es el manifiesto) |
| `models/paridad.json` | `efb7705b885d785e…` | — |

## c) Pruebas

| Prueba | Dónde | Resultado |
|---|---|---|
| `submission.csv`: encabezado `id,RH,T,U,V`, 646 800 filas, 264 horas con sus 2450 celdas, sin ids repetidos, todo numérico, RH 0–100 %, T 265–299 K, U y V entre −18 y 10 m/s | Local (`train/validar_submission.ps1`) | **Pasó** |
| CSV, `modelo.pt` y `vigia.onnx` son de la misma corrida (huellas del manifiesto) | Local | **Pasó** |
| Ids y orden iguales a `sample_submission.csv` | Kaggle (Fine) | Según Fine, sí. **No verificado** por nosotros: no tenemos `sample_submission.csv` |
| ONNX frente a todo el CSV | — | **No ejecutada**: en Kaggle no se pudo instalar onnxruntime y aquí no tenemos `test.npz` (data oficial) |
| Paridad del mapa `/app/?prueba=paridad`: el ONNX en el navegador frente a la salida de PyTorch guardada en `paridad.json` (4 casos sintéticos) | Local | **PASA**. Diferencias máximas: RH 6.8e-5, T 8.0e-5, U 5.1e-5, V 5.2e-5 (tolerancia 0.02). Solo prueba ese ejemplo guardado, no el CSV |
| App normal (`/app/`) con el GFS actual bajado en vivo (52 horas completas, del 7/12 02 UTC al 9/12 05 UTC) | Local | **Pasó**: «Modelo a 3 km · CNN con relieve (starter) · pesos 6c207103», 52 h calculadas en 1.25 s, grilla exacta de la corrida, 14 de 14 lugares dentro de la cobertura |
| Huaraz el mar 8 a las 14:00, alternando GFS base y Modelo | Local | **Pasó**. Misma celda (fila 27, columna 18) y misma hora. Modelo: 17.8 °C, 51 %, 22 km/h. GFS interpolado: 14.7 °C, 66 %, 7 km/h. La ficha y la leyenda dicen la fuente; lectura de la ficha igual a la capa en 32 de 32 combinaciones |
| Valores del modelo con el GFS de hoy | Local | Temperatura de −5.1 a 28.1 °C. Mayor diferencia con el GFS interpolado: 13 °C en el macizo del Huascarán (modelo −1.9 °C, GFS 11.1 °C), donde el GFS no ve la altura |
| Fallos del modelo (huella distinta, archivo ausente, forma equivocada, archivo dañado) | Local, con modelos de prueba | **Pasó**: vuelve a «Base» y dice el motivo |
| GitHub Pages con el modelo | — | **No ejecutada**: no se publicó nada |

## d) Qué falta hacer a mano

| # | Qué | Quién |
|---|---|---|
| 1 | Enviar `submission.csv` a Kaggle (máximo 5 por día) y, al final, elegir los 2 envíos finales. Esta corrida es la del mapa | Equipo |
| 2 | Decidir si `models/` (los cuatro archivos) va al repositorio público. `vigia.onnx` lleva la climatología y el relieve derivados de la data del concurso; la plantilla pide los pesos en `models/` y la app los necesita para funcionar en la web | Equipo |
| 3 | Subir `models/` y estos cambios a la rama `preparar-modelo` (arrastrar los archivos a GitHub) | Heidy |
| 4 | Fusionar en `main` para publicar en GitHub Pages. Después, repetir `?prueba=paridad` y el modo normal en la página pública | Equipo (aprobación) |
| 5 | Si quieren el notebook con salidas en el repositorio, como pide la plantilla: descargarlo de la versión 1 en Kaggle (⋮ → Download code) y reemplazar `train/submission_notebook.ipynb` | Fine |
| 6 | Llenar en `REPORTE_PRODUCTO.md` el score público cuando Kaggle lo dé, y los nombres y enlaces que faltan | Equipo |

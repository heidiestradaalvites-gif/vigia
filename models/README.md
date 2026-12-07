# models/

Aquí van los archivos que escribe `train/submission_notebook.ipynb` al correr de principio a fin. **Todavía no están**: hay que correr el notebook en Kaggle y copiar aquí su carpeta `models/` completa.

| Archivo | Contenido |
|---|---|
| `modelo.pt` | Solo los pesos (`state_dict`), sin el estado del optimizador. |
| `vigia.onnx` | El mismo modelo que generó el `submission.csv`, listo para ejecutarse: pesos, normalización, climatología por hora y relieve normalizado. Es lo que carga la app. |
| `vigia.json` | Huellas SHA-256 de `vigia.onnx`, `modelo.pt` y `submission.csv`, nombres de entradas y salida, coordenadas de las grillas y resultados de validación. |
| `paridad.json` | Entrada sintética (no es data de la competencia) y la salida que dio PyTorch en el notebook. La app la repite con `?prueba=paridad`. |

Los cuatro archivos deben venir **de la misma corrida** que el `submission.csv` elegido como final. La app compara la huella de `vigia.onnx` con la de `vigia.json` y, si no coinciden, no usa el modelo.

Nota para el equipo: `vigia.onnx` lleva dentro la climatología y el relieve normalizado, que se derivan de la data de la competencia, y `vigia.json` lleva las coordenadas de la grilla. Si la organización prefiere que eso no quede en un repositorio público, se sube el archivo a Drive o Hugging Face y se pone aquí el link, como permite la plantilla.

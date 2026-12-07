# models/

Aquí van los archivos que escribe `train/submission_notebook.ipynb` al correr de principio a fin. **Todavía no están**: hay que correr el notebook en Kaggle y copiar aquí la carpeta `models/` de `vigia_corrida.zip`. Los pasos están en [train/CORRIDA_KAGGLE.md](../train/CORRIDA_KAGGLE.md).

| Archivo | Contenido |
|---|---|
| `modelo.pt` | Solo los pesos (`state_dict`), sin el estado del optimizador. |
| `vigia.onnx` | El mismo modelo que generó el `submission.csv`, listo para ejecutarse: pesos, normalización, climatología por hora y relieve normalizado. Es lo que carga la app. |
| `vigia.json` | Huellas SHA-256 de `vigia.onnx`, `modelo.pt` y `submission.csv`; versión del notebook y exportador usado; nombres de entradas y salida; coordenadas de las grillas y resultados de la validación local. |
| `paridad.json` | Entrada sintética (no es data de la competencia) y la salida que dio PyTorch en el notebook. La app la repite con `?prueba=paridad`. |

Los cuatro archivos deben venir **de la misma corrida** que el `submission.csv` elegido como final; no se mezclan archivos de corridas distintas. Para comprobarlo:

```powershell
powershell -ExecutionPolicy Bypass -File train\validar_submission.ps1 -Csv submission.csv -Meta models\vigia.json
```

La app compara la huella de `vigia.onnx` con la de `vigia.json`. Si no coinciden, o si el archivo falta, está dañado o no tiene las formas del contrato, no usa el modelo: vuelve a «Base» (GFS interpolado) y dice el motivo en la cabecera.

Nota para el equipo: `vigia.onnx` lleva dentro la climatología y el relieve normalizado, que se derivan de la data de la competencia, y `vigia.json` lleva las coordenadas de la grilla. Si la organización prefiere que eso no quede en un repositorio público, se sube el archivo a Drive o Hugging Face y se pone aquí el link, como permite la plantilla.

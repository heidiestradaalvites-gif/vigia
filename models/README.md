# models/

Aquí están los archivos del modelo que corre la app: el **ensamble de Kaggle de 12 redes** (recetas E3, E5, E7 y E8 × 3 semillas), el mismo que generó nuestro envío `submission.csv` con **LB público 0.49371** (SHA-256 del CSV `f4b8c967…`).

| Archivo | Contenido |
|---|---|
| `vigia.onnx` | El ensamble completo, listo para ejecutarse (16.9 MB, SHA-256 `5b7a5123…`): pesos de las 12 redes, normalización, climatología por hora, relieve e interpolación. Es lo que carga la app. |
| `vigia.json` | Huellas SHA-256 de `vigia.onnx`, `modelo.pt` y del `submission.csv` de Kaggle; nombres de entradas y salida; ventana de horas (`offsets` = `[-2, -1, 0, 1, 2]`, es decir t−2 … t+2; `forma_x` = `[5, 17, 13, 4]`); coordenadas de las grillas y resultados de la validación. |
| `modelo.pt` | Los pesos de las 12 redes en formato PyTorch (14.6 MB), sin el estado del optimizador. |
| `paridad.json` | Una entrada sintética (no es data de la competencia) y la salida que dio PyTorch. La app la repite con `?prueba=paridad` y dice «PASA» si coincide. |

**Igual al de Kaggle.** Al correr `vigia.onnx` sobre el test de la competencia sale el mismo `submission.csv` que enviamos: diferencia máxima **0.0006** en las 646 800 filas (el CSV lleva 3 decimales).

**De dónde salen.** El notebook [`train/submission_notebook.ipynb`](../train/submission_notebook.ipynb) entrena las 12 redes en Kaggle y deja sus pesos en `models_kaggle/`. Luego [`train/exportar_modelo_app.py`](../train/exportar_modelo_app.py) arma estos cuatro archivos y comprueba que el ONNX reproduce el `submission.csv`:

```bash
python train/exportar_modelo_app.py --data data --pesos models_kaggle --notebook train/submission_notebook.ipynb --csv-kaggle submission.csv --salida models
```

Los cuatro archivos deben venir **de la misma corrida** que el `submission.csv`; no se mezclan archivos de corridas distintas. En Windows se puede comprobar con:

```powershell
powershell -ExecutionPolicy Bypass -File train\validar_submission.ps1 -Csv submission.csv -Meta models\vigia.json
```

La app compara la huella de `vigia.onnx` con la de `vigia.json`. Si no coinciden, o si el archivo falta, está dañado o no tiene las formas esperadas, no usa el modelo: vuelve a «Base» (GFS interpolado) y dice el motivo en la cabecera.

Nota: `vigia.onnx` lleva dentro la climatología y el relieve normalizado, que se derivan de la data de la competencia, y `vigia.json` lleva las coordenadas de la grilla. Si la organización prefiere que eso no quede en un repositorio público, se sube el archivo a Drive o Hugging Face y se pone aquí el link, como permite la plantilla.

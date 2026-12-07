# Corrida en Kaggle: pasos exactos

La corrida produce las dos cosas que faltan:

- **`submission.csv`**, que se sube a Kaggle.
- **La carpeta `models/`**, que activa el mapa de 3 km en la app.

Las dos salen del **mismo** modelo y de la **misma** corrida. Subir el CSV a Kaggle no activa el mapa: el mapa necesita la carpeta `models/`.

## Parte 1 · Quien tiene acceso a la competencia en Kaggle

1. Entra con tu cuenta del equipo a <https://www.kaggle.com/competitions/hackathon-ia-pucp-2026> → pestaña **Code** → **New Notebook**.
2. **File → Import Notebook** → sube `train/submission_notebook.ipynb`. Para bajarlo del repositorio: ábrelo en GitHub → botón *Download raw file*.
3. En el panel derecho:
   - **Input**: debe estar la data de la competencia. Si no aparece: *Add Input → Competitions →* la competencia.
   - **Settings → Accelerator**: *GPU T4*.
   - **Settings → Internet**: activado. Se usa solo para instalar `onnx`/`onnxscript` si faltan; Kaggle puede pedir verificar tu teléfono.
4. **Save Version → Save & Run All (Commit)**. Espera a que la versión termine. La duración no está medida: son 25 épocas en GPU.
5. Abre la versión terminada y revisa el registro (*Logs*):
   - Sección 2 (contrato): todas las líneas `OK`, ninguna `FALLA`.
   - `PARIDAD ONNX–CSV: PASA`.
   - Última celda: `Exportación ONNX: hecha (...) · verificada contra el CSV: sí` y `Paquete de la corrida: vigia_corrida.zip`.
   - **Anota** el número de versión de Kaggle (por ejemplo, *Version 2*), el enlace del notebook, la línea `Modelo (CNN con relieve) skill local ...` y el `sha256` de `submission.csv`.
6. En **Output** de esa versión, descarga **`vigia_corrida.zip`**: un solo archivo con todo lo de esa corrida. Descarga también el notebook con sus salidas (menú **⋮ → Download code**); la plantilla pide el notebook con salidas en el repositorio.
7. Pásale a Heidy el zip y el notebook por un canal **privado** (WhatsApp o Drive solo para el equipo). No lo publiques: lleva la climatología de la data del concurso, que no se puede redistribuir.
8. **Subir a Kaggle**: lo deciden como equipo. Se hace desde la versión del notebook (*Output → Submit*) o en la competencia con *Submit Prediction*, subiendo ese `submission.csv`. Hay un máximo de 5 envíos por día. Al final hay que **elegir 2 envíos finales**: anoten cuál corresponde a esta corrida, que es la del mapa.

Si la versión falla, copia el texto del error tal cual y pásalo. Si se vuelve a correr, se usa el zip **nuevo completo**: no hay que mezclar archivos de dos corridas.

## Parte 2 · Con el zip en la PC (Heidy)

1. Descomprime `vigia_corrida.zip` en la raíz del repositorio. La carpeta `models/` del zip reemplaza los archivos de `models/` y deja el `README.md`.
2. Comprueba el CSV y que todo sea de la misma corrida:

   ```powershell
   powershell -ExecutionPolicy Bypass -File train\validar_submission.ps1 -Csv submission.csv -Meta models\vigia.json
   ```

   Tiene que terminar en `RESULTADO: el CSV pasa todas las comprobaciones.` Si además tienes `sample_submission.csv`, agrega `-Muestra sample_submission.csv` para comprobar los ids y su orden.
3. Levanta la app y abre la prueba de paridad:

   ```powershell
   powershell -ExecutionPolicy Bypass -File servir.ps1
   ```

   - `http://localhost:8765/app/?prueba=paridad` → la cabecera debe decir **«Paridad con el notebook: PASA»**.
   - `http://localhost:8765/app/` → la cabecera debe decir **«Modelo a 3 km · CNN con relieve (starter) · pesos xxxxxxxx»**. Esos 8 caracteres son el inicio del `sha256` de `vigia.json`.
4. Sube a la rama del repositorio la carpeta `models/` completa (los cuatro archivos) y, si lo tienes, el notebook con salidas en `train/`. `submission.csv` no va al repositorio.

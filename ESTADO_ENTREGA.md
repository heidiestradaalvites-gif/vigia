# Estado de la entrega · lunes 7 de diciembre de 2026, 18:15 (Lima)

**No está terminado.** Falta la corrida del notebook en Kaggle con la data oficial. Sin ella no hay `submission.csv` ni archivos del modelo, y la app sigue en modo «Base» (GFS interpolado). Todo lo que dependía de esa corrida está preparado y probado con modelos de prueba.

## a) Corrida de Kaggle y CSV

- **Corrida verificable: no encontrada.** No está en el repositorio (`models/` solo tiene su README), ni en Descargas, Escritorio o Documentos de la PC de Heidy, ni en su Drive (búsqueda por nombre de archivo).
- **Kaggle: no verificado.** Heidy no tiene acceso a la competencia y el navegador de pruebas no abre kaggle.com.
- **`submission.csv`: no existe todavía.** Tampoco hay versión de notebook corrida, resultado de validación ni huella SHA-256 que registrar. No hay score de Kaggle.

## b) Archivos del modelo

Ninguno disponible: **no verificado**. De la corrida deben salir, juntos en `vigia_corrida.zip`: `submission.csv`, `models/modelo.pt`, `models/vigia.onnx`, `models/vigia.json` y `models/paridad.json`. `vigia.json` trae las huellas SHA-256 de los otros tres. `train/validar_submission.ps1 -Meta` comprueba que todo sea de la misma corrida.

## c) Pruebas ejecutadas

| Prueba | Dónde | Datos | Resultado |
|---|---|---|---|
| Tensor de entrada de la app frente al script oficial `gfs_forecast.py` (misma descarga de Open-Meteo, 35 horas y 33 ventanas t−2, t−1, t) | Local | GFS en vivo | **Pasó**: diferencia 0 en RH, T (K), U y V; misma hora UTC y orientación (fila 0 = norte) |
| Carga del modelo por la ruta normal: leer `vigia.json`, comprobar la huella de `vigia.onnx`, abrir la sesión y mostrar «Modelo a 3 km · pesos xxxxxxxx» | Local | Simulación: modelo mínimo de prueba en `models/` | **Pasó** |
| `?prueba=paridad` con un `paridad.json` calculado aparte (en PowerShell) | Local | Simulación | **Pasó**: PASA con diferencias de 1.4e-5 a 1.1e-4 (tolerancia 0.02). Con la salida alterada en 0.05 marca FALLA |
| Fallos del modelo: huella distinta, archivo ausente, forma equivocada, archivo dañado | Local | Simulación | **Pasó**: en los cuatro vuelve a «Base», desactiva el botón «Modelo» y dice el motivo |
| Huaraz con punto y hora fijos (mar 8, 14:00): alternar GFS base y Modelo, con y sin celdas | Local | Simulación | **Pasó**: misma celda, día y hora; la ficha y la leyenda dicen la fuente; lectura de la ficha igual a la capa en 32 de 32 combinaciones |
| Autoprueba de georreferencia `?prueba=geo` | Local | Simulación | **Pasó**: 47 de 47 |
| Inferencia con una red de la misma arquitectura (pesos al azar), 52 horas | Local | Simulación | **Medido**: 1.3 s de una vez y 1.6 s en tandas de 8 h, con salida idéntica. La página no se congela. El mapa base aparece antes, en ~0.2 s |
| Validador del CSV con 646 800 filas sintéticas: un CSV correcto y cinco con un error cada uno; misma corrida sí y no | Local | Simulación | **Pasó**: el correcto pasa en 4.5 s y cada error se detecta |
| Notebook: sintaxis de las 14 celdas de código; exportador ONNX simulado en 5 escenarios; armado de `vigia_corrida.zip` | Local | Simulación | **Pasó** |
| Ejecución real del notebook en Kaggle | — | Data oficial | **No verificado** |
| Paridad y «Modelo a 3 km» con el modelo real | — | — | **No verificado** |
| Página pública: versión actual (mapa v2, modo Base) | Web pública | GFS en vivo | Pasó el 7/12 a las 17:28. Los cambios de esta rama **no están publicados** |
| Paridad y «Modelo a 3 km» en GitHub Pages | — | — | **No verificado** |

## d) Qué falta, quién y el paso exacto

| # | Qué | Quién | Paso exacto |
|---|---|---|---|
| 1 | Correr el notebook con la data oficial | Integrante con acceso a Kaggle (jefe de grupo) | [train/CORRIDA_KAGGLE.md](train/CORRIDA_KAGGLE.md), parte 1. Al final, pasar a Heidy `vigia_corrida.zip` y el notebook con salidas por un canal privado |
| 2 | Validar el CSV y conectar el modelo | Heidy, con Claude | Misma guía, parte 2: `validar_submission.ps1 -Meta`, copiar `models/`, `?prueba=paridad` → PASA y `/app/` → «Modelo a 3 km», y subir `models/` a la rama |
| 3 | Subir el CSV a Kaggle y elegir los 2 envíos finales | Equipo | Lo deciden ustedes: máximo 5 envíos por día. Anotar qué envío es el de esta corrida, que es la del mapa |
| 4 | Publicar en GitHub Pages | Equipo (aprobación) | Fusionar la rama en `main`. Después, repetir `?prueba=paridad` y el modo normal en la página pública |
| 5 | Decidir si `vigia.onnx` y `vigia.json` van en el repositorio público | Equipo | Llevan la climatología, el relieve y las coordenadas derivados de la data, que no se puede redistribuir. La alternativa es un enlace privado |
| 6 | Repositorio de entrega | Equipo | La plantilla pide crearlo con «Use this template» desde la plantilla oficial. Este repositorio no salió de ella: confirmar cómo lo entregan |

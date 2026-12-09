# Reporte del producto · Los migajeros de tokens

**Integrantes:** Heidy, Angel, Marco y Roberto · ⚠️ PENDIENTE: apellidos
**Producto:** Vigía · <https://heidiestradaalvites-gif.github.io/vigia/app/> (también corre en local, ver README)
**Video pitch:** ⚠️ PENDIENTE: link

---

## 1. ¿Qué modelo o arquitectura usaron?

Un **ensamble de 12 redes convolucionales** (4 recetas × 3 semillas), entrenado en Kaggle con el notebook `train/submission_notebook.ipynb`. Cada red recibe una **ventana de 5 horas del GFS** (t−2 a t+2; 4 variables en la grilla de 17×13) y la hora del día, la lleva a la grilla de 3 km con las coordenadas reales de ambas grillas, le suma el relieve (DEM oficial) y predice la corrección sobre un punto de partida:

- **E3** parte de la climatología de esa hora (la receta base, heredada de nuestra primera versión).
- **E5** parte del **«ancla GFS»**: climatología + la anomalía del GFS de esa hora llevada a 3 km. Así el cambio de estación (de lluvias a seca: el test es julio–agosto) entra por el GFS y la red no tiene que adivinarlo.
- **E7** es E5 dando más peso a las semanas más recientes del entrenamiento.
- **E8** es la red del starter con el ancla GFS (ventana t−2 a t).

La salida final es el promedio simple de las 4 recetas (cada una, promedio de sus 3 semillas). La pérdida es la métrica de la competencia. Validamos con un corte temporal: entrenando de febrero a mayo y midiendo en **junio completo** de 2024, que imita el salto de estación del test. Las 12 redes finales se reentrenaron con todas las horas de entrenamiento.

Nuestro mejor puntaje (v4.11) usa **este mismo ensamble como núcleo** y le agrega una capa estadística en Python: regresión lineal por píxel, análogos (horas parecidas del pasado), patrones espaciales (EOF), un modelo de viento y el GFS interpolado, combinados con pesos ajustados en junio (resultado final: 0.64 × mezcla + 0.36 × redes). La app corre el ensamble de redes; la capa estadística no corre en el navegador.

| | |
|---|---|
| Arquitectura | Ensamble de 12 CNN con relieve y ancla en el GFS: 4 recetas (E3, E5, E7, E8) × 3 semillas, promediadas. Ventana del GFS de 5 horas (t−2 … t+2) |
| Parámetros / tamaño de los pesos | ~4.2 M de valores en `vigia.onnx` (16.9 MB): los pesos de las 12 redes más la climatología, el relieve y la interpolación, que van dentro. `modelo.pt` (solo pesos): 14.6 MB |
| Score en el leaderboard público | **0.49371** el ensamble de redes (= modelo de la app). Mejor envío del equipo: **0.50969** (v416a = mismo ensamble + capa estadística, con un peso por variable; la v4.11 sacó 0.50954) |
| Score en tu validación local | Skill **0.3925** (ensamble de las 4 recetas, 1 semilla cada una) en junio de 2024, frente a 0 de la climatología por hora y **−0.2376** del GFS interpolado. RMSE: RH 9.88 %, T 0.98 °C, U 1.67 m/s, V 1.56 m/s. No es el score de Kaggle ni se compara directamente (otro periodo) |
| Tiempo de inferencia (24 horas de pronóstico) y hardware | ~2.2 s por 24 h (52 h en 4.7 s; 90 ms por hora) con ONNX Runtime 1.29 en CPU (Intel Xeon, 1 hilo), con el mismo `vigia.onnx` que carga la app. En el navegador corre con ONNX Runtime Web, también en un hilo |

**Es el mismo modelo que en Kaggle.** `vigia.onnx` se exportó con los pesos exactos de la corrida de Kaggle; frente al `submission.csv` enviado (0.49371), en las 646 800 filas, la diferencia máxima es **0.0006** (el CSV lleva 3 decimales). La app comprueba la huella SHA-256 del archivo y la muestra.

## 2. ¿Para quién es y qué problema le resuelve?

Para el **técnico de campo** de un programa o una municipalidad que atiende varias zonas paperas de Áncash. Cada mañana decide a qué comunidades ir primero, y hoy lo decide con un pronóstico regional que da un solo número para un valle, una ladera y una puna.

Con Vigía abre una lista ordenada de sus lugares: primero los que tienen el tiempo más favorable para la rancha hoy y mañana, con las horas de humedad alta y la temperatura mínima que lo explican. La decisión que cambia es el orden de las visitas y a quién avisar primero.

## 3. ¿Cuál es la propuesta de valor del producto?

En un minuto, el técnico sabe qué lugares revisar primero y tiene un aviso prudente listo para compartir, con el dato del valle concreto en vez del promedio de una celda de 27 km.

En la validación (junio de 2024) el modelo reduce el error de temperatura de 3.71 °C (GFS interpolado) a **0.98 °C**, y el de humedad de 16.6 % a **9.9 %** (RMSE en toda la grilla de 3 km). Son justo las dos variables que usa la señal de rancha. En montaña la diferencia se nota: el GFS no «ve» la altura y en las laderas altas marca temperaturas de valle.

## 4. ¿Por qué tu producto es diferente a algo usual?

- **Prioriza, no solo muestra.** Una app de clima enseña un mapa; Vigía ordena los lugares del técnico y explica por qué.
- **Enseña qué aporta el modelo.** El comparador «GFS base / Modelo» muestra las dos fuentes en el mismo punto, a la misma hora y con la misma escala; «Ver celdas» deja ver la resolución real de cada una.
- **No inventa.** Si faltan horas del pronóstico o el punto está fuera de la cobertura, dice «Sin datos» o «Fuera de cobertura» y no emite aviso. Nunca convierte un dato ausente en «riesgo bajo».
- **Es prudente.** Habla de condiciones del tiempo, no diagnostica la parcela, y no indica productos ni dosis.
- **Sin instalar nada:** el modelo corre en el navegador. Se abre en el teléfono, pero ahí el cálculo del modelo tarda más que en una PC (en una PC sin tarjeta gráfica, unos 23 s para las 53 horas; mientras tanto la lista y el mapa ya se pueden usar con el GFS base).

## 5. ¿Cómo usa el producto la salida de tu modelo?

1. La app descarga el GFS actual de Open-Meteo con el mismo contrato del script oficial `gfs_forecast.py` (221 puntos de la grilla de 0.25°, horas en UTC). Lee en `models/vigia.json` qué horas necesita el modelo (t−2 … t+2) y pide también las horas previas y siguientes, para que cada hora mostrada tenga su ventana completa.
2. Arma para cada hora la ventana de 5 horas y ejecuta `models/vigia.onnx` en el navegador (ONNX Runtime Web). Ese archivo es el ensamble de 12 redes que generó nuestro `submission.csv` de Kaggle; la app comprueba su huella SHA-256 y la muestra.
3. Con los mapas de 3 km de humedad y temperatura cuenta, para la celda de cada lugar, las horas de humedad alta y la mínima de hoy y de mañana, y aplica una regla tipo Hutton para la señal (alta, media o baja). Con el viento del modelo y la lluvia del GFS marca las horas de día con poco viento y sin lluvia.
4. Muestra la lista priorizada, el mapa 2D y 3D, la ficha del lugar con sus gráficos de 48 horas y el aviso para copiar o abrir como borrador en WhatsApp.

No se usa ningún LLM. El relieve del mapa 3D es solo visual.

## 6. Limitaciones y próximos pasos

- La regla de rancha se calibró en Gran Bretaña y **no está validada en Áncash**. El siguiente paso es contrastarla con registros de campo (INIA, CIP) y ajustar los umbrales.
- La lluvia viene del GFS a ~27 km: en montaña es la variable menos confiable del producto.
- El viento es donde el modelo tiene más margen de mejora. En validación su error queda en 74 % (U) y 82 % (V) del error de la climatología, mientras que en temperatura baja a 48 % y en humedad a 40 % (RMSE: U 1.67 y V 1.56 m/s, frente a 2.27 y 1.90 de la climatología).
- El modelo se entrenó con febrero–junio de 2024; fuera de esa temporada su desempeño no está medido.
- La capa estadística de nuestro mejor envío (v4.11) mejora el puntaje en Kaggle, pero hoy solo corre en Python; llevarla a la app es un paso siguiente.
- Los lugares de ejemplo son capitales de distrito con coordenadas aproximadas; en el uso real se cargan las comunidades o parcelas del técnico.
- Para un uso comercial hacen falta el plan de pago de Open-Meteo y un proveedor de mosaicos propio.

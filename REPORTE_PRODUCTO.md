# Reporte del producto · Los migajeros de tokens

**Integrantes:** Heidy, Angel, Marco y Roberto *(completar apellidos)*
**Producto:** Vigía · *(link público, o «se ejecuta en local, ver README»)*
**Video pitch:** *(link)*

> Borrador del 7 de diciembre, con los números de la corrida en Kaggle del 8/12 a las 00:40 UTC: versión 1, notebook `vigia-2026-12-07b`, pesos `6c207103`. Lo que sigue marcado **PENDIENTE** depende del leaderboard. No se entrega con casillas pendientes.

---

## 1. ¿Qué modelo o arquitectura usaron?

Una red convolucional pequeña con relieve, partiendo del starter oficial. Recibe tres horas del GFS (t−2, t−1 y t; 4 variables en la grilla de 17×13) más la hora del día, pasa por dos convoluciones en la grilla gruesa, se lleva a la grilla de 3 km con las coordenadas reales de ambas grillas, se le suman el relieve (DEM oficial) y un mapa estático aprendido, y dos convoluciones más predicen la **anomalía respecto de la climatología de esa hora** para humedad, temperatura y viento U y V. La pérdida es el error cuadrático medio sobre las anomalías normalizadas.

La validación es un corte temporal: se entrena del 18 de febrero al 15 de junio y se valida del 16 al 30 de junio de 2024. La climatología y la normalización se calculan solo con las horas de entrenamiento. En la misma validación se miden dos referencias: la climatología y el GFS interpolado por coordenadas.

| | |
|---|---|
| Arquitectura | CNN con relieve (starter): 2 conv en 17×13 → interpolación a 70×35 → 3 conv con DEM y mapa estático |
| Parámetros / tamaño de los pesos | 143 956 parámetros entrenables, contados a partir de la arquitectura. `modelo.pt` pesa 0.58 MB. `vigia.onnx` pesa 3.7 MB porque además lleva la climatología, la normalización, el relieve y la interpolación |
| Score en el leaderboard público | **PENDIENTE**: el CSV de esta corrida todavía no se envió |
| Score en tu validación local | Skill local **0.338** del modelo, frente a 0 de la climatología por hora y −0.316 del GFS interpolado, en la validación del 16 al 30 de junio de 2024. No es el score de Kaggle ni se puede comparar directamente con él (otro periodo y otro divisor) |
| Tiempo de inferencia (24 horas de pronóstico) y hardware | 52 horas en 1.25 s (unos 0.6 s por cada 24 h) en el navegador, con ONNX Runtime Web en un solo hilo, en una laptop con Intel Core i5-12450HX y 8 GB de RAM. Medido en la app con el modelo real |

## 2. ¿Para quién es y qué problema le resuelve?

Para el **técnico de campo** de un programa o una municipalidad que atiende varias zonas paperas de Áncash. Cada mañana decide a qué comunidades ir primero, y hoy lo decide con un pronóstico regional que da un solo número para un valle, una ladera y una puna.

Con Vigía abre una lista ordenada de sus lugares: primero los que tienen el tiempo más favorable para la rancha hoy y mañana, con las horas de humedad alta y la temperatura mínima que lo explican. La decisión que cambia es el orden de las visitas y a quién avisar primero.

## 3. ¿Cuál es la propuesta de valor del producto?

En un minuto, el técnico sabe qué lugares revisar primero y tiene un aviso prudente listo para compartir, con el dato del valle concreto en vez del promedio de una celda de 27 km.

En la validación (16 al 30 de junio de 2024) el modelo reduce el error de temperatura de 3.76 °C (GFS interpolado) a **0.97 °C**, y el de humedad de 15.4 % a **9.9 %** (RMSE en toda la grilla de 3 km). En la figura `validacion_valle_ladera.png` de la corrida se ve en una ladera a 4606 m: en las horas de más calor, el GFS interpolado marca unos 15–17 °C, mientras el WRF de referencia y el modelo quedan entre 7 y 10 °C (valores leídos del gráfico, aproximados).

## 4. ¿Por qué tu producto es diferente a algo usual?

- **Prioriza, no solo muestra.** Una app de clima enseña un mapa; Vigía ordena los lugares del técnico y explica por qué.
- **Enseña qué aporta el modelo.** El comparador «GFS base / Modelo» muestra las dos fuentes en el mismo punto, a la misma hora y con la misma escala; «Ver celdas» deja ver la resolución real de cada una.
- **No inventa.** Si faltan horas del pronóstico o el punto está fuera de la cobertura, dice «Sin datos» o «Fuera de cobertura» y no emite aviso. Nunca convierte un dato ausente en «riesgo bajo».
- **Es prudente.** Habla de condiciones del tiempo, no diagnostica la parcela, y no indica productos ni dosis.
- **Funciona en el teléfono** y sin instalar nada: el modelo corre en el navegador.

## 5. ¿Cómo usa el producto la salida de tu modelo?

1. La app descarga el GFS actual de Open-Meteo con el mismo contrato del script oficial `gfs_forecast.py` (221 puntos de la grilla de 0.25°, horas en UTC).
2. Arma las ventanas de tres horas y ejecuta `models/vigia.onnx` en el navegador (ONNX Runtime Web). Ese archivo lo exporta el notebook a partir del mismo módulo que genera el `submission.csv`; la app comprueba su huella SHA-256 y la muestra.
3. Con los mapas de 3 km de humedad y temperatura cuenta, para la celda de cada lugar, las horas de humedad alta y la mínima de hoy y de mañana, y aplica una regla tipo Hutton para la señal (alta, media o baja). Con el viento del modelo y la lluvia del GFS marca las horas de día con poco viento y sin lluvia.
4. Muestra la lista priorizada, el mapa 2D y 3D, la ficha del lugar con sus gráficos de 48 horas y el aviso para copiar o abrir como borrador en WhatsApp.

No se usa ningún LLM. El relieve del mapa 3D es solo visual.

## 6. Limitaciones y próximos pasos

- La regla de rancha se calibró en Gran Bretaña y **no está validada en Áncash**. El siguiente paso es contrastarla con registros de campo (INIA, CIP) y ajustar los umbrales.
- La lluvia viene del GFS a ~27 km: en montaña es la variable menos confiable del producto.
- El viento es donde el modelo tiene más margen de mejora. En validación su error queda en 76 % (U) y 83 % (V) del error de la climatología, mientras que en temperatura baja a 48 % y en humedad a 58 % (RMSE: U 1.72 y V 1.61 m/s, frente a 2.26 y 1.95 de la climatología).
- El modelo se entrenó con febrero–junio de 2024; fuera de esa temporada su desempeño no está medido.
- Los lugares de ejemplo son capitales de distrito con coordenadas aproximadas; en el uso real se cargan las comunidades o parcelas del técnico.
- Para un uso comercial hacen falta el plan de pago de Open-Meteo y un proveedor de mosaicos propio.

# Reporte del producto · Los migajeros de tokens

**Integrantes:** Heidy, Angel, Marco y Roberto *(completar apellidos)*
**Producto:** Vigía · *(link público, o «se ejecuta en local, ver README»)*
**Video pitch:** *(link)*

> Borrador del 7 de diciembre. Las casillas marcadas **PENDIENTE** se llenan con los números de la corrida final del notebook y del leaderboard. No se entrega con casillas pendientes.

---

## 1. ¿Qué modelo o arquitectura usaron?

Una red convolucional pequeña con relieve, partiendo del starter oficial. Recibe tres horas del GFS (t−2, t−1 y t; 4 variables en la grilla de 17×13) más la hora del día, pasa por dos convoluciones en la grilla gruesa, se lleva a la grilla de 3 km con las coordenadas reales de ambas grillas, se le suman el relieve (DEM oficial) y un mapa estático aprendido, y dos convoluciones más predicen la **anomalía respecto de la climatología de esa hora** para humedad, temperatura y viento U y V. La pérdida es el error cuadrático medio sobre las anomalías normalizadas.

La validación es un corte temporal: se entrena del 18 de febrero al 15 de junio y se valida del 16 al 30 de junio de 2024. La climatología y la normalización se calculan solo con las horas de entrenamiento. En la misma validación se miden dos referencias: la climatología y el GFS interpolado por coordenadas.

| | |
|---|---|
| Arquitectura | CNN con relieve (starter): 2 conv en 17×13 → interpolación a 70×35 → 3 conv con DEM y mapa estático |
| Parámetros / tamaño de los pesos | **PENDIENTE** (lo imprime la sección 10 del notebook) |
| Score en el leaderboard público | **PENDIENTE** (primera submission del equipo) |
| Score en tu validación local | **PENDIENTE** (sección 8 del notebook: skill local del modelo, de la climatología y del GFS interpolado) |
| Tiempo de inferencia (24 horas de pronóstico) y hardware | **PENDIENTE** con el modelo real. La app lo mide en cada carga: `VIGIA_PRUEBAS.estado()` en la consola del navegador. |

## 2. ¿Para quién es y qué problema le resuelve?

Para el **técnico de campo** de un programa o una municipalidad que atiende varias zonas paperas de Áncash. Cada mañana decide a qué comunidades ir primero, y hoy lo decide con un pronóstico regional que da un solo número para un valle, una ladera y una puna.

Con Vigía abre una lista ordenada de sus lugares: primero los que tienen el tiempo más favorable para la rancha hoy y mañana, con las horas de humedad alta y la temperatura mínima que lo explican. La decisión que cambia es el orden de las visitas y a quién avisar primero.

## 3. ¿Cuál es la propuesta de valor del producto?

En un minuto, el técnico sabe qué lugares revisar primero y tiene un aviso prudente listo para compartir, con el dato del valle concreto en vez del promedio de una celda de 27 km.

*(Cuantificar solo con evidencia: por ejemplo, la diferencia de temperatura entre un valle y una ladera cercana que el modelo recupera y el GFS interpolado no, tomada de la figura `validacion_valle_ladera.png` del notebook. PENDIENTE.)*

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
- El viento es donde el modelo tiene más margen de mejora *(confirmar con los RMSE por variable de la corrida final)*.
- El modelo se entrenó con febrero–junio de 2024; fuera de esa temporada su desempeño no está medido.
- Los lugares de ejemplo son capitales de distrito con coordenadas aproximadas; en el uso real se cargan las comunidades o parcelas del técnico.
- Para un uso comercial hacen falta el plan de pago de Open-Meteo y un proveedor de mosaicos propio.

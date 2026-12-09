# app/ · Vigía

App web estática (HTML, CSS y JavaScript, sin compilación). Corre en cualquier servidor de archivos y en GitHub Pages.

| Archivo | Qué hace |
|---|---|
| `index.html` | Estructura y estilos. |
| `config.js` | Todo lo ajustable: contrato de entrada, grilla de salida, ruta del modelo, regla y lugares. |
| `app.js` | Descarga del GFS, inferencia del modelo, regla, mapa 2D/3D, ficha y aviso. |
| `pruebas.js` | Modelo de prueba para `?prueba=modelo`. No se usa en el funcionamiento normal. |
| `comprobar_modelo.py` | Opcional: corre el mismo `vigia.onnx` con el script oficial `gfs_forecast.py` para comparar valores con la app. |
| `gfs_forecast.py`, `ejemplo_producto.py` | Archivos de la plantilla oficial, sin cambios. |

## Flujo de punta a punta

`GFS actual (Open-Meteo) → tensor 17×13 → models/vigia.onnx → campos de 70×35 a 3 km → señal por lugar, mapa y aviso`

1. **Entrada.** `app.js` pide el GFS con el mismo contrato que `gfs_forecast.py`: `/v1/forecast`, `models=gfs_global`, grilla de 0.25° (lat −7.25 a −11.25, lon −79 a −76; 221 puntos en lotes de 50), viento en m/s, horas en GMT, sin parámetro de elevación. Convierte rapidez y dirección a `U = −w·sen(dir)`, `V = −w·cos(dir)` y la temperatura a kelvin. Pide además la lluvia, que **no** entra al modelo. Antes de pedirlo lee `models/vigia.json` para saber qué horas necesita el modelo (`offsets`) y ajusta `past_hours` y `forecast_hours`: desde la medianoche de hoy (Lima) menos las horas previas de la ventana (y una más) hasta el final de mañana más sus horas siguientes, para que cada hora mostrada tenga reales todas las horas de su ventana.
2. **Modelo.** Si existe `models/vigia.json`, carga `models/vigia.onnx` con ONNX Runtime Web, comprueba que su huella SHA-256 sea la que escribió el notebook y ejecuta, para cada hora t, la ventana de horas del GFS que trae `offsets` en `models/vigia.json`, en ese orden: con el ensamble v4, `[t−2, t−1, t, t+1, t+2]` (las horas t+1 y t+2 salen del mismo pronóstico descargado). La entrada es `x` de forma `(n, K, 17, 13, 4)`, con K = número de offsets, y `hora` = hora UTC de t. Si una hora de la ventana no está en la descarga (o le falta alguna variable), se repite la hora t, igual que en el notebook. Si `vigia.json` no trae `offsets`, la ventana es `[t−2, t−1, t]` (modelos anteriores). Es el mismo módulo que generó el `submission.csv`.
3. **Salida.** Cada lugar toma el valor de su celda de ~3 km (la del centro más cercano). El mapa pinta solo la cobertura de la grilla WRF.

Si `models/vigia.json` no existe o algo falla, la app queda en **«Base»** (GFS interpolado, sin IA) y lo dice en la cabecera. No hay ningún interruptor manual para decir «Modelo a 3 km».

El modelo se carga **en paralelo**: la lista y el mapa aparecen con la base (rotulada «Base · GFS interpolado mientras carga el modelo») y, cuando el modelo está listo y su salida es válida, todo se recalcula con él sin perder el lugar elegido. Con el modelo publicado ahora (ensamble de Kaggle de 12 redes, `offsets` `[−2, −1, 0, 1, 2]`, pesos `5b7a5123`, el mismo del envío con LB público 0.49371) el cálculo de las ~53 h tarda unos 23 s en Chromium sin GPU con 1 hilo (arnés de pruebas, 9/12/2026); mientras tanto la cabecera dice «Base · calculando el modelo de 3 km: k de n h». Lo único que se espera antes de pedir el GFS es `vigia.json` (es pequeño), porque dice cuántas horas antes y después hay que descargar.

## Cómo leer el mapa

- **Día del mapa** (Hoy / Mañana) vale para las cuatro capas, y la **hora** se elige dentro de ese día (hora de Lima). Cambiar de capa no cambia ni el día ni la hora. La leyenda muestra siempre el día, la hora, la fuente y el modo («lectura suavizada» o «celda»).
- El **resumen de la izquierda** (Alta / Media / Baja y la lista) siempre cuenta hoy **y** mañana: no cambia con el día del mapa.
- **Horas húmedas** cuenta, celda por celda, las horas con humedad ≥ 90 % del día elegido. No es la regla completa. Si a ese día le falta alguna hora, la celda queda vacía (nunca «0 h»).
- **GFS base · ~27 km** con «Ver celdas» muestra el GFS tal como llega; sin «Ver celdas», interpolado a 3 km. **Modelo · ~3 km** muestra las celdas de la salida del modelo. La escala de colores es la misma para las tres.
- En la ficha, **«En el mapa ahora»** es lo que pinta la capa visible en ese punto (misma cuenta que el mosaico). **«Por celda»** es el valor de la celda que contiene el punto en cada fuente; la fila marcada «en el mapa» es la fuente visible.
- Cerrar la ficha no borra la selección ni mueve la cámara: el lugar sigue marcado y se vuelve a abrir tocándolo.
- Cada mosaico de datos lleva en su dirección la versión de la capa que pinta (`vigia://versión/z/x/y`): al arrastrar rápido la hora, ningún mosaico sale con los datos de otra hora. Mientras llegan los de la última elección, la leyenda dice «Actualizando la capa…».
- Con «reducir movimiento» activado en el sistema, las transiciones de cámara son instantáneas.

## Estados que distingue la cabecera

| Texto | Significa |
|---|---|
| Modelo a 3 km · nombre · pesos `xxxxxxxx` | El modelo cargó, la huella coincide y dio salidas válidas. |
| Base | GFS interpolado. El modelo no está publicado o falló (se dice cuál). |
| Última descarga disponible (hora) | Open-Meteo no respondió y se usa la copia guardada en el navegador. |
| Sin datos | No hay pronóstico utilizable. No se muestra ningún aviso. |
| Datos de prueba «…» | Fixture de `?prueba=`. No es un pronóstico. |

## Caché

La grilla completa cuenta como ~221 llamadas en Open-Meteo (límite gratuito: ~600 por minuto, 5 000 por hora). La app guarda la descarga en el navegador y la reutiliza 60 minutos (`cacheMinutos`). Ante un 429 avisa y reintenta sola un minuto después.

## Pruebas

Modos por URL (`/app/?prueba=…`). Todos quedan rotulados en la cabecera y los avisos llevan la marca «DATOS DE PRUEBA».

| Modo | Qué simula | Resultado esperado |
|---|---|---|
| `red` | Una red con la arquitectura del starter (ventana `[t−2, t−1, t]`) y pesos al azar | Rótulo «Red de PRUEBA (pesos al azar)» y el tiempo de inferencia de las 52 h (1,3–1,6 s en la PC de pruebas). Sus mapas no significan nada |
| `geo` | Autoprueba del mapa con el modelo de prueba: campo lineal y asimétrico por todo el camino (entrada → modelo → salida → mosaico) y coherencia ficha/capa en 32 combinaciones | «Autoprueba del mapa: 48 de 48 pasan» (incluye la ventana con horas futuras); detalle en `console.table` y en `window.VIGIA_AUTOPRUEBA` |
| `modelo` | Un modelo ONNX mínimo que solo interpola | Estado «Modelo de PRUEBA»; `VIGIA_PRUEBAS.difModeloBase()` da ~0 en las 4 variables |
| `paridad` | Repite `models/paridad.json` (entrada sintética del notebook, con la forma `forma_x` que trae el archivo) | «Paridad con el notebook: PASA» |
| `humedo` | Tiempo húmedo y templado, más hacia el norte | Señales alta, media y baja |
| `faltantes` | Faltan horas de humedad de mañana | «Sin datos» en todos; sin aviso |
| `sin-lluvia` | La lluvia no llegó | Señal calculada; horas de día «Sin dato de lluvia» |
| `antiguo` | Copia de hace 5 días | «Sin pronóstico» |
| `fuera` | Añade Lima a la lista | «Fuera de cobertura», sin serie |
| `caida` | Open-Meteo no responde y no hay copia | «Sin datos» |
| `sin-red` | Open-Meteo no responde y hay copia | «Última descarga disponible» |
| `sin-webgl` | Navegador sin WebGL | Mensaje en el mapa; lista, ficha y aviso siguen |

En la consola, `VIGIA_PRUEBAS` expone las funciones puras (`uv`, `pos`, `celda`, `bilineal`, `valorEn`, `rasterDatos`, `tensorEntrada`, `evaluarDia`, `dentro`, `aLima`, `aUnix`, `salidaValida`, `pedidosGFS`), `estado()`, `tiempos()` (milisegundos hasta cada hito de la carga: `gfs`, `campos`, `lista`, `capa`, `mapa`, `modelo`), `georreferencia()` y `coherencia()` (con un lugar elegido).

Con el modelo real publicado, `coherencia()` repite la comparación ficha/capa con sus salidas; `?prueba=geo` siempre usa el modelo de prueba, porque solo una interpolación permite saber de antemano el valor exacto de cada celda.

## Lo que la app dice y lo que no

- Dice «condiciones meteorológicas favorables para la rancha». No dice que la parcela tenga rancha, ni da probabilidad de brote.
- No indica productos, dosis ni aplicar.
- Un dato que falta nunca se vuelve «seco» ni «señal baja»: el día queda «Sin datos» y no hay aviso.
- Regla tipo Hutton (6 h o más con humedad ≥ 90 % y mínima ≥ 10 °C; dos días seguidos = señal alta). Se calibró en Gran Bretaña y **no está validada en Áncash**; los umbrales están en `config.js`.
- Los valores son estimaciones por celda de ~3 km, no por parcela. Las coordenadas de los pueblos son aproximadas.
- El relieve del mapa 3D es solo visual: no es el DEM del modelo ni información nueva.

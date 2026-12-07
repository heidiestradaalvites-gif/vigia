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

1. **Entrada.** `app.js` pide el GFS con el mismo contrato que `gfs_forecast.py`: `/v1/forecast`, `models=gfs_global`, grilla de 0.25° (lat −7.25 a −11.25, lon −79 a −76; 221 puntos en lotes de 50), viento en m/s, horas en GMT, sin parámetro de elevación. Convierte rapidez y dirección a `U = −w·sen(dir)`, `V = −w·cos(dir)` y la temperatura a kelvin. Pide además la lluvia, que **no** entra al modelo.
2. **Modelo.** Si existe `models/vigia.json`, carga `models/vigia.onnx` con ONNX Runtime Web, comprueba que su huella SHA-256 sea la que escribió el notebook y ejecuta las ventanas `[t−2, t−1, t]` de todas las horas. Es el mismo módulo que generó el `submission.csv`.
3. **Salida.** Cada lugar toma el valor de su celda de ~3 km (la del centro más cercano). El mapa pinta solo la cobertura de la grilla WRF.

Si `models/vigia.json` no existe o algo falla, la app queda en **«Base»** (GFS interpolado, sin IA) y lo dice en la cabecera. No hay ningún interruptor manual para decir «Modelo a 3 km».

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
| `modelo` | Un modelo ONNX mínimo que solo interpola | Estado «Modelo de PRUEBA»; `VIGIA_PRUEBAS.difModeloBase()` da ~0 en las 4 variables |
| `paridad` | Repite `models/paridad.json` (entrada sintética del notebook) | «Paridad con el notebook: PASA» |
| `humedo` | Tiempo húmedo y templado, más hacia el norte | Señales alta, media y baja |
| `faltantes` | Faltan horas de humedad de mañana | «Sin datos» en todos; sin aviso |
| `sin-lluvia` | La lluvia no llegó | Señal calculada; horas de día «Sin dato de lluvia» |
| `antiguo` | Copia de hace 5 días | «Sin pronóstico» |
| `fuera` | Añade Lima a la lista | «Fuera de cobertura», sin serie |
| `caida` | Open-Meteo no responde y no hay copia | «Sin datos» |
| `sin-red` | Open-Meteo no responde y hay copia | «Última descarga disponible» |
| `sin-webgl` | Navegador sin WebGL | Mensaje en el mapa; lista, ficha y aviso siguen |

En la consola, `VIGIA_PRUEBAS` expone las funciones puras (`uv`, `pos`, `celda`, `bilineal`, `valorEn`, `evaluarDia`, `dentro`, `aLima`, `aUnix`, `salidaValida`, `pedidosGFS`) y `estado()`.

## Lo que la app dice y lo que no

- Dice «condiciones meteorológicas favorables para la rancha». No dice que la parcela tenga rancha, ni da probabilidad de brote.
- No indica productos, dosis ni aplicar.
- Un dato que falta nunca se vuelve «seco» ni «señal baja»: el día queda «Sin datos» y no hay aviso.
- Regla tipo Hutton (6 h o más con humedad ≥ 90 % y mínima ≥ 10 °C; dos días seguidos = señal alta). Se calibró en Gran Bretaña y **no está validada en Áncash**; los umbrales están en `config.js`.
- Los valores son estimaciones por celda de ~3 km, no por parcela. Las coordenadas de los pueblos son aproximadas.
- El relieve del mapa 3D es solo visual: no es el DEM del modelo ni información nueva.

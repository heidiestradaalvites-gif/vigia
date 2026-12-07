# Vigía · aviso de rancha de la papa a 3 km (Áncash)

Producto del equipo **Los Migajeros de Tokens** para la Hackathon IA PUCP 2026.

Vigía es una app web para el **técnico de campo** de un programa de papa. Cada mañana le dice en qué lugares el tiempo favorece la rancha (tizón tardío) hoy y mañana, a qué hora conviene aplicar y le deja listo un mensaje para enviar al agricultor.

**Estado: el modelo de Kaggle todavía no está conectado.** Mientras tanto, el paso de 27 km a 3 km es una interpolación del GFS y la app lo avisa en la cabecera ("Modo base"). Las bases exigen que ese paso lo haga el mismo modelo con el que el equipo compite.

## Cómo correrla

En Windows, sin instalar nada (desde la carpeta que contiene `servir.ps1`):

```powershell
powershell -ExecutionPolicy Bypass -File servir.ps1
```

Luego abrir http://localhost:8765. Con Python: `python -m http.server 8765` dentro de `app/`.

Necesita internet (Open-Meteo, MapLibre GL, el mapa base de OpenStreetMap y los mosaicos de relieve) y un navegador con WebGL.

## Qué muestra

- **Lista de lugares** ordenada por riesgo (alto, medio, bajo), con las horas de humedad alta y la mejor hora para aplicar.
- **Mapa** con cuatro capas: horas de humedad alta (rancha), temperatura, humedad y viento. Al tocar cualquier punto del mapa se calcula el aviso para ese punto.
- **Vista 2D y 3D**: el botón 3D levanta el terreno y deja la capa de datos tendida sobre las montañas, para leer el pronóstico valle por valle. Al elegir un lugar en 3D, el mapa se acerca a su valle. Se gira con clic derecho y arrastre (o con dos dedos en el teléfono).
- **Altitud** de cada lugar o punto elegido, como dato informativo.
- **Detalle del lugar**: veredicto, resumen de hoy y mañana, pronóstico de 48 horas (humedad y temperatura, con tabla de datos), ventana de aplicación hora por hora y el mensaje para el agricultor (WhatsApp o copiar).

## Archivos

| Archivo | Qué tiene |
|---|---|
| `index.html` | Estructura y estilos |
| `config.js` | Zona, grilla, umbrales de la regla, lugares y enlaces. Todo lo ajustable está aquí |
| `app.js` | Descarga del GFS, paso a 3 km, regla de rancha, ventana de aplicación, mapa y gráficos |

## Dónde se conecta el modelo

En `app.js`, el objeto `MODELO`:

- `MODELO.afinar(h)` recibe la hora `h` y devuelve las grillas finas de `t` (°C), `rh` (%), `u` y `v` (m/s). Hoy interpola. Ahí va la inferencia del modelo, que usa las horas `h−2`, `h−1` y `h` del GFS. El modelo oficial entrega la temperatura en kelvin: hay que restar 273.15.
- Al terminar, poner `MODELO.conectado = true` y cambiar `MODELO.nombre`. La cabecera deja de mostrar "Modo base".

## Qué es provisional

1. **El modelo**: GFS interpolado en lugar del modelo entrenado.
2. **Zona y grilla** (`zona`, `pasoGFS`, `pasoFino`): hay que igualarlas a las de la data oficial (GFS 17×13, WRF 70×35, `static.npz`).
3. **Coordenadas de los lugares**: son aproximadas.
4. **Regla de rancha**: tipo criterio Hutton (dos días seguidos con mínima ≥ 10 °C y 6 o más horas de humedad ≥ 90 %). Se calibró en Gran Bretaña y **no está validada en los Andes**. Con este umbral, las noches frías de altura dan casi siempre riesgo bajo; antes de usarla en campo hay que calibrarla con CIP o INIA.
5. **Lluvia**: viene directo del GFS (27 km), no pasa por el modelo.
6. **Servicios externos**: la API gratuita de Open-Meteo es solo para uso no comercial, y los mosaicos de OpenStreetMap no admiten mucho tráfico. Para vender el producto hay que contratar ambos.
7. **Relieve del mapa**: viene de Terrain Tiles (datos abiertos alojados en AWS) y solo sirve para dibujar el terreno; no entra al modelo. En 3D la altura se exagera 1.6 veces (`relieveExageracion` en `config.js`) para que los valles se distingan. La altitud mostrada viene de la API de elevación de Open-Meteo.

## Límites que la app respeta

- No nombra productos ni dosis: eso lo indica el técnico.
- Es un aviso referencial, no una alerta oficial; enlaza a los avisos del SENAMHI.
- No guarda datos personales.

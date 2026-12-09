// Configuración de la app. Todo lo que el equipo puede cambiar sin tocar app.js está aquí.
window.CONFIG = {
  nombre: "Vigía",
  // "a 3 km" solo se podrá decir cuando el modelo esté conectado y verificado
  lema: "Tiempo favorable para la rancha de la papa · Áncash",

  // ENTRADA · contrato de app/gfs_forecast.py de la plantilla oficial (leído el 7 dic 2026):
  // misma API, misma variante del GFS, misma grilla 17×13 de 0.25°, viento en m/s, horas en GMT,
  // lotes de 50 puntos y SIN parámetro de elevación (el script oficial no lo envía).
  // La API gratuita es solo para uso no comercial; para vender hace falta su plan de pago.
  api: "https://api.open-meteo.com/v1/forecast",
  gfsModelo: "gfs_global",
  gfs: { latNorte: -7.25, latSur: -11.25, lonOeste: -79.0, lonEste: -76.0, paso: 0.25, lote: 50 },
  zonaHoraria: "America/Lima",   // solo para mostrar; los datos se piden y procesan en UTC
  esperaMaxima: 30,              // segundos antes de dar por caída la descarga
  cacheMinutos: 60,              // la descarga (221 puntos) se reutiliza este tiempo, como pide la plantilla

  // SALIDA · grilla WRF oficial de 70×35 celdas de 3 km (fila 0 = sur, columna 0 = oeste).
  // Estos límites son los publicados en la pestaña Data de Kaggle, redondeados a 0.01°. Cuando el
  // modelo está publicado, las coordenadas exactas de static.npz llegan en models/vigia.json y
  // reemplazan a estas.
  wrf: { latSur: -10.26, latNorte: -8.40, lonOeste: -78.03, lonEste: -77.10, filas: 70, columnas: 35 },

  // MODELO · los mismos pesos del envío de Kaggle (ensamble de 12 redes), exportados a ONNX por train/exportar_modelo_app.py.
  // Se ejecutan en el navegador con ONNX Runtime Web. Si models/vigia.json no existe, la app queda en «Base».
  modelo: {
    meta: "../models/vigia.json",
    motor: "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/"
  },

  // Mapa base: OpenStreetMap, atenuado a grises para que no compita con los datos.
  // Para uso comercial o con mucho tráfico hay que contratar un proveedor de mosaicos.
  mosaico: "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
  mosaicoCredito: "&copy; OpenStreetMap",

  // Relieve para la vista 3D y el sombreado: Terrain Tiles (datos abiertos alojados en AWS).
  // Solo se usa para dibujar el terreno; no entra al modelo.
  relieve: "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png",
  relieveCredito: "Relieve: Mapzen Terrain Tiles",
  relieveExageracion: 1.6,   // cuánto se exagera la altura en 3D (1 = real)
  // Altitud de cada lugar (Open-Meteo, modelo de elevación de 90 m). Es solo informativa y no entra al modelo.
  apiAltitud: "https://api.open-meteo.com/v1/elevation",

  // Regla de rancha, tipo criterio Hutton: un día "cumple" si su temperatura mínima llega al
  // umbral y tiene suficientes horas de humedad alta. Dos días seguidos = riesgo alto.
  // SIN VALIDAR EN LOS ANDES: el criterio se calibró en Gran Bretaña. Ajustar con CIP / INIA.
  rancha: { humedadUmbral: 90, horasMinimas: 6, temperaturaMinima: 10},

  // Ventana de aplicación, por hora. Rangos tomados de guías de pulverización; la lluvia viene
  // directo del GFS (no pasa por el modelo). La app no indica productos ni dosis.
  aplicacion: {
    horaInicio: 6, horaFin: 18,        // solo de día
    vientoMaximo: 15, vientoMinimo: 3, // km/h
    lluviaUmbral: 0.2, lluviaHoras: 3, // mm en esa hora o en las siguientes
    temperaturaMaxima: 30, humedadMinima: 50,
    horasSeguidas: 2                   // una ventana útil dura al menos esto
  },

  avisosOficiales: "https://www.gob.pe/9323-consultar-los-avisos-meteorologicos-mas-recientes-en-peru",

  // Lugares de ejemplo: capitales de distrito con COORDENADAS APROXIMADAS.
  // En el uso real se reemplazan por las parcelas o comunidades que atiende el técnico.
  lugares: [
    { nombre: "Carhuaz",            zona: "Carhuaz",              lat: -9.2816, lon: -77.6458 },
    { nombre: "Marcará",            zona: "Carhuaz",              lat: -9.3222, lon: -77.6033 },
    { nombre: "Yungay",             zona: "Yungay",               lat: -9.1389, lon: -77.7447 },
    { nombre: "Mancos",             zona: "Yungay",               lat: -9.1908, lon: -77.7128 },
    { nombre: "Caraz",              zona: "Huaylas",              lat: -9.0478, lon: -77.8097 },
    { nombre: "Huaraz",             zona: "Huaraz",               lat: -9.5278, lon: -77.5278 },
    { nombre: "Recuay",             zona: "Recuay",               lat: -9.7225, lon: -77.4553 },
    { nombre: "Chacas",             zona: "Asunción",             lat: -9.1617, lon: -77.3664 },
    { nombre: "San Luis",           zona: "C. F. Fitzcarrald",    lat: -9.0942, lon: -77.3292 },
    { nombre: "Huari",              zona: "Huari",                lat: -9.3475, lon: -77.1708 },
    { nombre: "Chavín de Huántar",  zona: "Huari",                lat: -9.5880, lon: -77.1770 },
    { nombre: "Pomabamba",          zona: "Pomabamba",            lat: -8.8211, lon: -77.4603 },
    { nombre: "Piscobamba",         zona: "Mariscal Luzuriaga",   lat: -8.8647, lon: -77.3581 },
    { nombre: "Sihuas",             zona: "Sihuas",               lat: -8.5544, lon: -77.6306 }
  ]
};

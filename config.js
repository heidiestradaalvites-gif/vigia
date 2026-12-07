// Configuración de la app. Todo lo que el equipo puede cambiar sin tocar app.js está aquí.
window.CONFIG = {
  nombre: "Vigía",
  lema: "Aviso de rancha de la papa a 3 km · Áncash",

  // Zona de trabajo. PROVISIONAL: ajustar al dominio exacto de la data oficial
  // (static.npz de Kaggle: GFS 17×13 de entrada, WRF 70×35 de salida).
  zona: { latMin: -10.25, latMax: -8.5, lonMin: -78.25, lonMax: -76.75 },
  pasoGFS: 0.25,   // grilla gruesa, ~27 km
  pasoFino: 0.03,  // grilla fina, ~3 km

  // Entrada del producto: pronóstico GFS vía Open-Meteo (lo exigen las bases).
  // La API gratuita es solo para uso no comercial; para vender hace falta su plan de pago.
  api: "https://api.open-meteo.com/v1/gfs",
  zonaHoraria: "America/Lima",

  // Mapa base: OpenStreetMap, atenuado a grises para que no compita con los datos.
  // Para uso comercial o con mucho tráfico hay que contratar un proveedor de mosaicos.
  mosaico: "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
  mosaicoCredito: "&copy; OpenStreetMap",

  // Relieve para la vista 3D y el sombreado: Terrain Tiles (datos abiertos alojados en AWS).
  // Solo se usa para dibujar el terreno; no entra al modelo.
  relieve: "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png",
  relieveCredito: "Relieve: Mapzen Terrain Tiles",
  relieveExageracion: 1.6,   // cuánto se exagera la altura en 3D (1 = real)
  // Altitud de cada lugar (Open-Meteo, modelo de elevación de 90 m). Es solo informativa.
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

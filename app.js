/* Vigía · base del producto · Hackathon IA PUCP 2026
   Flujo: GFS (Open-Meteo, ~27 km) -> MODELO (3 km) -> riesgo de rancha y ventana de aplicación por lugar.
   El modelo de Kaggle todavía NO está conectado: ver el objeto MODELO. */
(function () {
  "use strict";
  const C = window.CONFIG;
  const $ = (id) => document.getElementById(id);
  const DIAS = ["dom", "lun", "mar", "mié", "jue", "vie", "sáb"];
  const DIAS_L = ["Domingo", "Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado"];
  const MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"];
  const NIVEL = { alto: "Alto", medio: "Medio", bajo: "Bajo" };
  const ORDEN = { alto: 0, medio: 1, bajo: 2 };

  // ---------- Grillas ----------
  const rango = (a, b, paso) => Array.from({ length: Math.round((b - a) / paso) + 1 }, (_, i) => +(a + i * paso).toFixed(4));
  const latsG = rango(C.zona.latMin, C.zona.latMax, C.pasoGFS), lonsG = rango(C.zona.lonMin, C.zona.lonMax, C.pasoGFS);
  const latsF = rango(C.zona.latMin, C.zona.latMax, C.pasoFino), lonsF = rango(C.zona.lonMin, C.zona.lonMax, C.pasoFino);

  function bilineal(g, lats, lons, paso, lat, lon) {
    const y = (lat - lats[0]) / paso, x = (lon - lons[0]) / paso;
    const j = Math.min(Math.max(Math.floor(y), 0), lats.length - 2), i = Math.min(Math.max(Math.floor(x), 0), lons.length - 2);
    const fy = Math.min(Math.max(y - j, 0), 1), fx = Math.min(Math.max(x - i, 0), 1);
    return g[j][i] * (1 - fx) * (1 - fy) + g[j][i + 1] * fx * (1 - fy) + g[j + 1][i] * (1 - fx) * fy + g[j + 1][i + 1] * fx * fy;
  }
  const enGruesa = (g, lat, lon) => bilineal(g, latsG, lonsG, C.pasoGFS, lat, lon);
  const enFina = (g, lat, lon) => bilineal(g, latsF, lonsF, C.pasoFino, lat, lon);

  // ---------- Estado ----------
  let D = null;          // datos GFS: { horas, g: { t, rh, u, v, pp } } con g[var][h][j][i] en la grilla gruesa
  let fino = [];         // fino[h] = { t, rh, u, v, w } en la grilla fina (salida del modelo)
  let T = null;          // tiempo: { hoy, man, idx: {hoy, man}, rangoH, ahora }
  let lugares = [];
  const E = { sel: null, capa: "hh", dia: "hoy", hora: 0, vista: "2d" };

  // ---------- 1. Entrada: GFS de Open-Meteo ----------
  function bajarGFS() {
    const la = [], lo = [];
    latsG.forEach((lat) => lonsG.forEach((lon) => { la.push(lat); lo.push(lon); }));
    const url = `${C.api}?latitude=${la.join(",")}&longitude=${lo.join(",")}` +
      "&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,precipitation" +
      `&wind_speed_unit=ms&timezone=${encodeURIComponent(C.zonaHoraria)}&past_days=1&forecast_days=2`;
    return fetch(url).then((r) => {
      if (!r.ok) throw new Error("Open-Meteo respondió " + r.status);
      return r.json();
    }).then((res) => {
      if (!Array.isArray(res)) res = [res];
      if (res.length !== la.length) throw new Error(`Open-Meteo devolvió ${res.length} puntos; se pidieron ${la.length}`);
      const horas = res[0].hourly.time, nx = lonsG.length, g = { t: [], rh: [], u: [], v: [], pp: [] };
      horas.forEach((_, h) => {
        Object.keys(g).forEach((k) => g[k].push(latsG.map(() => new Array(nx))));
        res.forEach((p, n) => {
          const j = Math.floor(n / nx), i = n % nx, hr = p.hourly;
          const w = hr.wind_speed_10m[h], dir = hr.wind_direction_10m[h] * Math.PI / 180;
          g.t[h][j][i] = hr.temperature_2m[h];
          g.rh[h][j][i] = hr.relative_humidity_2m[h];
          g.u[h][j][i] = -w * Math.sin(dir);
          g.v[h][j][i] = -w * Math.cos(dir);
          g.pp[h][j][i] = hr.precipitation[h] || 0;
        });
      });
      return { horas, g };
    });
  }

  // ---------- 2. MODELO: aquí se conecta el modelo de Kaggle ----------
  // afinar(h) devuelve, para la hora h, las cuatro variables en la grilla fina:
  //   { t (°C), rh (%), u (m/s), v (m/s) }, cada una como matriz [lat][lon] de sur a norte.
  // HOY: interpolación bilineal del GFS, solo para que la app corra de punta a punta.
  // PENDIENTE: reemplazar por la inferencia del modelo entrenado, con las mismas entradas que en
  // el notebook (GFS de las horas h-2, h-1 y h; el modelo oficial entrega T en kelvin: restar 273.15).
  // Al conectarlo: conectado = true y un nombre que diga qué modelo es.
  const MODELO = {
    conectado: false,
    nombre: "GFS interpolado",
    afinar(h) {
      const o = {};
      ["t", "rh", "u", "v"].forEach((k) => {
        o[k] = latsF.map((lat) => lonsF.map((lon) => enGruesa(D.g[k][h], lat, lon)));
      });
      return o;
    }
  };

  // ---------- 3. Tiempo ----------
  function fechaLima() {
    const p = {};
    new Intl.DateTimeFormat("en-CA", { timeZone: C.zonaHoraria, year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", hour12: false })
      .formatToParts(new Date()).forEach((x) => { p[x.type] = x.value; });
    return { dia: `${p.year}-${p.month}-${p.day}`, hora: p.hour === "24" ? "00" : p.hour };
  }
  const aFecha = (iso) => new Date(+iso.slice(0, 4), +iso.slice(5, 7) - 1, +iso.slice(8, 10));
  const diaCorto = (iso) => { const d = aFecha(iso); return `${DIAS[d.getDay()]} ${d.getDate()}`; };
  const diaLargo = (iso) => { const d = aFecha(iso); return `${DIAS_L[d.getDay()]} ${d.getDate()} de ${MESES[d.getMonth()]}`; };
  const hh = (h) => D.horas[h].slice(11, 16);
  const horaDelDia = (h) => +D.horas[h].slice(11, 13);

  function prepararTiempo() {
    const fechas = [...new Set(D.horas.map((x) => x.slice(0, 10)))], lima = fechaLima();
    let i = fechas.indexOf(lima.dia);
    if (i < 0 || i > fechas.length - 2) i = Math.max(0, fechas.length - 2);
    const deDia = (f) => D.horas.map((x, h) => (x.slice(0, 10) === f ? h : -1)).filter((h) => h >= 0);
    const idx = { hoy: deDia(fechas[i]), man: deDia(fechas[i + 1]) };
    const rangoH = idx.hoy.concat(idx.man);
    let ahora = D.horas.indexOf(`${lima.dia}T${lima.hora}:00`);
    if (ahora < rangoH[0] || ahora > rangoH[rangoH.length - 1]) ahora = rangoH[0];
    T = { hoy: fechas[i], man: fechas[i + 1], idx, rangoH, ahora };
    E.hora = ahora;
  }

  // ---------- 4. Reglas: rancha y ventana de aplicación ----------
  function evaluarDia(serie, idx) {
    const R = C.rancha;
    let horas = 0, tMin = Infinity;
    idx.forEach((h) => { if (serie[h].rh >= R.humedadUmbral) horas++; if (serie[h].t < tMin) tMin = serie[h].t; });
    return { horas, tMin, cumple: horas >= R.horasMinimas && tMin >= R.temperaturaMinima };
  }
  function estadoHora(serie, h) {
    const A = C.aplicacion, x = serie[h], hd = horaDelDia(h);
    if (hd < A.horaInicio || hd >= A.horaFin) return ["noche", "De noche"];
    for (let k = h; k < Math.min(h + A.lluviaHoras, serie.length); k++) if (serie[k].pp >= A.lluviaUmbral) return ["rojo", "Lluvia prevista"];
    if (x.w > A.vientoMaximo) return ["rojo", "Mucho viento"];
    if (x.t >= A.temperaturaMaxima || x.rh <= A.humedadMinima) return ["ambar", "Calor o aire seco"];
    if (x.w < A.vientoMinimo) return ["ambar", "Viento muy bajo"];
    return ["verde", "Buenas condiciones"];
  }
  function calcularLugar(l) {
    const serie = D.horas.map((_, h) => {
      const f = fino[h];
      return { t: enFina(f.t, l.lat, l.lon), rh: enFina(f.rh, l.lat, l.lon), w: enFina(f.w, l.lat, l.lon), pp: enGruesa(D.g.pp[h], l.lat, l.lon) };
    });
    const hoy = evaluarDia(serie, T.idx.hoy), man = evaluarDia(serie, T.idx.man);
    const riesgo = hoy.cumple && man.cumple ? "alto" : hoy.cumple || man.cumple ? "medio" : "bajo";
    const estados = serie.map((_, h) => estadoHora(serie, h));
    let mejor = null;
    for (let h = T.ahora; h <= T.rangoH[T.rangoH.length - 1] && !mejor; h++) {
      if (estados[h][0] !== "verde") continue;
      let fin = h;
      while (fin + 1 < estados.length && estados[fin + 1][0] === "verde" && D.horas[fin + 1].slice(0, 10) === D.horas[h].slice(0, 10)) fin++;
      if (fin - h + 1 >= C.aplicacion.horasSeguidas) mejor = { ini: h, fin };
      h = fin;
    }
    return Object.assign({}, l, { serie, hoy, man, riesgo, estados, mejor });
  }
  const cuandoEs = (h) => (D.horas[h].slice(0, 10) === T.hoy ? "hoy" : "mañana");
  const textoVentana = (m) => `${cuandoEs(m.ini)} (${diaCorto(D.horas[m.ini])}), de ${hh(m.ini)} a ${String(horaDelDia(m.fin) + 1).padStart(2, "0")}:00`;

  function explicacion(l) {
    const R = C.rancha;
    if (l.riesgo === "alto") return `Hoy y mañana se juntan las condiciones: muchas horas de humedad alta y noches sobre ${R.temperaturaMinima} °C.`;
    if (l.riesgo === "medio") return `${l.hoy.cumple ? "Hoy" : "Mañana"} se dan las condiciones, pero no dos días seguidos. Conviene vigilar el cultivo.`;
    const motivo = Math.max(l.hoy.horas, l.man.horas) < R.horasMinimas ? "pocas horas de humedad alta" : `noches por debajo de ${R.temperaturaMinima} °C`;
    return `No se dan las condiciones hoy ni mañana: ${motivo}.`;
  }
  function mensaje(l) {
    const linea = { alto: "ALTAS hoy y mañana", medio: `MEDIAS (${l.hoy.cumple ? "hoy" : "mañana"})`, bajo: "BAJAS hoy y mañana" }[l.riesgo];
    const partes = [
      `Aviso para ${l.nombre} · ${diaCorto(T.hoy)} de ${MESES[aFecha(T.hoy).getMonth()]}`,
      `Condiciones de rancha: ${linea}.`,
      `Horas de humedad alta: ${l.hoy.horas} hoy y ${l.man.horas} mañana.`,
      l.riesgo === "bajo" ? "Siga revisando su chacra como siempre." : "Revise su chacra y consulte a su técnico.",
      l.mejor ? `Si le indican aplicar, la mejor hora es ${textoVentana(l.mejor)}: poco viento y sin lluvia prevista.`
              : "Hoy y mañana no se ve una buena hora para aplicar (lluvia o viento).",
      "Use solo lo que le indique su técnico y siga la etiqueta del producto.",
      "Aviso referencial. No reemplaza a su técnico ni a los avisos del SENAMHI."
    ];
    return partes.join("\n");
  }

  // ---------- 5. Iconos de estado (icono + texto, nunca solo color) ----------
  function icono(n, s) {
    s = s || 14;
    const cuerpo = {
      alto: '<path d="M8 1.8 14.8 14H1.2Z" fill="#dc3c3d" stroke="#dc3c3d" stroke-width="1.4" stroke-linejoin="round"/><path d="M8 6.2v3.6" stroke="#fff" stroke-width="1.6" stroke-linecap="round"/><circle cx="8" cy="12" r=".95" fill="#fff"/>',
      medio: '<path d="M8 .9 15.1 8 8 15.1.9 8Z" fill="#fbb315"/><path d="M8 4.6v4.2" stroke="#0b0b0b" stroke-width="1.6" stroke-linecap="round"/><circle cx="8" cy="11.2" r=".95" fill="#0b0b0b"/>',
      bajo: '<circle cx="8" cy="8" r="7.2" fill="#0aac23"/><path d="M4.7 8.3 7 10.5l4.3-4.8" stroke="#fff" stroke-width="1.7" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
    }[n];
    return `<svg width="${s}" height="${s}" viewBox="0 0 16 16" aria-hidden="true">${cuerpo}</svg>`;
  }
  const etiqueta = (n) => `<span class="nivel ${n}">${icono(n)}${NIVEL[n]}</span>`;

  // ---------- 6. Lateral ----------
  function pintarLateral() {
    $("fecha").textContent = diaLargo(T.hoy);
    $("subfecha").textContent = `${lugares.length} lugares · pronóstico hasta mañana ${diaCorto(T.man)}`;
    const cuenta = { alto: 0, medio: 0, bajo: 0 };
    lugares.forEach((l) => cuenta[l.riesgo]++);
    $("fichas").innerHTML = ["alto", "medio", "bajo"].map((n) =>
      `<div class="ficha"><div class="valor">${cuenta[n]}</div><div class="nombre">${icono(n, 13)}${NIVEL[n]}</div></div>`).join("");
    const orden = lugares.slice().sort((a, b) => ORDEN[a.riesgo] - ORDEN[b.riesgo] || (b.hoy.horas + b.man.horas) - (a.hoy.horas + a.man.horas));
    $("lista").innerHTML = orden.map((l) => {
      const i = lugares.indexOf(l), sel = E.sel === l;
      return `<li><button class="fila" data-i="${i}" aria-current="${sel}">
        <div class="arriba"><span class="lugar">${l.nombre}<small>${l.zona}</small></span>${etiqueta(l.riesgo)}</div>
        <div class="abajo">Humedad alta: ${l.hoy.horas} h hoy · ${l.man.horas} h mañana</div>
        <div class="abajo">${l.mejor ? "Mejor hora para aplicar: " + textoVentana(l.mejor) : "Sin buena hora para aplicar"}</div>
      </button></li>`;
    }).join("");
  }
  $("lista").addEventListener("click", (e) => {
    const b = e.target.closest(".fila");
    if (b) elegir(lugares[+b.dataset.i], true);
  });

  // ---------- 7. Mapa ----------
  const RAMPAS = {
    azul: ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
    naranja: ["#fde8d9", "#fbc9a8", "#f8a676", "#f47230", "#d55a1c", "#aa4512", "#7a300b"],
    violeta: ["#ebe7fb", "#cfc6f5", "#ada0ee", "#8a77e8", "#6a4ce2", "#5136b8", "#39258a"]
  };
  Object.keys(RAMPAS).forEach((k) => { RAMPAS[k] = RAMPAS[k].map((x) => [1, 3, 5].map((i) => parseInt(x.slice(i, i + 2), 16))); });
  function color(rampa, f) {
    const p = RAMPAS[rampa], x = Math.min(Math.max(f, 0), 1) * (p.length - 1), k = Math.min(Math.floor(x), p.length - 2), r = x - k;
    return [0, 1, 2].map((c) => Math.round(p[k][c] + (p[k + 1][c] - p[k][c]) * r));
  }
  const CAPAS = [
    { id: "hh", nombre: "Rancha", rampa: "azul" },
    { id: "t", nombre: "Temp.", rampa: "naranja", titulo: "Temperatura (°C)" },
    { id: "rh", nombre: "Humedad", rampa: "azul", titulo: "Humedad relativa (%)" },
    { id: "w", nombre: "Viento", rampa: "violeta", titulo: "Viento (km/h)" }
  ];

  // Motor: MapLibre GL. El mismo mapa sirve en 2D y en 3D; en 3D el terreno se levanta con un
  // modelo de elevación y la capa de datos queda tendida sobre las montañas, valle por valle.
  const Z = C.zona, m2 = C.pasoFino / 2;
  const limites = [[Z.lonMin, Z.latMin], [Z.lonMax, Z.latMax]];
  // La capa de datos se sirve como mosaicos generados aquí mismo a partir de la grilla fina
  // (protocolo propio "vigia://"). Así el motor la tiende sobre el terreno también en 3D.
  const LADO = 128, LUT = {};
  Object.keys(RAMPAS).forEach((k) => { LUT[k] = Array.from({ length: 256 }, (_, i) => color(k, i / 255)); });
  let capaActual = null, version = 0;      // capaActual = { g, d, rampa }
  function mosaicoDatos(z, x, y) {
    const cv = document.createElement("canvas"); cv.width = cv.height = LADO;
    const ctx = cv.getContext("2d");
    if (capaActual) {
      const img = ctx.createImageData(LADO, LADO), n = 2 ** z, { g, d, rampa } = capaActual, lut = LUT[rampa], ancho = (d[1] - d[0]) || 1;
      for (let py = 0; py < LADO; py++) {
        const lat = Math.atan(Math.sinh(Math.PI * (1 - 2 * (y + (py + 0.5) / LADO) / n))) * 180 / Math.PI;
        if (lat < Z.latMin - m2 || lat > Z.latMax + m2) continue;
        for (let px = 0; px < LADO; px++) {
          const lon = (x + (px + 0.5) / LADO) / n * 360 - 180;
          if (lon < Z.lonMin - m2 || lon > Z.lonMax + m2) continue;
          const f = Math.min(Math.max((enFina(g, lat, lon) - d[0]) / ancho, 0), 1), rgb = lut[Math.round(f * 255)], o = (py * LADO + px) * 4;
          img.data[o] = rgb[0]; img.data[o + 1] = rgb[1]; img.data[o + 2] = rgb[2];
          img.data[o + 3] = Math.round(70 + 150 * f);     // lo cercano a cero se desvanece
        }
      }
      ctx.putImageData(img, 0, 0);
    }
    return new Promise((ok) => cv.toBlob(ok, "image/png")).then((b) => b.arrayBuffer());
  }
  const margen = () => (window.innerWidth < 760 ? { top: 96, bottom: 24, left: 16, right: 16 } : { top: 28, bottom: 28, left: 28, right: 28 });
  let mapa = null, mapaListo = new Promise(() => {}), puntoLibre = null;
  try {
    maplibregl.addProtocol("vigia", (p) => { const [z, x, y] = p.url.split("/").slice(-3).map(Number); return mosaicoDatos(z, x, y).then((data) => ({ data })); });
    const dem = { type: "raster-dem", tiles: [C.relieve], tileSize: 256, encoding: "terrarium", maxzoom: 12 };
    mapa = new maplibregl.Map({
      container: "mapa", attributionControl: false, maxPitch: 75, minZoom: 6, maxZoom: 13,
      bounds: limites, fitBoundsOptions: { padding: margen() },
      style: {
        version: 8,
        sources: {
          base: { type: "raster", tiles: ["a", "b", "c"].map((s) => C.mosaico.replace("{s}", s)), tileSize: 256, maxzoom: 19, attribution: C.mosaicoCredito },
          relieve: Object.assign({ attribution: C.relieveCredito }, dem),   // levanta el terreno en 3D
          sombra: dem,                                                       // sombreado de laderas
          datos: { type: "raster", tiles: ["vigia://0/{z}/{x}/{y}"], tileSize: 256, minzoom: 5, maxzoom: 10, bounds: [Z.lonMin - m2, Z.latMin - m2, Z.lonMax + m2, Z.latMax + m2] },
          zona: { type: "geojson", data: { type: "Feature", geometry: { type: "LineString", coordinates: [[Z.lonMin, Z.latMin], [Z.lonMax, Z.latMin], [Z.lonMax, Z.latMax], [Z.lonMin, Z.latMax], [Z.lonMin, Z.latMin]] } } }
        },
        layers: [
          { id: "fondo", type: "background", paint: { "background-color": "#eceae6" } },
          { id: "base", type: "raster", source: "base", paint: { "raster-saturation": -1, "raster-contrast": -0.12, "raster-brightness-min": 0.1 } },
          { id: "datos", type: "raster", source: "datos", paint: { "raster-opacity": 0.85, "raster-fade-duration": 0 } },
          { id: "sombra", type: "hillshade", source: "sombra", paint: { "hillshade-exaggeration": 0.24, "hillshade-shadow-color": "#3a3a3a", "hillshade-highlight-color": "#ffffff", "hillshade-accent-color": "#5a5a5a" } },
          { id: "zona", type: "line", source: "zona", paint: { "line-color": "#191919", "line-opacity": 0.35, "line-width": 1 } }
        ]
      }
    });
    mapa.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), "bottom-right");
    mapa.addControl(new maplibregl.AttributionControl({ compact: true }), "bottom-right");
    mapaListo = new Promise((ok) => mapa.on("load", ok));
    mapa.on("zoom", () => $("mapa").classList.toggle("con-nombres", mapa.getZoom() >= 9.3));   // de cerca, los nombres quedan fijos
    mapa.on("load", () => { try { mapa.setSky({ "sky-color": "#dfe7ef", "horizon-color": "#f3f1ec", "fog-color": "#f3f1ec", "sky-horizon-blend": 0.6, "horizon-fog-blend": 0.6, "fog-ground-blend": 0.3 }); } catch (e) { /* versiones sin cielo */ } });
  } catch (err) {
    mapa = null;
    $("mapa").innerHTML = '<div class="sin-mapa">Este navegador no puede dibujar el mapa (necesita WebGL).<br>La lista y los avisos funcionan igual.</div>';
  }
  const dominios = {}, horasHumedas = {};

  // Vista 2D / 3D
  function ponerVista(v) {
    if (!mapa || v === E.vista) return;
    E.vista = v;
    [...$("vista").children].forEach((b) => b.setAttribute("aria-pressed", b.dataset.vista === v));
    $("app").classList.toggle("en-3d", v === "3d");
    mapaListo.then(() => {                    // si el mapa aún carga, el cambio espera a que esté listo
      if (E.vista !== v) return;
      mapa.setPaintProperty("sombra", "hillshade-exaggeration", v === "3d" ? 0.42 : 0.24);   // en 3D, laderas más marcadas
      if (v === "3d") {
        mapa.setTerrain({ source: "relieve", exaggeration: C.relieveExageracion });
        const s = E.sel;
        mapa.easeTo(Object.assign({ pitch: 58, bearing: -22, duration: 1100 }, s ? { center: [s.lon, s.lat], zoom: Math.max(mapa.getZoom(), 9.6) } : { zoom: mapa.getZoom() + 0.45 }));
      } else {
        mapa.easeTo({ pitch: 0, bearing: 0, duration: 800 });
        mapa.once("moveend", () => { if (E.vista === "2d") mapa.setTerrain(null); });
      }
    });
  }
  $("vista").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) ponerVista(b.dataset.vista); });
  $("pista").textContent = window.matchMedia("(pointer: coarse)").matches ? "Gira e inclina con dos dedos." : "Gira con clic derecho y arrastre.";

  function prepararMapa() {
    const todo = (k) => { let a = Infinity, b = -Infinity; T.rangoH.forEach((h) => fino[h][k].forEach((f) => f.forEach((x) => { if (x < a) a = x; if (x > b) b = x; }))); return [a, b]; };
    const t = todo("t"), w = todo("w");
    dominios.t = [Math.floor(t[0]), Math.ceil(t[1])];
    dominios.w = [0, Math.max(10, Math.ceil(w[1] / 5) * 5)];
    dominios.rh = [0, 100]; dominios.hh = [0, 24];
    ["hoy", "man"].forEach((d) => {
      horasHumedas[d] = latsF.map((_, j) => lonsF.map((__, i) => T.idx[d].reduce((n, h) => n + (fino[h].rh[j][i] >= C.rancha.humedadUmbral ? 1 : 0), 0)));
    });
    if (mapa) lugares.forEach((l) => {
      const b = document.createElement("button");
      b.className = "pin " + l.riesgo; b.type = "button";
      b.setAttribute("aria-label", `${l.nombre}: riesgo ${NIVEL[l.riesgo].toLowerCase()}`);
      b.innerHTML = `<span><b>${l.nombre}</b><i> · riesgo ${NIVEL[l.riesgo].toLowerCase()}</i></span>`;
      b.addEventListener("click", (e) => { e.stopPropagation(); elegir(l, false); });
      l.pin = b;
      new maplibregl.Marker({ element: b }).setLngLat([l.lon, l.lat]).addTo(mapa);
    });
    $("capas").innerHTML = CAPAS.map((c) => `<button data-capa="${c.id}" aria-pressed="${c.id === E.capa}">${c.nombre}</button>`).join("");
  }
  $("capas").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    E.capa = b.dataset.capa;
    [...$("capas").children].forEach((x) => x.setAttribute("aria-pressed", x === b));
    pintarSubControl(); pintarCapa();
  });
  function pintarSubControl() {
    const s = $("sub-control");
    if (E.capa === "hh") {
      s.innerHTML = `<div class="segmento" role="group" aria-label="Día">
        <button data-dia="hoy" aria-pressed="${E.dia === "hoy"}">Hoy · ${diaCorto(T.hoy)}</button>
        <button data-dia="man" aria-pressed="${E.dia === "man"}">Mañana · ${diaCorto(T.man)}</button></div>`;
    } else {
      s.innerHTML = `<div class="linea"><span>Hora</span><b id="txt-hora"></b></div>
        <input type="range" id="rango-hora" min="${T.rangoH[0]}" max="${T.rangoH[T.rangoH.length - 1]}" value="${E.hora}" aria-label="Hora del pronóstico">`;
      $("txt-hora").textContent = `${diaCorto(D.horas[E.hora])}, ${hh(E.hora)}`;
    }
  }
  $("sub-control").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-dia]"); if (!b) return;
    E.dia = b.dataset.dia; pintarSubControl(); pintarCapa();
  });
  $("sub-control").addEventListener("input", (e) => {
    if (e.target.id !== "rango-hora") return;
    E.hora = +e.target.value; $("txt-hora").textContent = `${diaCorto(D.horas[E.hora])}, ${hh(E.hora)}`; pintarCapa();
  });
  function pintarCapa() {
    const c = CAPAS.find((x) => x.id === E.capa), g = c.id === "hh" ? horasHumedas[E.dia] : fino[E.hora][c.id], d = dominios[c.id];
    capaActual = { g, d, rampa: c.rampa };
    const v = ++version;
    mapaListo.then(() => { if (v === version) mapa.getSource("datos").setTiles([`vigia://${v}/{z}/{x}/{y}`]); });
    $("ley-titulo").textContent = c.id === "hh" ? `Horas con humedad ≥ ${C.rancha.humedadUmbral} % · ${E.dia === "hoy" ? "hoy" : "mañana"}` : c.titulo;
    $("ley-min").textContent = d[0]; $("ley-max").textContent = d[1];
    const b = $("ley-barra"), bx = b.getContext("2d");
    bx.clearRect(0, 0, b.width, b.height);
    for (let x = 0; x < b.width; x++) { bx.fillStyle = `rgb(${color(c.rampa, x / (b.width - 1)).join(",")})`; bx.fillRect(x, 0, 1, b.height); }
  }
  if (mapa) mapa.on("click", (e) => {
    const p = e.lngLat, t = e.originalEvent && e.originalEvent.target;
    if (t && t.closest && t.closest(".pin")) return;
    if (!D || p.lat < Z.latMin || p.lat > Z.latMax || p.lng < Z.lonMin || p.lng > Z.lonMax) return;
    const l = calcularLugar({ nombre: "Punto elegido", zona: `${p.lat.toFixed(3)}, ${p.lng.toFixed(3)}`, lat: p.lat, lon: p.lng, libre: true });
    elegir(l, false);
    pedirAltitud([l]).then(ponerSubtitulo);
  });

  // Altitud de los lugares: dato informativo (valle o ladera), no entra en la regla
  function pedirAltitud(lista) {
    if (!C.apiAltitud || !lista.length) return Promise.resolve();
    return fetch(`${C.apiAltitud}?latitude=${lista.map((l) => l.lat.toFixed(4)).join(",")}&longitude=${lista.map((l) => l.lon.toFixed(4)).join(",")}`)
      .then((r) => (r.ok ? r.json() : null))
      .then((j) => { if (j && Array.isArray(j.elevation)) lista.forEach((l, i) => { if (Number.isFinite(j.elevation[i])) l.alt = Math.round(j.elevation[i]); }); })
      .catch(() => {});
  }
  const miles = (n) => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, " ");
  const subtitulo = (l) => [l.zona, l.alt != null ? `${miles(l.alt)} m de altitud` : "", l.libre ? "" : "coordenadas aproximadas"].filter(Boolean).join(" · ");
  const ponerSubtitulo = () => { if (E.sel && $("det-sub")) $("det-sub").textContent = subtitulo(E.sel); };

  // ---------- 8. Selección y detalle ----------
  function elegir(l, centrar) {
    lugares.forEach((x) => { if (x.pin) x.pin.classList.toggle("sel", x === l); });
    E.sel = l;
    if (puntoLibre) { puntoLibre.remove(); puntoLibre = null; }
    if (l && mapa) {
      if (l.libre) {
        const b = document.createElement("div"); b.className = "pin libre sel";
        puntoLibre = new maplibregl.Marker({ element: b }).setLngLat([l.lon, l.lat]).addTo(mapa);
      }
      if (centrar) {
        if (E.vista === "3d") mapa.flyTo({ center: [l.lon, l.lat], zoom: Math.max(mapa.getZoom(), 10), duration: 1400 });   // acerca al valle
        else if (!mapa.getBounds().contains([l.lon, l.lat])) mapa.easeTo({ center: [l.lon, l.lat] });
      }
    }
    $("app").classList.toggle("con-detalle", !!l);
    pintarLateral(); pintarDetalle();
  }

  function pintarDetalle() {
    const el = $("detalle"), l = E.sel;
    if (!l) {
      el.innerHTML = `<div class="vacio">
        <svg width="44" height="44" viewBox="0 0 44 44" fill="none" stroke="#c2c2c2" stroke-width="1.6" aria-hidden="true"><path d="M22 39s12-10.6 12-20a12 12 0 1 0-24 0c0 9.4 12 20 12 20Z"/><circle cx="22" cy="19" r="4.2"/></svg>
        <b>Elige un lugar</b>Selecciónalo en la lista o toca cualquier punto del mapa para ver el riesgo de rancha, la mejor hora para aplicar y el aviso listo para enviar.</div>`;
      return;
    }
    const R = C.rancha;
    const dia = (t, f, d) => `<div class="dia"><div class="t">${t} · ${diaCorto(f)}</div>
      <div class="v">${d.horas} h <small>de humedad alta</small></div>
      <div class="c">Mínima ${d.tMin.toFixed(1)} °C · ${d.cumple ? "cumple la regla" : "no cumple"}</div></div>`;
    const tira = (t, idx) => `<div class="et">${t}</div><div class="celdas">${idx.map((h) =>
      `<i class="${l.estados[h][0]}${h === T.ahora ? " ahora" : ""}" title="${hh(h)} · ${l.estados[h][1]}"></i>`).join("")}</div>`;
    const filas = T.rangoH.map((h) => { const x = l.serie[h]; return `<tr><td>${diaCorto(D.horas[h])}, ${hh(h)}</td><td>${x.t.toFixed(1)}</td><td>${x.rh.toFixed(0)}</td><td>${x.w.toFixed(0)}</td><td>${x.pp.toFixed(1)}</td><td>${l.estados[h][1]}</td></tr>`; }).join("");
    const txt = mensaje(l);
    el.innerHTML = `
      <div class="cab"><div><h2>${l.nombre}</h2><p id="det-sub">${subtitulo(l)}</p></div><div class="hueco"></div>
        <button class="cerrar" id="cerrar" aria-label="Cerrar detalle"><svg width="14" height="14" viewBox="0 0 14 14" stroke="#191919" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><path d="M2 2l10 10M12 2 2 12"/></svg></button></div>

      <div class="seccion">
        <div class="veredicto ${l.riesgo}">${icono(l.riesgo, 22)}<div><b>Riesgo de rancha: ${NIVEL[l.riesgo].toLowerCase()}</b><p>${explicacion(l)}</p></div></div>
        <div class="dias">${dia("Hoy", T.hoy, l.hoy)}${dia("Mañana", T.man, l.man)}</div>
      </div>

      <div class="seccion">
        <p class="rotulo">Pronóstico de 48 horas</p>
        <div class="grafico" id="grafico">
          <h4>Humedad relativa <span>· % · sombreado: horas de humedad alta</span></h4><div id="g-rh"></div>
          <h4>Temperatura <span>· °C</span></h4><div id="g-t"></div>
          <div class="burbuja" id="burbuja"></div>
        </div>
        <details><summary>Ver datos por hora</summary><div class="tabla-caja"><table>
          <thead><tr><th>Hora</th><th>°C</th><th>%</th><th>km/h</th><th>mm</th><th>Para aplicar</th></tr></thead><tbody>${filas}</tbody></table></div></details>
      </div>

      <div class="seccion">
        <p class="rotulo">Ventana de aplicación</p>
        <div class="tira">${tira("Hoy", T.idx.hoy)}${tira("Mañana", T.idx.man)}
          <div></div><div class="marcas"><span>00</span><span>06</span><span>12</span><span>18</span></div></div>
        <div class="claves"><span><i style="background:var(--good)"></i>Buena</span><span><i style="background:var(--warn)"></i>Con cuidado</span><span><i style="background:var(--crit)"></i>No aplicar</span><span><i style="background:var(--night)"></i>De noche</span></div>
        <p class="mejor">${l.mejor ? `<b>Mejor hora:</b> ${textoVentana(l.mejor)}.` : "<b>Sin buena hora</b> para aplicar hoy ni mañana: lluvia o viento."}</p>
      </div>

      <div class="seccion">
        <p class="rotulo">Aviso para el agricultor</p>
        <textarea class="mensaje" id="mensaje" readonly aria-label="Texto del aviso">${txt}</textarea>
        <div class="acciones">
          <a class="boton principal" href="https://wa.me/?text=${encodeURIComponent(txt)}" target="_blank" rel="noopener">Enviar por WhatsApp</a>
          <button class="boton" id="copiar">Copiar texto</button>
        </div>
      </div>

      <div class="notas">
        <p>Regla de rancha tipo Hutton: un día cumple con ${R.horasMinimas} o más horas de humedad ≥ ${R.humedadUmbral} % y mínima ≥ ${R.temperaturaMinima} °C; dos días seguidos dan riesgo alto. No está validada en los Andes.</p>
        <p>La app no indica productos ni dosis. La lluvia viene directo del GFS (27 km). ${MODELO.conectado ? "" : "Mientras el modelo no esté conectado, los valores son GFS interpolado."}</p>
      </div>`;
    $("cerrar").onclick = () => elegir(null);
    $("copiar").onclick = function () {
      const fin = () => { this.textContent = "Copiado"; setTimeout(() => { this.textContent = "Copiar texto"; }, 1600); };
      if (navigator.clipboard) navigator.clipboard.writeText(txt).then(fin, () => { $("mensaje").select(); });
      else { $("mensaje").select(); document.execCommand("copy"); fin(); }
    };
    el.scrollTop = 0;
    pintarGraficos();
  }

  // ---------- 9. Gráficos (dos pequeños múltiplos, un eje cada uno) ----------
  function trazar(caja, o) {
    const W = Math.max(caja.clientWidth, 240), H = o.conDias ? 146 : 116, m = { l: 30, r: 12, t: 20, b: o.conDias ? 40 : 22 };
    const n = T.rangoH.length, pw = W - m.l - m.r, ph = H - m.t - m.b;
    const x = (i) => m.l + (i / (n - 1)) * pw, y = (v) => m.t + (1 - (v - o.dom[0]) / (o.dom[1] - o.dom[0])) * ph;
    const v = T.rangoH.map((h) => o.valor(h));
    let s = `<svg viewBox="0 0 ${W} ${H}" height="${H}" role="img" aria-label="${o.titulo}">`;
    if (o.umbral != null && o.bandas) {
      v.forEach((val, i) => { if (val >= o.umbral) s += `<rect x="${Math.max(x(i - 0.5), m.l)}" y="${m.t}" width="${Math.min(x(i + 0.5), m.l + pw) - Math.max(x(i - 0.5), m.l)}" height="${ph}" fill="${o.color}" opacity=".10"/>`; });
    }
    o.ticks.forEach((tk) => { s += `<line x1="${m.l}" x2="${m.l + pw}" y1="${y(tk)}" y2="${y(tk)}" stroke="#e7e7e7"/><text x="${m.l - 6}" y="${y(tk) + 3.5}" text-anchor="end">${tk}</text>`; });
    s += `<line x1="${m.l}" x2="${m.l + pw}" y1="${m.t + ph}" y2="${m.t + ph}" stroke="#c2c2c2"/>`;
    s += `<line x1="${x(24)}" x2="${x(24)}" y1="${m.t}" y2="${m.t + ph}" stroke="#c2c2c2"/>`;
    for (let i = 0; i < n; i += 6) s += `<text x="${x(i)}" y="${m.t + ph + 14}" text-anchor="${i === 0 ? "start" : "middle"}">${hh(T.rangoH[i]).slice(0, 2)}</text>`;
    if (o.conDias) {
      s += `<text x="${x(12)}" y="${H - 6}" text-anchor="middle" style="fill:#191919;font-weight:600">Hoy · ${diaCorto(T.hoy)}</text>`;
      s += `<text x="${x(36)}" y="${H - 6}" text-anchor="middle" style="fill:#191919;font-weight:600">Mañana · ${diaCorto(T.man)}</text>`;
    }
    if (o.umbral != null) s += `<line x1="${m.l}" x2="${m.l + pw}" y1="${y(o.umbral)}" y2="${y(o.umbral)}" stroke="#8c8c8c" stroke-dasharray="3 3"/>`;
    const ia = T.ahora - T.rangoH[0];
    s += `<line x1="${x(ia)}" x2="${x(ia)}" y1="${m.t - 4}" y2="${m.t + ph}" stroke="#191919" stroke-width="1"/>`;
    s += `<path d="${v.map((val, i) => (i ? "L" : "M") + x(i).toFixed(1) + " " + y(val).toFixed(1)).join(" ")}" fill="none" stroke="${o.color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
    // Rótulos al final y con halo blanco, para que nunca se pisen con la línea
    if (o.umbral != null) s += `<text class="halo" x="${m.l + pw}" y="${y(o.umbral) + (o.umbralAbajo ? 13 : -5)}" text-anchor="end">${o.umbralTexto}</text>`;
    if (o.rotuloAhora) s += `<text x="${x(ia) + (ia > n - 6 ? -4 : 4)}" y="${m.t - 7}" text-anchor="${ia > n - 6 ? "end" : "start"}" style="fill:#191919;font-weight:600">ahora</text>`;
    s += `<g class="cruz" style="display:none"><line y1="${m.t}" y2="${m.t + ph}" stroke="#666"/><circle r="4" fill="${o.color}" stroke="#fff" stroke-width="2"/></g>`;
    s += `<rect class="zona" x="${m.l}" y="0" width="${pw}" height="${H}" fill="transparent"/></svg>`;
    caja.innerHTML = s;
    return { x, y, v, m, pw, cruz: caja.querySelector(".cruz"), zona: caja.querySelector(".zona"), svg: caja.querySelector("svg") };
  }
  function pintarGraficos() {
    const l = E.sel; if (!l || !$("g-rh")) return;
    const tv = T.rangoH.map((h) => l.serie[h].t), a = Math.floor(Math.min(...tv, C.rancha.temperaturaMinima) / 5) * 5, b = Math.ceil(Math.max(...tv, C.rancha.temperaturaMinima) / 5) * 5;
    const tt = []; for (let k = a; k <= b; k += 5) tt.push(k);
    const G = [
      trazar($("g-rh"), { titulo: "Humedad relativa por hora", valor: (h) => l.serie[h].rh, dom: [0, 100], ticks: [0, 50, 100], color: "#257de0", umbral: C.rancha.humedadUmbral, umbralTexto: `umbral ${C.rancha.humedadUmbral} %`, bandas: true, rotuloAhora: true }),
      trazar($("g-t"), { titulo: "Temperatura por hora", valor: (h) => l.serie[h].t, dom: [a, b], ticks: tt, color: "#f47230", umbral: C.rancha.temperaturaMinima, umbralTexto: `mínima de la regla ${C.rancha.temperaturaMinima} °C`, conDias: true })
    ];
    const burbuja = $("burbuja"), caja = $("grafico");
    const mostrar = (e, g) => {
      const r = g.svg.getBoundingClientRect(), n = T.rangoH.length;
      const i = Math.min(Math.max(Math.round(((e.clientX - r.left) - g.m.l) / g.pw * (n - 1)), 0), n - 1), h = T.rangoH[i], x = l.serie[h];
      G.forEach((q) => { q.cruz.style.display = ""; q.cruz.querySelector("line").setAttribute("x1", q.x(i)); q.cruz.querySelector("line").setAttribute("x2", q.x(i)); const c = q.cruz.querySelector("circle"); c.setAttribute("cx", q.x(i)); c.setAttribute("cy", q.y(q.v[i])); });
      burbuja.innerHTML = `<b>${diaCorto(D.horas[h])}, ${hh(h)}</b><br>Humedad ${x.rh.toFixed(0)} % · ${x.t.toFixed(1)} °C<br><span>Viento ${x.w.toFixed(0)} km/h · lluvia ${x.pp.toFixed(1)} mm</span>`;
      burbuja.style.display = "block";
      const cr = caja.getBoundingClientRect(), bw = burbuja.offsetWidth, px = r.left - cr.left + g.x(i);
      burbuja.style.left = Math.min(Math.max(px - bw / 2, 0), cr.width - bw) + "px";
      burbuja.style.top = (g.svg.getBoundingClientRect().top - cr.top - burbuja.offsetHeight - 2) + "px";
    };
    const ocultar = () => { burbuja.style.display = "none"; G.forEach((q) => { q.cruz.style.display = "none"; }); };
    G.forEach((g) => { g.zona.addEventListener("pointermove", (e) => mostrar(e, g)); g.zona.addEventListener("pointerdown", (e) => mostrar(e, g)); g.zona.addEventListener("pointerleave", ocultar); });
  }
  let espera = null;
  window.addEventListener("resize", () => { clearTimeout(espera); espera = setTimeout(() => { if (mapa) mapa.resize(); pintarGraficos(); }, 150); });

  // ---------- 10. Arranque ----------
  $("marca-nombre").textContent = C.nombre; $("marca-lema").textContent = C.lema;
  document.title = `${C.nombre} · ${C.lema}`;
  $("enlace-oficial").href = C.avisosOficiales;
  pintarDetalle();

  bajarGFS().then((d) => {
    D = d; prepararTiempo();
    fino = D.horas.map((_, h) => { const o = MODELO.afinar(h); o.w = o.u.map((f, j) => f.map((u, i) => Math.hypot(u, o.v[j][i]) * 3.6)); return o; });
    lugares = C.lugares.map(calcularLugar);
    const e = $("estado");
    if (MODELO.conectado) { e.classList.add("ok"); $("estado-texto").textContent = `Modelo a 3 km: ${MODELO.nombre}`; }
    else $("estado-texto").innerHTML = 'Modo base<span class="largo"> · el modelo de Kaggle aún no está conectado</span>';
    pintarLateral(); prepararMapa(); pintarSubControl(); pintarCapa();
    pedirAltitud(lugares).then(ponerSubtitulo);
  }).catch((err) => {
    $("estado-texto").textContent = "Sin datos";
    $("fichas").insertAdjacentHTML("afterend", `<div class="error" style="margin:14px 0 0"><b>No se pudo leer el pronóstico.</b><br>${err.message}. Revisa la conexión y vuelve a cargar.</div>`);
  });
})();

/* Vigía · producto · Hackathon IA PUCP 2026
   Flujo único: GFS actual (Open-Meteo, contrato de app/gfs_forecast.py) -> modelo del equipo (ONNX con
   los mismos pesos del envío de Kaggle) -> campos de 3 km en la grilla WRF oficial -> señal y avisos.
   Si no hay modelo publicado en models/, la app queda en modo «Base» y lo dice: ver MODELO. */
(function () {
  "use strict";
  const C = window.CONFIG;
  const $ = (id) => document.getElementById(id);
  // Modo de prueba (?prueba=...): ver README. Vacío en el uso normal.
  const PRUEBA = new URLSearchParams(location.search).get("prueba") || "";
  const DIAS = ["dom", "lun", "mar", "mié", "jue", "vie", "sáb"];
  const DIAS_L = ["Domingo", "Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado"];
  const MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"];
  // "Señal" = qué tan favorable es el tiempo previsto para la rancha. No es un diagnóstico de la chacra.
  // nd = faltan datos; fuera = el lugar cae fuera de la zona. En esos dos casos la app NO emite aviso.
  const NIVEL = { alto: "Señal alta", medio: "Señal media", bajo: "Señal baja", nd: "Sin datos", fuera: "Fuera de cobertura" };
  const CORTO = { alto: "Alta", medio: "Media", bajo: "Baja" };
  const ORDEN = { alto: 0, medio: 1, bajo: 2, nd: 3, fuera: 4 };
  const sinAviso = (l) => l.riesgo === "nd" || l.riesgo === "fuera";
  const num = (x) => (typeof x === "number" && Number.isFinite(x) ? x : NaN);   // un dato ausente nunca se vuelve 0
  const f1 = (x) => (Number.isFinite(x) ? x.toFixed(1) : "s/d"), f0 = (x) => (Number.isFinite(x) ? x.toFixed(0) : "s/d");

  // ---------- Grillas ----------
  // Convención interna: matrices [fila][columna] con fila 0 = SUR y columna 0 = oeste, igual que la
  // salida WRF oficial. El GFS oficial va con fila 0 = norte: se voltea solo al armar el tensor.
  const lin = (a, b, n) => Array.from({ length: n }, (_, i) => +(a + (b - a) * i / (n - 1)).toFixed(5));
  const GF = C.gfs, WR = C.wrf;
  const latsG = lin(GF.latSur, GF.latNorte, Math.round((GF.latNorte - GF.latSur) / GF.paso) + 1);     // 17, de sur a norte
  const lonsG = lin(GF.lonOeste, GF.lonEste, Math.round((GF.lonEste - GF.lonOeste) / GF.paso) + 1);   // 13, de oeste a este
  // Grilla fina = centros de celda de la salida WRF (70×35). Mientras el modelo no traiga las
  // coordenadas exactas de static.npz se usan los límites publicados en Kaggle.
  let latsF = lin(WR.latSur, WR.latNorte, WR.filas), lonsF = lin(WR.lonOeste, WR.lonEste, WR.columnas), grillaExacta = false;
  // Cobertura útil: los centros de la grilla fina más media celda. Fuera de ahí no se pinta ni se avisa.
  let Z = null;
  function fijarCobertura() {
    const ml = (latsF[1] - latsF[0]) / 2, mo = (lonsF[1] - lonsF[0]) / 2;
    Z = { latMin: latsF[0] - ml, latMax: latsF[latsF.length - 1] + ml, lonMin: lonsF[0] - mo, lonMax: lonsF[lonsF.length - 1] + mo };
  }
  fijarCobertura();

  // Posición fraccionaria de x en un eje creciente (0 = primer centro, n-1 = el último). No extrapola.
  function pos(c, x) {
    const n = c.length;
    if (!(x > c[0])) return 0;
    if (x >= c[n - 1]) return n - 1;
    let k = Math.min(Math.max(Math.floor((x - c[0]) / (c[n - 1] - c[0]) * (n - 1)), 0), n - 2);
    while (x < c[k]) k--;
    while (x >= c[k + 1]) k++;
    return k + (x - c[k]) / (c[k + 1] - c[k]);
  }
  function bilineal(g, lats, lons, lat, lon) {
    const y = pos(lats, lat), x = pos(lons, lon);
    const j = Math.min(Math.floor(y), lats.length - 2), i = Math.min(Math.floor(x), lons.length - 2), fy = y - j, fx = x - i;
    return g[j][i] * (1 - fx) * (1 - fy) + g[j][i + 1] * fx * (1 - fy) + g[j + 1][i] * (1 - fx) * fy + g[j + 1][i + 1] * fx * fy;
  }
  const celda = (c, x) => Math.round(pos(c, x));                 // índice de la celda cuyo centro está más cerca
  const enGruesa = (g, lat, lon) => bilineal(g, latsG, lonsG, lat, lon);

  // ---------- Estado ----------
  let D = null;          // datos GFS: { horas, g: { t, rh, u, v, pp } } con g[var][h][j][i] en la grilla gruesa
  let fino = [];         // fino[h] = { t, rh, u, v, w } en la grilla fina (salida del modelo)
  let T = null;          // tiempo: { hoy, man, idx: {hoy, man}, rangoH, ahora }
  let lugares = [];
  const E = { sel: null, capa: "hh", dia: "hoy", hora: 0, vista: "2d", fuente: "base", celdas: false };

  // ---------- 1. Entrada: GFS de Open-Meteo ----------
  // Mismo contrato que app/gfs_forecast.py de la plantilla: /v1/forecast, models=gfs_global, grilla
  // 17×13 de 0.25° recorrida de norte a sur y de oeste a este, lotes de 50 puntos, viento en m/s,
  // horas en GMT y sin parámetro de elevación. Se pide además la lluvia, que NO entra al modelo.
  // Se procesa en UTC y se muestra en hora de Lima. Unidades al llegar: T °C, HR %, viento m/s, lluvia mm.
  // El viento llega como rapidez + dirección "desde donde sopla": u = -w·sen(dir), v = -w·cos(dir).
  const aUnix = (iso) => Date.parse(iso + ":00Z") / 1000;         // "2026-12-07T05:00" en GMT -> segundos unix
  const aLima = (unix) => {
    const p = {};
    new Intl.DateTimeFormat("en-CA", { timeZone: C.zonaHoraria, year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", hour12: false })
      .formatToParts(new Date(unix * 1000)).forEach((x) => { p[x.type] = x.value; });
    return `${p.year}-${p.month}-${p.day}T${p.hour === "24" ? "00" : p.hour}:00`;
  };
  // Rapidez (m/s) y dirección meteorológica (grados, DESDE donde sopla) -> componentes [u hacia el este, v hacia el norte]
  const uv = (w, dir) => (w === 0 ? [0, 0] : [-w * Math.sin(dir * Math.PI / 180), -w * Math.cos(dir * Math.PI / 180)]);
  // Horas pedidas: desde 3 h antes de la medianoche de hoy (Lima) hasta el final de mañana. Así cada
  // hora mostrada tiene sus dos horas previas reales para la ventana [t-2, t-1, t] del modelo.
  function pedidosGFS() {
    const hl = +fechaLima().hora, pasadas = hl + 3, futuras = 49 - hl, pts = [], lotes = [];
    for (let j = latsG.length - 1; j >= 0; j--) lonsG.forEach((lon, i) => pts.push({ lat: latsG[j], lon, j, i }));   // orden oficial
    for (let k = 0; k < pts.length; k += GF.lote) {
      const sub = pts.slice(k, k + GF.lote);
      lotes.push({ sub, url: `${C.api}?latitude=${sub.map((p) => p.lat).join(",")}&longitude=${sub.map((p) => p.lon).join(",")}` +
        "&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,precipitation" +
        `&models=${C.gfsModelo}&wind_speed_unit=ms&timezone=GMT&past_hours=${pasadas}&forecast_hours=${futuras}` });
    }
    return lotes;
  }
  // res = los 221 puntos ya normalizados: { pedido: {j, i}, latitude, longitude, desfase, hourly } con hourly.time en unix
  function leerGFS(res) {
    const n = latsG.length * lonsG.length, nx = lonsG.length;
    if (!Array.isArray(res) || res.length !== n) throw new Error(`Open-Meteo devolvió ${res && res.length} puntos; se pidieron ${n}`);
    const utc = res[0].hourly && res[0].hourly.time;
    if (!Array.isArray(utc) || !utc.length || !utc.every(Number.isFinite)) throw new Error("La respuesta no trae horas válidas");
    if (utc.some((t, h) => h && t - utc[h - 1] !== 3600)) throw new Error("Las horas recibidas no son consecutivas");
    const g = { t: [], rh: [], u: [], v: [], pp: [] };
    utc.forEach(() => Object.keys(g).forEach((k) => g[k].push(latsG.map(() => new Array(nx)))));
    res.forEach((p) => {
      const j = p.pedido.j, i = p.pedido.i, hr = p.hourly;
      if (p.desfase !== 0) throw new Error("Open-Meteo no respondió en UTC");
      // El punto devuelto debe ser el pedido (mismo orden); el GFS lo ajusta a su celda más cercana
      if (Math.abs(p.latitude - latsG[j]) > GF.paso || Math.abs(p.longitude - lonsG[i]) > GF.paso) throw new Error("Open-Meteo devolvió los puntos en otro orden");
      if (!hr || hr.time.length !== utc.length || hr.time[0] !== utc[0]) throw new Error("Los puntos no traen las mismas horas");
      utc.forEach((_, h) => {
        const viento = uv(num(hr.wind_speed_10m[h]), num(hr.wind_direction_10m[h]));
        g.t[h][j][i] = num(hr.temperature_2m[h]);
        g.rh[h][j][i] = num(hr.relative_humidity_2m[h]);
        g.u[h][j][i] = viento[0];
        g.v[h][j][i] = viento[1];
        g.pp[h][j][i] = num(hr.precipitation[h]);          // si falta, queda "sin dato", no "sin lluvia"
      });
    });
    // Hora completa = las 4 variables del modelo en los 221 puntos (el script oficial descarta las incompletas)
    const completa = utc.map((_, h) => ["t", "rh", "u", "v"].every((k) => g[k][h].every((f) => f.every(Number.isFinite))));
    return { utc, horas: utc.map(aLima), g, completa, descargado: Date.now() };
  }
  function bajarGFS() {
    const corte = new AbortController(), reloj = setTimeout(() => corte.abort(), C.esperaMaxima * 1000);
    return Promise.all(pedidosGFS().map((l) => fetch(PRUEBA === "caida" || PRUEBA === "sin-red" ? C.api + "-no-existe" : l.url, { signal: corte.signal }).then((r) => {
      if (r.status === 429) throw new Error("Open-Meteo limitó las consultas por ahora (429)");
      if (!r.ok) throw new Error("Open-Meteo respondió " + r.status);
      return r.json();
    }).then((js) => {
      js = Array.isArray(js) ? js : [js];
      if (js.length !== l.sub.length) throw new Error(`Open-Meteo devolvió ${js.length} puntos en un lote de ${l.sub.length}`);
      return js.map((p, k) => ({ pedido: { j: l.sub[k].j, i: l.sub[k].i }, latitude: p.latitude, longitude: p.longitude, desfase: p.utc_offset_seconds,
        hourly: Object.assign({}, p.hourly, { time: ((p.hourly && p.hourly.time) || []).map(aUnix) }) }));
    }))).then((partes) => [].concat(...partes)).catch((e) => {
      throw (e.name === "AbortError" ? new Error(`Open-Meteo no respondió en ${C.esperaMaxima} segundos`) : e);
    }).finally(() => clearTimeout(reloj));
  }
  // Caché en el navegador: la grilla completa cuenta como ~221 llamadas en Open-Meteo, así que no se
  // descarga en cada visita. Se guarda lo recibido tal cual (antes de convertir el viento).
  const CLAVE = "vigia-gfs-v2";
  let origenDatos = "vivo";      // "vivo" | "cache" (descarga reciente reutilizada) | "ultima" (falló la descarga)
  const leerCache = () => { try { const c = JSON.parse(localStorage.getItem(CLAVE)); return c && Array.isArray(c.res) && c.descargado ? c : null; } catch (e) { return null; } };
  const armar = (res, descargado) => Object.assign(leerGFS(alterarParaPrueba(JSON.parse(JSON.stringify(res)))), { descargado });
  const cubre = (d) => d.horas.includes(`${fechaLima().dia}T00:00`) && d.horas.includes(`${aLima(Date.now() / 1000 + 86400).slice(0, 10)}T23:00`);
  function obtenerGFS() {
    // Las fixtures de prueba alteran una copia de lo descargado, así que también reutilizan la caché
    // «sin-red» simula que la descarga falla habiendo una copia anterior; «caida», que falla sin copia.
    const c = PRUEBA === "caida" ? null : leerCache();
    if (c && PRUEBA !== "sin-red" && Date.now() - c.descargado < C.cacheMinutos * 60000) {
      try { const d = armar(c.res, c.descargado); if (cubre(d)) { origenDatos = "cache"; return Promise.resolve(d); } } catch (e) { /* copia dañada: se descarga de nuevo */ }
    }
    return bajarGFS().then((res) => {
      const d = armar(res, Date.now());
      origenDatos = "vivo";
      try { localStorage.setItem(CLAVE, JSON.stringify({ res, descargado: d.descargado })); } catch (e) { /* sin espacio: se sigue sin caché */ }
      return d;
    }).catch((e) => {
      // Si la descarga falla y hay una copia anterior, se muestra rotulada como «Última descarga disponible»
      if (c && (!PRUEBA || PRUEBA === "sin-red")) try { const d = armar(c.res, c.descargado); origenDatos = "ultima"; return d; } catch (x) { /* la copia tampoco sirve */ }
      throw e;
    });
  }

  // ---------- 2. MODELO: aquí se conecta el modelo de Kaggle ----------
  // El notebook train/submission_notebook.ipynb exporta a models/ el mismo modelo con el que se genera
  // el submission.csv: vigia.onnx (pesos + normalización + climatología, tal como los usa el CSV) y
  // vigia.json (huella SHA-256, nombres de entrada y salida, coordenadas de las grillas).
  //   entrada  x    float32 (n, 3, 17, 13, 4): horas [t-2, t-1, t] · fila 0 = norte · RH %, T K, U, V m/s
  //   entrada  hora int64   (n,): hora UTC de t
  //   salida   y    float32 (n, 70, 35, 4): fila 0 = sur · RH %, T K, U, V m/s
  // Aquí se ejecuta con ONNX Runtime Web. «conectado» solo pasa a true si el archivo existe, su huella
  // coincide con la del notebook y la sesión abre. Nada de esto se activa cambiando un booleano.
  const MODELO = { conectado: false, nombre: "sin conectar", version: "", meta: null, sesion: null, fallo: "", ms: null, huella: "", paridad: null };
  const cargarGuion = (url) => new Promise((ok, mal) => { const s = document.createElement("script"); s.src = url; s.onload = ok; s.onerror = () => mal(new Error("no se pudo cargar el motor ONNX")); document.head.appendChild(s); });
  const hex = (buf) => [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
  const creciente = (v, n) => Array.isArray(v) && v.length === n && v.every((x, i) => Number.isFinite(x) && (!i || x > v[i - 1]));
  async function cargarModelo() {
    let meta = null, bytes = null;
    if (PRUEBA === "modelo") {                    // modelo de PRUEBA armado en pruebas.js: interpola, no es el de Kaggle
      const f = window.VIGIA_FIXTURES.modeloDePrueba({ latsG, lonsG, latsF, lonsF, pos });
      meta = f.meta; bytes = f.bytes;
    } else {
      if (!C.modelo || !C.modelo.meta || ["antiguo", "faltantes", "sin-lluvia", "humedo", "fuera", "caida"].includes(PRUEBA)) return;   // las fixtures de datos no pasan por el modelo
      try {
        const r = await fetch(C.modelo.meta, { cache: "no-cache" });
        if (!r.ok) return;                         // no hay modelo publicado: modo base, sin error
        meta = await r.json();
      } catch (e) { return; }
    }
    try {
      const E1 = meta.entradas || {}, misma = (a, b) => a.length === b.length && a.every((x, i) => Math.abs(x - b[i]) < 1e-6);
      if (!E1.x || !E1.hora || !meta.salida) throw new Error("vigia.json no nombra las entradas y la salida");
      if (String(meta.forma_x) !== "3,17,13,4" || String(meta.forma_y) !== "70,35,4") throw new Error("el modelo no tiene las formas del contrato oficial");
      if (String(meta.variables) !== "RH,T,U,V") throw new Error("el orden de variables no es RH, T, U, V");
      if (!creciente(meta.wrf_lats, 70) || !creciente(meta.wrf_lons, 35)) throw new Error("coordenadas WRF inválidas (se esperan 70 latitudes de sur a norte y 35 longitudes de oeste a este)");
      // El GFS con el que se entrenó (static.npz, de norte a sur) debe ser la grilla que descarga la app
      if (!misma(meta.gfs_lats || [], latsG.slice().reverse()) || !misma(meta.gfs_lons || [], lonsG)) throw new Error("la grilla GFS del entrenamiento no coincide con la del pronóstico");
      if (!bytes) {
        const r = await fetch(new URL(meta.archivo, new URL(C.modelo.meta, location.href)), { cache: "no-cache" });
        if (!r.ok) throw new Error(`no se pudo leer ${meta.archivo}`);
        bytes = await r.arrayBuffer();
      }
      if (window.crypto && crypto.subtle) {
        MODELO.huella = hex(await crypto.subtle.digest("SHA-256", bytes));
        if (meta.sha256 && meta.sha256 !== MODELO.huella) throw new Error("los pesos no son los que exportó el notebook (la huella SHA-256 no coincide)");
      }
      if (!window.ort) await cargarGuion(C.modelo.motor + "ort.min.js");
      ort.env.wasm.wasmPaths = C.modelo.motor; ort.env.wasm.numThreads = 1;
      MODELO.sesion = await ort.InferenceSession.create(new Uint8Array(bytes), { executionProviders: ["wasm"] });
      latsF = meta.wrf_lats.slice(); lonsF = meta.wrf_lons.slice(); grillaExacta = !meta.prueba; fijarCobertura();
      MODELO.meta = meta; MODELO.nombre = meta.nombre || "modelo del equipo"; MODELO.version = (meta.sha256 || MODELO.huella).slice(0, 8);
      MODELO.conectado = true;
      if (PRUEBA === "paridad") await probarParidad();
    } catch (e) { MODELO.conectado = false; MODELO.fallo = e.message; }
  }
  // Arma el tensor de entrada para las horas completas y devuelve un campo por hora (NaN donde no hay salida).
  // Ventana [t-2, t-1, t]: si falta una hora previa se repite la hora t, igual que en el notebook.
  async function inferir() {
    const nLat = latsG.length, nLon = lonsG.length, P = nLat * nLon * 4, F = latsF.length, K = lonsF.length;
    const hs = D.utc.map((_, h) => h).filter((h) => D.completa[h]), n = hs.length, donde = new Map(D.utc.map((t, h) => [t, h]));
    const sal = D.utc.map(() => { const m = latsF.map(() => new Array(K).fill(NaN)); return { t: m, rh: m, u: m, v: m }; });
    if (!n) return sal;
    const x = new Float32Array(n * 3 * P), hora = new BigInt64Array(n);
    hs.forEach((h, k) => {
      hora[k] = BigInt(new Date(D.utc[h] * 1000).getUTCHours());
      [2, 1, 0].forEach((atras, q) => {
        const p = donde.get(D.utc[h] - atras * 3600), hk = p != null && D.completa[p] ? p : h;
        let o = (k * 3 + q) * P;
        for (let r = 0; r < nLat; r++) {
          const j = nLat - 1 - r;                  // el tensor va de norte a sur
          for (let i = 0; i < nLon; i++) { x[o++] = D.g.rh[hk][j][i]; x[o++] = D.g.t[hk][j][i] + 273.15; x[o++] = D.g.u[hk][j][i]; x[o++] = D.g.v[hk][j][i]; }
        }
      });
    });
    const m = MODELO.meta, t0 = performance.now();
    const res = await MODELO.sesion.run({ [m.entradas.x]: new ort.Tensor("float32", x, [n, 3, nLat, nLon, 4]), [m.entradas.hora]: new ort.Tensor("int64", hora, [n]) });
    MODELO.ms = Math.round(performance.now() - t0); MODELO.horas = n;
    const y = res[m.salida];
    if (!y || String(y.dims) !== String([n, F, K, 4])) throw new Error(`el modelo devolvió la forma ${y && y.dims}`);
    hs.forEach((h, k) => {
      const o = { rh: [], t: [], u: [], v: [] };
      let q = k * F * K * 4;
      for (let j = 0; j < F; j++) {
        const a = new Array(K), b = new Array(K), c = new Array(K), d = new Array(K);
        for (let i = 0; i < K; i++) { a[i] = y.data[q++]; b[i] = y.data[q++] - 273.15; c[i] = y.data[q++]; d[i] = y.data[q++]; }
        o.rh.push(a); o.t.push(b); o.u.push(c); o.v.push(d);
      }
      sal[h] = o;
    });
    return sal;
  }
  // Paridad (?prueba=paridad): la misma entrada de referencia que guardó el notebook debe dar aquí la
  // misma salida que dio PyTorch allá, dentro de la tolerancia. Es la prueba de «mismo modelo» en el navegador.
  async function probarParidad() {
    const m = MODELO.meta;
    try {
      const r = await fetch(new URL(m.paridad, new URL(C.modelo.meta, location.href)), { cache: "no-cache" });
      if (!r.ok) throw new Error("no se encontró el archivo de paridad");
      const f = await r.json(), n = f.hora.length;
      const res = await MODELO.sesion.run({ [m.entradas.x]: new ort.Tensor("float32", Float32Array.from(f.x), [n, 3, 17, 13, 4]), [m.entradas.hora]: new ort.Tensor("int64", BigInt64Array.from(f.hora.map(BigInt)), [n]) });
      const y = res[m.salida].data, dif = [0, 0, 0, 0];
      if (y.length !== f.y.length) throw new Error("la salida no tiene el tamaño de la referencia");
      for (let k = 0; k < y.length; k++) { const d = Math.abs(y[k] - f.y[k]); if (!(d <= dif[k % 4])) dif[k % 4] = d; }
      MODELO.paridad = { dif, tolerancia: f.tolerancia, pasa: dif.every((d) => d <= f.tolerancia), casos: n };
    } catch (e) { MODELO.paridad = { error: e.message, pasa: false }; }
  }
  // Base de comparación: el mismo GFS llevado a la grilla fina por interpolación bilineal (sin IA).
  function interpolar(h) {
    const o = {};
    ["t", "rh", "u", "v"].forEach((k) => { o[k] = latsF.map((lat) => lonsF.map((lon) => enGruesa(D.g[k][h], lat, lon))); });
    return o;
  }
  const conViento = (o) => { o.w = o.u.map((f, j) => f.map((u, i) => Math.hypot(u, o.v[j][i]) * 3.6)); return o; };   // km/h, del vector en el lugar
  // La salida del modelo solo se acepta si tiene la forma de la grilla fina y valores físicamente posibles.
  function salidaValida(o) {
    const LIM = { t: [-60, 60], rh: [0, 100.5], u: [-80, 80], v: [-80, 80] };
    return !!o && Object.keys(LIM).every((k) => Array.isArray(o[k]) && o[k].length === latsF.length &&
      o[k].every((f) => f && f.length === lonsF.length && f.every((x) => Number.isFinite(x) && x >= LIM[k][0] && x <= LIM[k][1])));
  }
  let base = [], modeloActivo = false, falloModelo = "";
  async function prepararCampos() {
    base = D.horas.map((_, h) => conViento(interpolar(h)));
    fino = base; modeloActivo = false; falloModelo = MODELO.fallo;
    if (!MODELO.conectado) return;
    try {
      const sal = await inferir();
      // Las horas con entrada completa deben traer una salida válida; las demás quedan «sin datos»
      const mala = sal.findIndex((o, h) => D.completa[h] && !salidaValida(o));
      if (mala >= 0) throw new Error(`salida inválida en la hora ${new Date(D.utc[mala] * 1000).toISOString().slice(0, 16)} UTC`);
      fino = sal.map(conViento); modeloActivo = true;
    } catch (e) { falloModelo = e.message; }      // se sigue en modo base y se dice por qué
  }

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
    const i = fechas.indexOf(lima.dia), ahora = D.horas.indexOf(`${lima.dia}T${lima.hora}:00`);
    // Si el pronóstico no cubre hoy y mañana (hora de Lima), no se rotula otro día como "hoy": se avisa.
    if (i < 0 || i > fechas.length - 2 || ahora < 0) throw new Error("El pronóstico recibido no cubre hoy y mañana (puede ser una copia antigua)");
    const deDia = (f) => D.horas.map((x, h) => (x.slice(0, 10) === f ? h : -1)).filter((h) => h >= 0);
    const idx = { hoy: deDia(fechas[i]), man: deDia(fechas[i + 1]) };
    T = { hoy: fechas[i], man: fechas[i + 1], idx, rangoH: idx.hoy.concat(idx.man), ahora };
    E.hora = ahora;
  }

  // ---------- 4. Reglas: rancha y ventana de aplicación ----------
  // Un día solo se clasifica si tiene sus 24 horas con temperatura y humedad válidas.
  function evaluarDia(serie, idx) {
    const R = C.rancha;
    let horas = 0, tMin = Infinity, validas = 0;
    idx.forEach((h) => {
      const x = serie[h];
      if (!Number.isFinite(x.t) || !Number.isFinite(x.rh)) return;
      validas++;
      if (x.rh >= R.humedadUmbral) horas++;
      if (x.t < tMin) tMin = x.t;
    });
    tMin = Math.round(tMin * 10) / 10;      // la regla juzga el mismo número que se muestra (un decimal)
    const completo = idx.length === 24 && validas === 24;
    return { horas, tMin, validas, completo, cumple: completo && horas >= R.horasMinimas && tMin >= R.temperaturaMinima };
  }
  // Condiciones de una hora para trabajos de campo. Devuelve [clase, motivo]; cada motivo va por separado.
  function estadoHora(serie, h) {
    const A = C.aplicacion, x = serie[h], hd = horaDelDia(h);
    if (hd < A.horaInicio || hd >= A.horaFin) return ["noche", "De noche"];
    if (!Number.isFinite(x.t) || !Number.isFinite(x.rh) || !Number.isFinite(x.w)) return ["nd", "Sin datos"];
    for (let k = h; k < h + A.lluviaHoras; k++) {
      if (k >= serie.length || !Number.isFinite(serie[k].pp)) return ["nd", "Sin dato de lluvia"];   // no se asume "seco"
      if (serie[k].pp >= A.lluviaUmbral) return ["rojo", "Lluvia prevista"];
    }
    if (x.w > A.vientoMaximo) return ["rojo", "Mucho viento"];
    if (x.t >= A.temperaturaMaxima) return ["ambar", "Calor"];
    if (x.rh <= A.humedadMinima) return ["ambar", "Aire seco"];
    if (x.w < A.vientoMinimo) return ["ambar", "Viento muy bajo"];
    return ["verde", "Favorable"];
  }
  const dentro = (lat, lon) => lat >= Z.latMin && lat <= Z.latMax && lon >= Z.lonMin && lon <= Z.lonMax;
  function calcularLugar(l) {
    // Fuera de la cobertura no se estira el valor del borde: no hay serie ni aviso.
    if (!dentro(l.lat, l.lon)) return Object.assign({}, l, { serie: null, riesgo: "fuera" });
    // El lugar toma el valor de SU celda de ~3 km (la del centro más cercano), sin interpolar dentro
    // de ella: es la misma celda que pinta el mapa con «Ver celdas». La lluvia sale del GFS grueso.
    const cj = celda(latsF, l.lat), ci = celda(lonsF, l.lon);
    const serie = D.horas.map((_, h) => {
      const f = fino[h];
      return { t: f.t[cj][ci], rh: f.rh[cj][ci], w: f.w[cj][ci], pp: enGruesa(D.g.pp[h], l.lat, l.lon) };
    });
    l = Object.assign({}, l, { cj, ci });
    const hoy = evaluarDia(serie, T.idx.hoy), man = evaluarDia(serie, T.idx.man);
    const riesgo = !hoy.completo || !man.completo ? "nd" : hoy.cumple && man.cumple ? "alto" : hoy.cumple || man.cumple ? "medio" : "bajo";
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
  const fuente = () => (modeloActivo ? `Modelo a 3 km (${MODELO.nombre}, pesos ${MODELO.version})` : "Base: GFS interpolado, sin el modelo");
  const horaMin = (ms) => new Intl.DateTimeFormat("es-PE", { timeZone: C.zonaHoraria, hour: "2-digit", minute: "2-digit", hour12: false }).format(new Date(ms));
  const horaDescarga = () => horaMin(D.descargado);

  // Por qué un día cumple o no la regla, con sus números
  function motivoDia(d) {
    const R = C.rancha, p = [];
    if (d.horas < R.horasMinimas) p.push(`${d.horas} h de humedad alta (la regla pide ${R.horasMinimas})`);
    if (d.tMin < R.temperaturaMinima) p.push(`mínima de ${f1(d.tMin)} °C (pide ${R.temperaturaMinima} °C)`);
    return p.join(" y ");
  }
  const cumpleDia = (d) => `${d.horas} h de humedad alta y mínima de ${f1(d.tMin)} °C`;
  function titulo(l) {
    if (l.riesgo === "fuera") return "Fuera de cobertura";
    if (l.riesgo === "nd") return "Sin datos suficientes";
    if (l.riesgo === "alto") return "Señal alta: tiempo favorable para la rancha hoy y mañana";
    if (l.riesgo === "medio") return `Señal media: tiempo favorable solo ${l.hoy.cumple ? "hoy" : "mañana"}`;
    return "Señal baja: tiempo poco favorable para la rancha";
  }
  function explicacion(l) {
    if (l.riesgo === "fuera") return "Este punto está fuera de la zona que cubre el pronóstico. No se emite aviso.";
    if (l.riesgo === "nd") return `Faltan horas del pronóstico (hoy ${l.hoy.validas} de 24, mañana ${l.man.validas} de 24). No se emite aviso.`;
    if (l.riesgo === "alto") return `Hoy: ${cumpleDia(l.hoy)}. Mañana: ${cumpleDia(l.man)}. Los dos días cumplen la regla.`;
    if (l.riesgo === "medio") {
      const si = l.hoy.cumple ? ["Hoy", l.hoy] : ["Mañana", l.man], no = l.hoy.cumple ? ["Mañana", l.man] : ["Hoy", l.hoy];
      return `${si[0]} cumple: ${cumpleDia(si[1])}. ${no[0]} no: ${motivoDia(no[1])}.`;
    }
    return `Hoy: ${motivoDia(l.hoy)}. Mañana: ${motivoDia(l.man)}.`;
  }
  // Texto para el agricultor: describe el tiempo previsto. No diagnostica la chacra ni indica aplicar.
  function mensaje(l) {
    const linea = { alto: "señal ALTA hoy y mañana", medio: `señal MEDIA (solo ${l.hoy.cumple ? "hoy" : "mañana"})`, bajo: "señal BAJA hoy y mañana" }[l.riesgo];
    return (PRUEBA ? ["[DATOS DE PRUEBA: esto no es un pronóstico. No enviar.]"] : []).concat([
      `Aviso referencial para ${l.nombre} · ${diaCorto(T.hoy)} de ${MESES[aFecha(T.hoy).getMonth()]}`,
      `Tiempo previsto para la rancha: ${linea}.`,
      `Horas de humedad alta (${C.rancha.humedadUmbral} % o más): ${l.hoy.horas} hoy y ${l.man.horas} mañana. Mínima prevista: ${f1(l.hoy.tMin)} °C hoy y ${f1(l.man.tMin)} °C mañana.`,
      "Esto describe el tiempo previsto, no el estado de su chacra. " + (l.riesgo === "bajo" ? "Siga con sus revisiones habituales." : "Conviene revisar el cultivo y consultar a su técnico."),
      l.mejor ? `Horas con poco viento y sin lluvia prevista: ${textoVentana(l.mejor)}.` : "Hoy y mañana no se ven horas de día con poco viento y sin lluvia.",
      `${modeloActivo ? "Estimación hecha con un modelo de inteligencia artificial" : "Estimación automática"} a partir del pronóstico GFS. No reemplaza a su técnico ni a los avisos del SENAMHI.`
    ]).join("\n");
  }

  // ---------- 5. Iconos de estado (icono + texto, nunca solo color) ----------
  function icono(n, s) {
    s = s || 14;
    const cuerpo = {
      alto: '<path d="M8 1.8 14.8 14H1.2Z" fill="#dc3c3d" stroke="#dc3c3d" stroke-width="1.4" stroke-linejoin="round"/><path d="M8 6.2v3.6" stroke="#fff" stroke-width="1.6" stroke-linecap="round"/><circle cx="8" cy="12" r=".95" fill="#fff"/>',
      medio: '<path d="M8 .9 15.1 8 8 15.1.9 8Z" fill="#fbb315"/><path d="M8 4.6v4.2" stroke="#0b0b0b" stroke-width="1.6" stroke-linecap="round"/><circle cx="8" cy="11.2" r=".95" fill="#0b0b0b"/>',
      bajo: '<circle cx="8" cy="8" r="7.2" fill="#0aac23"/><path d="M4.7 8.3 7 10.5l4.3-4.8" stroke="#fff" stroke-width="1.7" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
    }[n] || '<circle cx="8" cy="8" r="7.2" fill="#8c8c8c"/><path d="M4.6 8h6.8" stroke="#fff" stroke-width="1.8" stroke-linecap="round"/>';   // sin datos / fuera
    return `<svg width="${s}" height="${s}" viewBox="0 0 16 16" aria-hidden="true">${cuerpo}</svg>`;
  }
  const etiqueta = (n) => `<span class="nivel ${n}">${icono(n)}${NIVEL[n]}</span>`;

  // ---------- 6. Lateral ----------
  // Orden: categoría; dentro de la misma, más horas de humedad alta y luego noches menos frías.
  // El desempate no cambia la categoría de nadie.
  const horasTot = (l) => (l.serie ? l.hoy.horas + l.man.horas : -1);
  const minMax = (l) => (l.serie ? Math.max(l.hoy.tMin, l.man.tMin) : -Infinity);
  function pintarLateral() {
    $("fecha").textContent = diaLargo(T.hoy);
    $("subfecha").textContent = `${lugares.length} lugares · hoy y mañana ${diaCorto(T.man)} · GFS descargado ${horaDescarga()} (hora de Lima)${origenDatos === "ultima" ? " · no se pudo actualizar" : ""}`;
    const cuenta = { alto: 0, medio: 0, bajo: 0, nd: 0, fuera: 0 };
    lugares.forEach((l) => cuenta[l.riesgo]++);
    $("fichas").innerHTML = ["alto", "medio", "bajo"].map((n) =>
      `<div class="ficha"><div class="valor">${cuenta[n]}</div><div class="nombre">${icono(n, 13)}${CORTO[n]}</div></div>`).join("");
    const sin = cuenta.nd + cuenta.fuera, R = C.rancha;
    $("resumen").innerHTML =
      (cuenta.alto + cuenta.medio === 0 && cuenta.bajo > 0
        ? `<b>Hoy ningún lugar muestra tiempo favorable para la rancha.</b> La lista va ordenada por horas de humedad alta, por si quieres empezar por ahí.`
        : `Primero los lugares con señal más alta; a igual señal, los de más horas de humedad alta.`) +
      (sin ? ` <b>${sin} ${sin === 1 ? "lugar no tiene" : "lugares no tienen"} aviso</b> por falta de datos o por estar fuera de la zona.` : "") +
      ` <span>Regla: ${R.horasMinimas} h o más de humedad ≥ ${R.humedadUmbral} % y mínima ≥ ${R.temperaturaMinima} °C.</span>`;
    const orden = lugares.slice().sort((a, b) => ORDEN[a.riesgo] - ORDEN[b.riesgo] || horasTot(b) - horasTot(a) || minMax(b) - minMax(a) || a.nombre.localeCompare(b.nombre));
    $("lista").innerHTML = orden.map((l) => {
      const i = lugares.indexOf(l), sel = E.sel === l;
      const cuerpo = sinAviso(l) ? `<div class="abajo">${explicacion(l)}</div>` :
        `<div class="abajo">Humedad alta: ${l.hoy.horas} h hoy · ${l.man.horas} h mañana · mínima ${f1(Math.min(l.hoy.tMin, l.man.tMin))} °C</div>
        <div class="abajo">${l.mejor ? "Poco viento y sin lluvia: " + textoVentana(l.mejor) : "Sin horas de día con poco viento y sin lluvia"}</div>`;
      return `<li><button class="fila" data-i="${i}" aria-current="${sel}">
        <div class="arriba"><span class="lugar">${l.nombre}<small>${l.zona}</small></span>${etiqueta(l.riesgo)}</div>${cuerpo}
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
    { id: "hh", nombre: "Horas húmedas", rampa: "azul" },     // cuenta horas de humedad alta; no es la regla completa
    { id: "t", nombre: "Temp.", rampa: "naranja", titulo: "Temperatura (°C)" },
    { id: "rh", nombre: "Humedad", rampa: "azul", titulo: "Humedad relativa (%)" },
    { id: "w", nombre: "Viento", rampa: "violeta", titulo: "Viento (km/h)" }
  ];

  // Motor: MapLibre GL. El mismo mapa sirve en 2D y en 3D; en 3D el terreno se levanta con un
  // modelo de elevación y la capa de datos queda tendida sobre las montañas, valle por valle.
  const limites = [[Z.lonMin, Z.latMin], [Z.lonMax, Z.latMax]];
  const marco = () => ({ type: "Feature", geometry: { type: "LineString", coordinates: [[Z.lonMin, Z.latMin], [Z.lonMax, Z.latMin], [Z.lonMax, Z.latMax], [Z.lonMin, Z.latMax], [Z.lonMin, Z.latMin]] } });
  // La capa de datos se sirve como mosaicos generados aquí mismo a partir de la grilla fina
  // (protocolo propio "vigia://"). Así el motor la tiende sobre el terreno también en 3D.
  const LADO = 128, LUT = {};
  Object.keys(RAMPAS).forEach((k) => { LUT[k] = Array.from({ length: 256 }, (_, i) => color(k, i / 255)); });
  // capaActual = { g, lats, lons, celdas, d, rampa }: la matriz que se dibuja y los centros de su grilla.
  // celdas = true pinta cada celda con su valor, sin suavizar (la grilla real); false interpola para leer mejor.
  // En los dos casos solo se pinta dentro de la cobertura WRF: fuera queda transparente.
  let capaActual = null, version = 0;
  function valorEn(c, lat, lon) {
    if (!dentro(lat, lon)) return NaN;
    return c.celdas ? c.g[celda(c.lats, lat)][celda(c.lons, lon)] : bilineal(c.g, c.lats, c.lons, lat, lon);
  }
  function mosaicoDatos(z, x, y) {
    const cv = document.createElement("canvas"); cv.width = cv.height = LADO;
    const ctx = cv.getContext("2d");
    if (capaActual) {
      const c = capaActual, img = ctx.createImageData(LADO, LADO), n = 2 ** z, { d, rampa, g } = c, lut = LUT[rampa], ancho = (d[1] - d[0]) || 1;
      const nj = c.lats.length, ni = c.lons.length, col = new Float64Array(LADO);
      // La posición de cada columna y fila del mosaico en la grilla se calcula una vez, no por píxel
      for (let px = 0; px < LADO; px++) { const lon = (x + (px + 0.5) / LADO) / n * 360 - 180; col[px] = lon < Z.lonMin || lon > Z.lonMax ? -1 : pos(c.lons, lon); }
      for (let py = 0; py < LADO; py++) {
        const lat = Math.atan(Math.sinh(Math.PI * (1 - 2 * (y + (py + 0.5) / LADO) / n))) * 180 / Math.PI;
        if (lat < Z.latMin || lat > Z.latMax) continue;
        const fy0 = pos(c.lats, lat), j = Math.min(Math.floor(fy0), nj - 2), fy = fy0 - j, jr = Math.round(fy0);
        for (let px = 0; px < LADO; px++) {
          const fx0 = col[px];
          if (fx0 < 0) continue;
          let val;
          if (c.celdas) val = g[jr][Math.round(fx0)];
          else { const i = Math.min(Math.floor(fx0), ni - 2), fx = fx0 - i; val = g[j][i] * (1 - fx) * (1 - fy) + g[j][i + 1] * fx * (1 - fy) + g[j + 1][i] * (1 - fx) * fy + g[j + 1][i + 1] * fx * fy; }
          if (!Number.isFinite(val)) continue;                 // sin dato: transparente, no un color
          const f = Math.min(Math.max((val - d[0]) / ancho, 0), 1), rgb = lut[Math.round(f * 255)], o = (py * LADO + px) * 4;
          img.data[o] = rgb[0]; img.data[o + 1] = rgb[1]; img.data[o + 2] = rgb[2];
          img.data[o + 3] = Math.round(70 + 150 * f);     // lo cercano a cero se desvanece
        }
      }
      ctx.putImageData(img, 0, 0);
    }
    return new Promise((ok) => cv.toBlob(ok, "image/png")).then((b) => b.arrayBuffer());
  }
  // En pantallas angostas el panel de capas tapa la parte alta del mapa: se deja ese espacio libre
  const margen = () => (window.innerWidth < 760 ? { top: 200, bottom: 160, left: 20, right: 20 } : { top: window.innerWidth < 1240 ? 190 : 28, bottom: 28, left: 28, right: 28 });
  let mapa = null, mapaListo = new Promise(() => {}), puntoLibre = null;
  try {
    if (PRUEBA === "sin-webgl") throw new Error("prueba: navegador sin WebGL");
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
          datos: { type: "raster", tiles: ["vigia://0/{z}/{x}/{y}"], tileSize: 256, minzoom: 5, maxzoom: 11, bounds: [Z.lonMin - 0.1, Z.latMin - 0.1, Z.lonMax + 0.1, Z.latMax + 0.1] },
          zona: { type: "geojson", data: marco() }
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

  // Tres juegos de campos con la misma escala y leyenda, para comparar en el mismo punto y hora:
  //   grueso = GFS tal como llega (celdas de la grilla gruesa) · base = ese GFS interpolado · fino = salida del modelo
  let grueso = [], marcas = [];
  const hhDe = (campos, d) => campos[0].rh.map((f, j) => f.map((_, i) => T.idx[d].reduce((n, h) => {
    const x = campos[h].rh[j][i]; return Number.isFinite(n) && Number.isFinite(x) ? n + (x >= C.rancha.humedadUmbral ? 1 : 0) : NaN;
  }, 0)));
  function prepararMapa() {
    grueso = D.horas.map((_, h) => conViento({ t: D.g.t[h], rh: D.g.rh[h], u: D.g.u[h], v: D.g.v[h] }));
    // Escala común: el rango se toma de base y modelo juntos, así el color significa lo mismo en ambos
    const todo = (k) => { let a = Infinity, b = -Infinity; [base, fino].forEach((cs) => T.rangoH.forEach((h) => cs[h][k].forEach((f) => f.forEach((x) => { if (x < a) a = x; if (x > b) b = x; })))); return [a, b]; };
    const t = todo("t"), w = todo("w");
    dominios.t = Number.isFinite(t[0]) ? [Math.floor(t[0]), Math.ceil(t[1])] : [0, 30];
    dominios.w = [0, Math.max(10, Math.ceil((Number.isFinite(w[1]) ? w[1] : 10) / 5) * 5)];
    dominios.rh = [0, 100]; dominios.hh = [0, 24];
    ["hoy", "man"].forEach((d) => { horasHumedas[d] = { grueso: hhDe(grueso, d), base: hhDe(base, d), fino: hhDe(fino, d) }; });
    marcas.forEach((m) => m.remove()); marcas = [];
    if (mapa) lugares.forEach((l) => {
      const b = document.createElement("button");
      b.className = "pin " + l.riesgo; b.type = "button";
      b.setAttribute("aria-label", `${l.nombre}: ${NIVEL[l.riesgo].toLowerCase()}`);
      b.innerHTML = `<span><b>${l.nombre}</b><i> · ${NIVEL[l.riesgo].toLowerCase()}</i></span>`;
      b.addEventListener("click", (e) => { e.stopPropagation(); elegir(l, false); });
      l.pin = b;
      marcas.push(new maplibregl.Marker({ element: b }).setLngLat([l.lon, l.lat]).addTo(mapa));
    });
    $("capas").innerHTML = CAPAS.map((c) => `<button data-capa="${c.id}" aria-pressed="${c.id === E.capa}">${c.nombre}</button>`).join("");
    // Comparador: misma cámara, misma hora, misma variable y misma leyenda; solo cambia la fuente
    E.fuente = modeloActivo ? "modelo" : "base";
    $("fuentes").innerHTML = `<button data-fuente="base" aria-pressed="${E.fuente === "base"}">GFS base · ~27 km</button>
      <button data-fuente="modelo" aria-pressed="${E.fuente === "modelo"}" ${modeloActivo ? "" : 'disabled title="El modelo de 3 km todavía no está publicado en models/"'}>Modelo · ~3 km</button>`;
    $("nota-fuente").textContent = modeloActivo ? `Misma hora y escala · pesos ${MODELO.version}` : (falloModelo ? `El modelo falló (${falloModelo}); se muestra la base.` : "El modelo de 3 km aún no está publicado.");
    if (mapa) mapaListo.then(() => mapa.getSource("zona").setData(marco()));      // marco de la cobertura WRF (exacto si llegó con el modelo)
  }
  $("fuentes").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b || b.disabled) return;
    E.fuente = b.dataset.fuente;
    [...$("fuentes").children].forEach((x) => x.setAttribute("aria-pressed", x === b));
    pintarCapa();
  });
  $("ver-celdas").addEventListener("change", (e) => { E.celdas = e.target.checked; pintarCapa(); });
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
    const c = CAPAS.find((x) => x.id === E.capa), d = dominios[c.id];
    // Qué matriz se dibuja: modelo (grilla fina) o base; la base con "ver celdas" usa el GFS tal como llega
    const cual = E.fuente === "modelo" ? "fino" : E.celdas ? "grueso" : "base";
    const campos = { fino, base, grueso }[cual], enGrueso = cual === "grueso";
    capaActual = {
      g: c.id === "hh" ? horasHumedas[E.dia][cual] : campos[E.hora][c.id], d, rampa: c.rampa, celdas: !!E.celdas,
      lats: enGrueso ? latsG : latsF, lons: enGrueso ? lonsG : lonsF, fuente: cual, hora: c.id === "hh" ? null : E.hora
    };
    const v = ++version;
    clearTimeout(pintarCapa.reloj);          // al arrastrar la hora, se dibuja una vez y no en cada paso
    pintarCapa.reloj = setTimeout(() => mapaListo.then(() => { if (v === version) mapa.getSource("datos").setTiles([`vigia://${v}/{z}/{x}/{y}`]); }), 60);
    $("ley-titulo").textContent = c.id === "hh" ? `Horas con humedad ≥ ${C.rancha.humedadUmbral} % · ${E.dia === "hoy" ? "hoy" : "mañana"}` : c.titulo;
    $("ley-fuente").textContent = (E.fuente === "modelo" ? "Modelo · celdas de ~3 km" : E.celdas ? "GFS base · celdas de ~27 km" : "GFS base · interpolado a la grilla de 3 km") + (E.celdas ? "" : " · suavizado entre celdas para leer");
    if (E.sel && $("comparar-punto")) $("comparar-punto").innerHTML = compararPunto(E.sel);
    $("ley-min").textContent = d[0]; $("ley-max").textContent = d[1];
    const b = $("ley-barra"), bx = b.getContext("2d");
    bx.clearRect(0, 0, b.width, b.height);
    for (let x = 0; x < b.width; x++) { bx.fillStyle = `rgb(${color(c.rampa, x / (b.width - 1)).join(",")})`; bx.fillRect(x, 0, 1, b.height); }
  }
  if (mapa) mapa.on("click", (e) => {
    const p = e.lngLat, t = e.originalEvent && e.originalEvent.target;
    if (t && t.closest && t.closest(".pin")) return;
    if (!D || !T) return;
    // Fuera de la zona también responde: "Fuera de cobertura", sin valores estirados del borde
    const l = calcularLugar({ nombre: "Punto elegido", zona: `${p.lat.toFixed(3)}, ${p.lng.toFixed(3)}`, lat: p.lat, lon: p.lng, libre: true });
    elegir(l, false);
    if (l.serie) pedirAltitud([l]).then(ponerSubtitulo);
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

  // Mismo punto y misma hora que el mapa: lo que dice el GFS base (interpolado a la celda) y lo que dice el modelo
  function compararPunto(l) {
    if (!l.serie || !base[E.hora]) return "";
    const h = E.hora, j = l.cj, i = l.ci;
    const fila = (n, o, cls) => `<tr class="${cls}"><td>${n}</td><td>${f1(o.t[j][i])} °C</td><td>${f0(o.rh[j][i])} %</td><td>${f0(o.w[j][i])} km/h</td></tr>`;
    return `<table><thead><tr><th>${diaCorto(D.horas[h])}, ${hh(h)}</th><th>Temp.</th><th>Humedad</th><th>Viento</th></tr></thead><tbody>
      ${fila("GFS base · interpolado", base[h], "")}${modeloActivo ? fila("Modelo · ~3 km", fino[h], "modelo") : '<tr><td colspan="4" class="tenue">Modelo · ~3 km: aún no publicado</td></tr>'}</tbody></table>`;
  }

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
        <b>Elige un lugar</b>Selecciónalo en la lista o toca cualquier punto del mapa para ver qué tan favorable es el tiempo para la rancha, las horas con poco viento y sin lluvia, y el aviso listo para copiar.</div>`;
      return;
    }
    const R = C.rancha;
    // Cabecera: lugar, día y hora local, fuente del dato
    const cab = `<div class="cab"><div><h2>${l.nombre}</h2><p id="det-sub">${subtitulo(l)}</p>
        <p class="fuente">${diaCorto(T.hoy)} de ${MESES[aFecha(T.hoy).getMonth()]}, ${hh(T.ahora)} (hora de Lima) · ${fuente()} · GFS descargado ${horaDescarga()}</p></div><div class="hueco"></div>
        <button class="cerrar" id="cerrar" aria-label="Cerrar detalle"><svg width="14" height="14" viewBox="0 0 14 14" stroke="#191919" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><path d="M2 2l10 10M12 2 2 12"/></svg></button></div>`;
    const veredicto = `<div class="veredicto ${l.riesgo}">${icono(l.riesgo, 22)}<div><b>${titulo(l)}</b><p>${explicacion(l)}</p></div></div>`;
    if (sinAviso(l)) {            // sin datos completos o fuera de la zona: no hay gráfico, ventana ni mensaje
      el.innerHTML = `${cab}<div class="seccion">${veredicto}</div>
        <div class="notas"><p>Vigía solo emite aviso cuando tiene las 24 horas de hoy y de mañana y el punto está dentro de la zona del pronóstico. Un dato que falta no se toma como «seco» ni como «señal baja».</p></div>`;
      $("cerrar").onclick = () => elegir(null);
      el.scrollTop = 0;
      return;
    }
    const dia = (t, f, d) => `<div class="dia"><div class="t">${t} · ${diaCorto(f)}</div>
      <div class="v">${d.horas} h <small>de humedad alta</small></div>
      <div class="c">Mínima ${f1(d.tMin)} °C · ${d.cumple ? "cumple la regla" : "no cumple"}</div></div>`;
    const tira = (t, idx) => `<div class="et">${t}</div><div class="celdas">${idx.map((h) =>
      `<i class="${l.estados[h][0]}${h === T.ahora ? " ahora" : ""}" title="${hh(h)} · ${l.estados[h][1]}"></i>`).join("")}</div>`;
    const filas = T.rangoH.map((h) => { const x = l.serie[h]; return `<tr><td>${diaCorto(D.horas[h])}, ${hh(h)}</td><td>${f1(x.t)}</td><td>${f0(x.rh)}</td><td>${f0(x.w)}</td><td>${f1(x.pp)}</td><td>${l.estados[h][1]}</td></tr>`; }).join("");
    // Motivos de las horas de día, cada uno por separado
    const cuentaMotivos = {};
    T.rangoH.forEach((h) => { const e = l.estados[h]; if (e[0] !== "noche" && e[0] !== "verde") cuentaMotivos[e[1]] = (cuentaMotivos[e[1]] || 0) + 1; });
    const motivos = Object.keys(cuentaMotivos).map((k) => `${k.toLowerCase()} ${cuentaMotivos[k]} h`).join(" · ");
    const hayND = T.rangoH.some((h) => l.estados[h][0] === "nd");
    const txt = mensaje(l);
    el.innerHTML = `${cab}

      <div class="seccion">
        ${veredicto}
        <div class="dias">${dia("Hoy", T.hoy, l.hoy)}${dia("Mañana", T.man, l.man)}</div>
      </div>

      <div class="seccion">
        <p class="rotulo">Este punto, a la hora del mapa</p>
        <div class="punto" id="comparar-punto">${compararPunto(l)}</div>
        <p class="apoyo" style="margin:0">Valor de la celda de ~3 km que contiene el punto (fila ${l.cj}, columna ${l.ci}; centro ${latsF[l.cj].toFixed(3)}, ${lonsF[l.ci].toFixed(3)}). Mueve la hora en el mapa para comparar.</p>
      </div>

      <div class="seccion">
        <p class="rotulo">Pronóstico de 48 horas</p>
        <div class="grafico" id="grafico">
          <h4>Humedad relativa <span>· % · sombreado: horas de humedad alta</span></h4><div id="g-rh"></div>
          <h4>Temperatura <span>· °C</span></h4><div id="g-t"></div>
          <div class="burbuja" id="burbuja"></div>
        </div>
        <details><summary>Ver datos por hora</summary><div class="tabla-caja"><table>
          <thead><tr><th>Hora</th><th>°C</th><th>%</th><th>km/h</th><th>mm</th><th>Viento y lluvia</th></tr></thead><tbody>${filas}</tbody></table></div></details>
      </div>

      <div class="seccion">
        <p class="rotulo">Viento y lluvia por hora</p>
        <p class="apoyo">Condiciones estimadas para que el técnico evalúe un trabajo de campo. Vigía no indica aplicar.</p>
        <div class="tira">${tira("Hoy", T.idx.hoy)}${tira("Mañana", T.idx.man)}
          <div></div><div class="marcas"><span>00</span><span>06</span><span>12</span><span>18</span></div></div>
        <div class="claves"><span><i style="background:var(--good)"></i>Favorable</span><span><i style="background:var(--warn)"></i>Con cuidado</span><span><i style="background:var(--crit)"></i>Desfavorable</span><span><i style="background:var(--night)"></i>De noche</span>${hayND ? '<span><i class="nd"></i>Sin datos</span>' : ""}</div>
        <p class="mejor">${l.mejor ? `<b>Poco viento y sin lluvia prevista:</b> ${textoVentana(l.mejor)}.` : "<b>Sin horas favorables</b> de día, hoy ni mañana."}${motivos ? `<br><span>Resto de horas de día: ${motivos}.</span>` : ""}</p>
      </div>

      <div class="seccion">
        <p class="rotulo">Aviso para el agricultor</p>
        <textarea class="mensaje" id="mensaje" readonly aria-label="Texto del aviso">${txt}</textarea>
        <div class="acciones">
          <button class="boton principal" id="copiar">Copiar texto</button>
          <a class="boton" id="wa" href="https://wa.me/?text=${encodeURIComponent(txt)}" target="_blank" rel="noopener">Abrir en WhatsApp</a>
        </div>
        <p class="apoyo" style="margin:8px 0 0">WhatsApp abre un borrador: tú eliges a quién enviarlo. Vigía no envía nada por su cuenta.</p>
      </div>

      <div class="notas">
        <p>Regla tipo Hutton: un día cumple con ${R.horasMinimas} o más horas de humedad ≥ ${R.humedadUmbral} % y mínima ≥ ${R.temperaturaMinima} °C; dos días seguidos dan señal alta. Se calibró en Gran Bretaña y no está validada en Áncash.</p>
        <p>La señal describe el tiempo previsto, no si hay rancha en la chacra. Vigía no indica productos, dosis ni aplicar. La lluvia viene directo del GFS (~27 km), no del modelo. ${modeloActivo ? "Los valores son estimaciones por celda de ~3 km, no por parcela." : "Mientras el modelo no esté publicado, los valores son GFS interpolado."} Las coordenadas de los pueblos son aproximadas, no de parcelas.${grillaExacta ? "" : " La cobertura usa los límites publicados de la grilla oficial, redondeados a 0.01°."}</p>
      </div>`;
    $("cerrar").onclick = () => elegir(null);
    $("copiar").onclick = function () {
      const pon = (t) => { this.textContent = t; setTimeout(() => { this.textContent = "Copiar texto"; }, 1800); };
      const aMano = () => {                   // respaldo: seleccionar el texto y copiar con el método antiguo
        const m = $("mensaje"); m.focus(); m.select();
        let ok = false; try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
        pon(ok ? "Copiado" : "Selecciona y copia");
      };
      if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(txt).then(() => pon("Copiado"), aMano);
      else aMano();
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
      burbuja.innerHTML = `<b>${diaCorto(D.horas[h])}, ${hh(h)}</b><br>Humedad ${f0(x.rh)} % · ${f1(x.t)} °C<br><span>Viento ${f0(x.w)} km/h · lluvia ${f1(x.pp)} mm</span>`;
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

  // Estados que la cabecera distingue: "Modelo a 3 km" (solo con salida válida), "Base" y "Sin datos".
  // Un fallo nunca se presenta como pronóstico.
  function arrancar() {
    // El pronóstico y el modelo se cargan a la vez; el modelo puede traer las coordenadas exactas de la grilla
    return Promise.all([obtenerGFS(), cargarModelo()]).then(async ([d]) => {
      D = d; prepararTiempo(); await prepararCampos();
      lugares = C.lugares.concat(PRUEBA === "fuera" ? [{ nombre: "Lima (prueba)", zona: "fuera de la zona", lat: -12.05, lon: -77.04 }] : []).map(calcularLugar);
      const e = $("estado"), vieja = origenDatos === "ultima" ? `Última descarga disponible (${horaDescarga()}) · ` : "";
      e.classList.toggle("ok", modeloActivo && !PRUEBA && !vieja);
      if (PRUEBA === "paridad") {
        const p = MODELO.paridad;
        $("estado-texto").textContent = !p ? `Paridad: no hay modelo publicado${MODELO.fallo ? " (" + MODELO.fallo + ")" : ""}` : p.error ? `Paridad: no se pudo probar (${p.error})` :
          `Paridad con el notebook: ${p.pasa ? "PASA" : "FALLA"} · dif. máx. RH ${p.dif[0].toExponential(1)} · T ${p.dif[1].toExponential(1)} · U ${p.dif[2].toExponential(1)} · V ${p.dif[3].toExponential(1)}`;
      }
      else if (PRUEBA === "modelo") $("estado-texto").textContent = modeloActivo ? "Modelo de PRUEBA (solo interpola) · no es el modelo de Kaggle" : `El modelo de prueba falló: ${falloModelo}`;
      else if (PRUEBA === "sin-red" || PRUEBA === "sin-webgl") $("estado-texto").textContent = `${vieja}${modeloActivo ? "Modelo a 3 km" : "Base"} · prueba «${PRUEBA}»`;
      else if (PRUEBA) $("estado-texto").textContent = `Datos de prueba «${PRUEBA}» · no es un pronóstico`;
      else if (modeloActivo) $("estado-texto").innerHTML = `${vieja}Modelo a 3 km<span class="largo"> · ${MODELO.nombre} · pesos ${MODELO.version}</span>`;
      else $("estado-texto").innerHTML = `${vieja}Base<span class="largo"> · ${falloModelo ? "el modelo falló; se muestra el GFS interpolado" : "GFS interpolado; el modelo de Kaggle aún no está publicado"}</span>`;
      pintarLateral(); prepararMapa(); pintarSubControl(); pintarCapa();
      pedirAltitud(lugares.filter((l) => l.serie)).then(ponerSubtitulo);
    }).catch((err) => {
      console.error("Vigía:", err);
      D = null; T = null;
      $("estado-texto").textContent = "Sin datos";
      $("fecha").textContent = "Sin pronóstico"; $("subfecha").textContent = "No se muestra ningún aviso.";
      $("fichas").innerHTML = ""; $("lista").innerHTML = "";
      const limite = /429/.test(err.message);       // la API pide esperar: se reintenta sola una vez por minuto
      $("resumen").innerHTML = `<div class="error" style="margin:0"><b>No se pudo leer el pronóstico.</b><br>${err.message}. ${limite ? "Se vuelve a intentar en un minuto." : "Revisa la conexión y vuelve a cargar la página."}</div>`;
      if (limite) setTimeout(() => location.reload(), 65000);
    });
  }
  // Fixtures SOLO para probar casos límite (?prueba=...). Quedan rotuladas en la cabecera y nunca
  // sustituyen al pronóstico ni a las predicciones del modelo.
  function alterarParaPrueba(res) {
    if (!PRUEBA || !Array.isArray(res)) return res;
    res.forEach((p) => {
      const hr = p.hourly, n = hr.time.length;
      if (PRUEBA === "antiguo") hr.time = hr.time.map((t) => t - 5 * 86400);                       // copia de hace 5 días
      if (PRUEBA === "faltantes") for (let h = n - 30; h < n; h++) hr.relative_humidity_2m[h] = null;   // faltan horas de mañana
      if (PRUEBA === "sin-lluvia") hr.precipitation = hr.precipitation.map(() => null);             // la lluvia no llegó
      if (PRUEBA === "humedo") {                                                                    // tiempo húmedo y templado, más al norte
        const norte = p.pedido.j / (latsG.length - 1);      // 0 = borde sur del GFS, 1 = borde norte
        hr.relative_humidity_2m = hr.relative_humidity_2m.map((x, h) => (h % 24 < 10 + Math.round(norte * 10) ? 95 : 70));
        const hoy = fechaLima().dia;        // mínima más alta hacia el norte, y mañana 0.9 °C más que hoy
        hr.temperature_2m = hr.temperature_2m.map((x, h) => 7.6 + norte * 3.6 + (aLima(hr.time[h]).slice(0, 10) > hoy ? 0.9 : 0) + 3 + 3 * Math.sin(h / 24 * 2 * Math.PI));
      }
    });
    return res;
  }
  // Funciones puras y estado a la vista, solo para las pruebas (ver README): no cambian el estado de la app
  window.VIGIA_PRUEBAS = {
    uv, pos, celda, bilineal, valorEn, evaluarDia, dentro, aLima, aUnix, salidaValida, pedidosGFS,
    estado: () => ({ D, T, lugares, modeloActivo, falloModelo, capaActual, E, Z, latsG, lonsG, latsF, lonsF, grillaExacta, origenDatos, base, fino, MODELO }),
    // Mayor diferencia entre la salida del modelo y la base, por variable (0 con el modelo de prueba, que solo interpola)
    difModeloBase: () => ["t", "rh", "u", "v"].map((k) => { let m = 0; fino.forEach((f, h) => { if (D.completa[h]) f[k].forEach((fila, j) => fila.forEach((x, i) => { const d = Math.abs(x - base[h][k][j][i]); if (!(d <= m)) m = d; })); }); return m; })
  };
  arrancar();
  // Si la página queda abierta y cambia la hora o el día en Lima, se vuelve a pedir el pronóstico
  setInterval(() => { const l = fechaLima(); if (T && (l.dia !== T.hoy || `${l.dia}T${l.hora}:00` !== D.horas[T.ahora])) location.reload(); }, 60000);
})();

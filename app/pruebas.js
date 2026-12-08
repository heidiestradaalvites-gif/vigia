/* Vigía · fixtures de prueba. Nada de este archivo se usa en el funcionamiento normal.
   ?prueba=modelo arma aquí, en memoria, un modelo ONNX MÍNIMO que solo interpola el GFS de la hora t
   a la grilla de 70×35. No es el modelo de Kaggle ni aprende nada: sirve para comprobar que la ruta
   de inferencia del navegador (tensor de entrada norte→sur, salida sur→norte, kelvin, orden de
   variables) da exactamente lo mismo que la interpolación calculada aparte en app.js. */
(function () {
  "use strict";
  // --- Codificador mínimo de protobuf para el formato ONNX ---
  const txt = new TextEncoder();
  const varint = (n) => { const o = []; n = BigInt(n); do { const x = Number(n & 127n); n >>= 7n; o.push(n ? x | 128 : x); } while (n); return Uint8Array.from(o); };
  const une = (ps) => { const t = new Uint8Array(ps.reduce((s, p) => s + p.length, 0)); let o = 0; ps.forEach((p) => { t.set(p, o); o += p.length; }); return t; };
  const entero = (campo, n) => une([varint(campo << 3), varint(n)]);
  const bloque = (campo, b) => une([varint((campo << 3) | 2), varint(b.length), b]);
  const texto = (campo, s) => bloque(campo, txt.encode(s));
  const crudo = (a) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
  // TensorProto: dims=1, data_type=2 (1 float32, 7 int64), name=8, raw_data=9
  const tensor = (nombre, dims, tipo, datos) => une([...dims.map((d) => entero(1, d)), entero(2, tipo), texto(8, nombre), bloque(9, crudo(datos))]);
  // AttributeProto: name=1, i=3, ints=8, type=20 (2 INT, 7 INTS)
  const atribEntero = (nombre, i) => une([texto(1, nombre), entero(3, i), entero(20, 2)]);
  const atribEnteros = (nombre, v) => une([texto(1, nombre), ...v.map((i) => entero(8, i)), entero(20, 7)]);
  // NodeProto: input=1, output=2, op_type=4, attribute=5
  const nodo = (op, entradas, salidas, atribs) => une([...entradas.map((s) => texto(1, s)), ...salidas.map((s) => texto(2, s)), texto(4, op), ...(atribs || []).map((a) => bloque(5, a))]);
  // ValueInfoProto: name=1, type=2 { tensor_type=1 { elem_type=1, shape=2 { dim=1 { dim_value=1 | dim_param=2 } } } }
  const info = (nombre, tipo, dims) => une([texto(1, nombre), bloque(2, bloque(1, une([entero(1, tipo), bloque(2, une(dims.map((d) => bloque(1, typeof d === "string" ? texto(2, d) : entero(1, d)))))])))]);
  const i64 = (v) => new BigInt64Array(v.map((x) => BigInt(x)));

  // y = interpolación bilineal de x[:, 2] (la hora t). Mt[g][p]: peso de la celda GFS g (fila 0 = norte)
  // en la celda fina p (fila 0 = sur).
  function onnxInterpolacion(Mt, nG, nF, filasF, colsF) {
    const grafo = une([
      bloque(1, nodo("Gather", ["x", "dos"], ["xt"], [atribEntero("axis", 1)])),            // (n, 17, 13, 4)
      bloque(1, nodo("Reshape", ["xt", "forma1"], ["a"])),                                  // (n, 221, 4)
      bloque(1, nodo("Transpose", ["a"], ["b"], [atribEnteros("perm", [0, 2, 1])])),         // (n, 4, 221)
      bloque(1, nodo("MatMul", ["b", "Mt"], ["c"])),                                        // (n, 4, 2450)
      bloque(1, nodo("Transpose", ["c"], ["d"], [atribEnteros("perm", [0, 2, 1])])),         // (n, 2450, 4)
      bloque(1, nodo("Reshape", ["d", "forma2"], ["y"])),                                   // (n, 70, 35, 4)
      texto(2, "vigia_modelo_de_prueba"),
      bloque(5, tensor("dos", [], 7, i64([2]))),
      bloque(5, tensor("forma1", [3], 7, i64([0, nG, 4]))),
      bloque(5, tensor("forma2", [4], 7, i64([0, filasF, colsF, 4]))),
      bloque(5, tensor("Mt", [nG, nF], 1, Mt)),
      bloque(11, info("x", 1, ["n", 3, 17, 13, 4])),
      bloque(11, info("hora", 7, ["n"])),
      bloque(12, info("y", 1, ["n", filasF, colsF, 4]))
    ]);
    // ModelProto: ir_version=1, producer_name=2, graph=7, opset_import=8 { version=2 }
    return une([entero(1, 8), texto(2, "vigia-pruebas"), bloque(7, grafo), bloque(8, entero(2, 13))]);
  }

  function modeloDePrueba(ctx) {
    const { latsG, lonsG, latsF, lonsF, pos } = ctx, nLat = latsG.length, nLon = lonsG.length, nG = nLat * nLon, nF = latsF.length * lonsF.length;
    const Mt = new Float32Array(nG * nF);
    latsF.forEach((lat, j) => lonsF.forEach((lon, i) => {
      const y = pos(latsG, lat), x = pos(lonsG, lon), js = Math.min(Math.floor(y), nLat - 2), is = Math.min(Math.floor(x), nLon - 2), fy = y - js, fx = x - is, p = j * lonsF.length + i;
      [[js, is, (1 - fy) * (1 - fx)], [js, is + 1, (1 - fy) * fx], [js + 1, is, fy * (1 - fx)], [js + 1, is + 1, fy * fx]].forEach(([sur, col, peso]) => {
        Mt[((nLat - 1 - sur) * nLon + col) * nF + p] += peso;      // en el tensor, la fila 0 del GFS es el norte
      });
    }));
    return {
      bytes: onnxInterpolacion(Mt, nG, nF, latsF.length, lonsF.length).buffer,
      meta: {
        prueba: true, nombre: "MODELO DE PRUEBA (solo interpola)", archivo: "(en memoria)", sha256: "",
        entradas: { x: "x", hora: "hora" }, salida: "y", forma_x: [3, 17, 13, 4], forma_y: [70, 35, 4], variables: ["RH", "T", "U", "V"],
        gfs_lats: latsG.slice().reverse(), gfs_lons: lonsG.slice(), wrf_lats: latsF.slice(), wrf_lons: lonsF.slice()
      }
    };
  }
  // --- Modelos ONNX genéricos para las pruebas ---
  // GraphProto: node=1, name=2, initializer=5, input=11, output=12
  const modeloOnnx = (nombre, nodos, inis, entradas, salidas) => une([entero(1, 8), texto(2, "vigia-pruebas"),
    bloque(7, une([...nodos.map((n) => bloque(1, n)), texto(2, nombre), ...inis.map((t) => bloque(5, t)), ...entradas.map((e) => bloque(11, e)), ...salidas.map((s) => bloque(12, s))])),
    bloque(8, entero(2, 13))]);
  const f32 = (nombre, dims, v) => tensor(nombre, dims, 1, v instanceof Float32Array ? v : Float32Array.from(v));
  const ent = (nombre, dims, v) => tensor(nombre, dims, 7, i64(v));
  const ES = [info("x", 1, ["n", 3, 17, 13, 4]), info("hora", 7, ["n"])], SAL = [info("y", 1, ["n", 70, 35, 4])];
  const metaBase = (ctx, extra) => Object.assign({
    prueba: true, entradas: { x: "x", hora: "hora" }, salida: "y", forma_x: [3, 17, 13, 4], forma_y: [70, 35, 4], variables: ["RH", "T", "U", "V"],
    gfs_lats: ctx.latsG.slice().reverse(), gfs_lons: ctx.lonsG.slice(), wrf_lats: ctx.latsF.slice(), wrf_lons: ctx.lonsF.slice()
  }, extra);

  // Modelo MÍNIMO: cada celda de 3 km recibe el promedio del GFS de la hora t. Pesa menos de 1 KB, así que
  // se puede guardar en models/ para probar la ruta normal de la app (leer vigia.json, comprobar la huella,
  // abrir la sesión). No predice nada útil.
  function modeloMinimo(ctx) {
    const bytes = modeloOnnx("vigia_modelo_minimo", [
      nodo("Gather", ["x", "dos"], ["xt"], [atribEntero("axis", 1)]),                       // (n, 17, 13, 4)
      nodo("ReduceMean", ["xt"], ["m"], [atribEnteros("axes", [1, 2]), atribEntero("keepdims", 1)]),   // (n, 1, 1, 4)
      nodo("Tile", ["m", "rep"], ["y"])                                                       // (n, 70, 35, 4)
    ], [ent("dos", [], [2]), ent("rep", [4], [1, 70, 35, 1])], ES, SAL);
    return { bytes: bytes.buffer, meta: metaBase(ctx, { nombre: "PRUEBA LOCAL · promedio del GFS (no es el modelo de Kaggle)", archivo: "vigia.onnx" }) };
  }

  // RED DE PRUEBA con la MISMA arquitectura que el módulo Producto del notebook (2 conv en 17×13, paso a la
  // grilla de 3 km con una matriz fija, relieve + mapa estático, 3 conv en 70×35, climatología por hora y
  // RH limitada a 0–100 %), con pesos AL AZAR. Sirve para medir cuánto tarda y cuánta memoria usa la
  // inferencia en el navegador con una red de ese tamaño. Sus mapas no significan nada.
  function redDePrueba(ctx) {
    const { latsG, lonsG, latsF, lonsF, pos } = ctx, nLat = latsG.length, nLon = lonsG.length, nG = nLat * nLon, nF = latsF.length * lonsF.length, W = 64;
    let semilla = 2026;
    const azar = () => { semilla = (semilla + 0x6D2B79F5) | 0; let t = Math.imul(semilla ^ (semilla >>> 15), 1 | semilla); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    const normal = (n, sd) => Float32Array.from({ length: n }, () => sd * Math.sqrt(-2 * Math.log(azar() + 1e-12)) * Math.cos(2 * Math.PI * azar()));
    const conv = (o, i, k) => normal(o * i * k * k, Math.sqrt(2 / (i * k * k)));
    const Mt = new Float32Array(nG * nF);                                  // misma interpolación bilineal que el starter
    latsF.forEach((lat, j) => lonsF.forEach((lon, i) => {
      const y = pos(latsG, lat), x = pos(lonsG, lon), js = Math.min(Math.floor(y), nLat - 2), is = Math.min(Math.floor(x), nLon - 2), fy = y - js, fx = x - is, p = j * lonsF.length + i;
      [[js, is, (1 - fy) * (1 - fx)], [js, is + 1, (1 - fy) * fx], [js + 1, is, fy * (1 - fx)], [js + 1, is + 1, fy * fx]].forEach(([sur, col, peso]) => { Mt[((nLat - 1 - sur) * nLon + col) * nF + p] += peso; });
    }));
    const clim = new Float32Array(24 * nF * 4);
    for (let h = 0; h < 24; h++) for (let p = 0; p < nF; p++) { const o = (h * nF + p) * 4; clim[o] = 70; clim[o + 1] = 283 + 4 * Math.sin((h - 9) / 24 * 2 * Math.PI); }
    const gelu = (e, s) => [nodo("Div", [e, "raiz2"], [s + "_d"]), nodo("Erf", [s + "_d"], [s + "_e"]), nodo("Add", [s + "_e", "uno"], [s + "_a"]),
      nodo("Mul", [e, s + "_a"], [s + "_m"]), nodo("Mul", [s + "_m", "medio"], [s])];
    const cv = (e, w, b, s, k) => nodo("Conv", [e, w, b], [s], [atribEnteros("kernel_shape", [k, k]), atribEnteros("pads", k === 3 ? [1, 1, 1, 1] : [0, 0, 0, 0])]);
    const nodos = [
      nodo("Sub", ["x", "mu"], ["xs"]), nodo("Div", ["xs", "sd"], ["xn"]),
      nodo("Transpose", ["xn"], ["xp"], [atribEnteros("perm", [0, 1, 4, 2, 3])]), nodo("Reshape", ["xp", "forma12"], ["x12"]),
      nodo("Cast", ["hora"], ["hf"], [atribEntero("to", 1)]), nodo("Mul", ["hf", "kang"], ["ang"]),
      nodo("Sin", ["ang"], ["sa"]), nodo("Cos", ["ang"], ["ca"]),
      nodo("Unsqueeze", ["sa", "ejes123"], ["sa4"]), nodo("Unsqueeze", ["ca", "ejes123"], ["ca4"]),
      nodo("Concat", ["sa4", "ca4"], ["sc"], [atribEntero("axis", 1)]), nodo("Mul", ["sc", "unos"], ["hh"]),
      nodo("Concat", ["x12", "hh"], ["e0"], [atribEntero("axis", 1)]),
      cv("e0", "W1", "b1", "c1", 3), ...gelu("c1", "g1"), cv("g1", "W2", "b2", "c2", 3), ...gelu("c2", "f"),
      nodo("Reshape", ["f", "formaF"], ["f2"]), nodo("MatMul", ["f2", "Mt"], ["f3"]), nodo("Reshape", ["f3", "formaG"], ["f4"]),
      nodo("Slice", ["f4", "i0", "i1", "eje1"], ["f1"]), nodo("Mul", ["f1", "cero"], ["z"]), nodo("Add", ["DS", "z"], ["ds"]),
      nodo("Concat", ["f4", "ds"], ["h0"], [atribEntero("axis", 1)]),
      cv("h0", "W3", "b3", "c3", 3), ...gelu("c3", "g3"), cv("g3", "W4", "b4", "c4", 3), ...gelu("c4", "g4"), cv("g4", "W5", "b5", "a4", 1),
      nodo("Transpose", ["a4"], ["a"], [atribEnteros("perm", [0, 2, 3, 1])]),
      nodo("Gather", ["clim", "hora"], ["cl"], [atribEntero("axis", 0)]), nodo("Mul", ["a", "asd"], ["aa"]), nodo("Add", ["cl", "aa"], ["y0"]),
      nodo("Slice", ["y0", "i0", "i1", "eje3"], ["yr"]), nodo("Clip", ["yr", "c0", "c100"], ["yrc"]),
      nodo("Slice", ["y0", "i1", "i4", "eje3"], ["yo"]), nodo("Concat", ["yrc", "yo"], ["y"], [atribEntero("axis", 3)])
    ];
    const inis = [
      f32("mu", [4], [70, 283, 0, 0]), f32("sd", [4], [20, 6, 3, 3]), f32("asd", [4], [10, 2, 1.5, 1.5]),
      ent("forma12", [4], [-1, 12, nLat, nLon]), ent("formaF", [3], [0, W, nG]), ent("formaG", [4], [0, W, latsF.length, lonsF.length]),
      f32("kang", [], [2 * Math.PI / 24]), ent("ejes123", [3], [1, 2, 3]), f32("unos", [1, 1, nLat, nLon], new Float32Array(nG).fill(1)),
      f32("raiz2", [], [Math.SQRT2]), f32("uno", [], [1]), f32("medio", [], [0.5]), f32("cero", [], [0]), f32("c0", [], [0]), f32("c100", [], [100]),
      ent("i0", [1], [0]), ent("i1", [1], [1]), ent("i4", [1], [4]), ent("eje1", [1], [1]), ent("eje3", [1], [3]),
      f32("W1", [W, 14, 3, 3], conv(W, 14, 3)), f32("b1", [W], new Float32Array(W)), f32("W2", [W, W, 3, 3], conv(W, W, 3)), f32("b2", [W], new Float32Array(W)),
      f32("W3", [W, W + 9, 3, 3], conv(W, W + 9, 3)), f32("b3", [W], new Float32Array(W)), f32("W4", [W, W, 3, 3], conv(W, W, 3)), f32("b4", [W], new Float32Array(W)),
      f32("W5", [4, W, 1, 1], normal(4 * W, 0.1 / Math.sqrt(W))), f32("b5", [4], new Float32Array(4)),
      f32("Mt", [nG, nF], Mt), f32("DS", [1, 9, latsF.length, lonsF.length], normal(9 * nF, 1)), f32("clim", [24, latsF.length, lonsF.length, 4], clim)
    ];
    return { bytes: modeloOnnx("vigia_red_de_prueba", nodos, inis, ES, SAL).buffer,
      meta: metaBase(ctx, { nombre: "RED DE PRUEBA (pesos al azar) · no es el modelo de Kaggle", archivo: "(en memoria)", sha256: "" }) };
  }
  window.VIGIA_FIXTURES = { modeloDePrueba, modeloMinimo, redDePrueba };
})();

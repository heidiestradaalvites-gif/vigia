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
  window.VIGIA_FIXTURES = { modeloDePrueba };
})();

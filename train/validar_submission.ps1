# Vigia - revisa el submission.csv ANTES de subirlo a Kaggle. Corre en Windows sin instalar nada.
#
#   powershell -ExecutionPolicy Bypass -File train\validar_submission.ps1 -Csv submission.csv
#   powershell -ExecutionPolicy Bypass -File train\validar_submission.ps1 -Csv submission.csv -Muestra sample_submission.csv -Meta models\vigia.json
#
# Comprueba: encabezado id,RH,T,U,V; numero de filas; ids unicos con el formato AAAAMMDDHH_fila_columna
# (horas 00, 03, ..., 21 UTC; filas 0-69; columnas 0-34; 2450 filas por hora); valores numericos finitos y en
# unidades del concurso (RH en %, T en kelvin, U y V en m/s). Con -Muestra, que los ids y su orden sean los de
# sample_submission.csv. Con -Meta, que el CSV y los archivos del modelo sean de la MISMA corrida del notebook
# (huellas SHA-256 anotadas en vigia.json). No envia nada a Kaggle.
param([Parameter(Mandatory = $true)][string]$Csv, [string]$Muestra, [string]$Meta, [int]$Filas = 646800)
$ErrorActionPreference = 'Stop'

Add-Type -TypeDefinition @'
using System; using System.IO; using System.Text; using System.Globalization; using System.Collections.Generic;
public static class ValidaVigia {
  public static string[] Revisar(string csv, string muestra) {
    var r = new List<string>(); var inv = CultureInfo.InvariantCulture;
    int filas = 0, malFormato = 0, malHora = 0, malCelda = 0, noNum = 0, noFinito = 0, columnas = 0, ordenMuestra = 0, faltanMuestra = 0;
    int[] fueraRango = new int[4]; double[] min = { double.MaxValue, double.MaxValue, double.MaxValue, double.MaxValue }, max = { double.MinValue, double.MinValue, double.MinValue, double.MinValue };
    var ids = new HashSet<string>(); int duplicados = 0; var porHora = new Dictionary<string, int>(); string primerError = "";
    StreamReader m = string.IsNullOrEmpty(muestra) ? null : new StreamReader(muestra, Encoding.UTF8);
    if (m != null) m.ReadLine();
    using (var f = new StreamReader(csv, Encoding.UTF8)) {
      string cab = f.ReadLine(); r.Add("ENCABEZADO|" + (cab == null ? "" : cab.Trim()));
      string l;
      while ((l = f.ReadLine()) != null) {
        if (l.Length == 0) continue;
        filas++;
        var p = l.Split(',');
        string id = p[0];
        if (m != null) {
          string lm = m.ReadLine();
          if (lm == null) faltanMuestra++; else if (lm.Split(',')[0] != id) { ordenMuestra++; if (primerError == "") primerError = "fila " + filas + ": el id es " + id + " y en la muestra es " + lm.Split(',')[0]; }
        }
        if (p.Length != 5) { columnas++; if (primerError == "") primerError = "fila " + filas + ": " + p.Length + " columnas"; continue; }
        var q = id.Split('_'); int fi, co;
        if (q.Length != 3 || q[0].Length != 10 || !int.TryParse(q[1], out fi) || !int.TryParse(q[2], out co)) { malFormato++; if (primerError == "") primerError = "id con formato raro: " + id; }
        else {
          int hh; if (!int.TryParse(q[0].Substring(8, 2), out hh) || hh % 3 != 0) malHora++;
          if (fi < 0 || fi > 69 || co < 0 || co > 34) malCelda++;
          int c; porHora.TryGetValue(q[0], out c); porHora[q[0]] = c + 1;
        }
        if (!ids.Add(id)) { duplicados++; if (primerError == "") primerError = "id repetido: " + id; }
        for (int k = 0; k < 4; k++) {
          double v;
          if (!double.TryParse(p[k + 1], NumberStyles.Float, inv, out v)) { noNum++; if (primerError == "") primerError = "valor no numerico en " + id + ": '" + p[k + 1] + "'"; continue; }
          if (double.IsNaN(v) || double.IsInfinity(v)) { noFinito++; if (primerError == "") primerError = "valor no finito en " + id; continue; }
          if (v < min[k]) min[k] = v; if (v > max[k]) max[k] = v;
          bool fuera = k == 0 ? (v < 0 || v > 100) : k == 1 ? (v <= 200 || v >= 330) : Math.Abs(v) >= 60;
          if (fuera) fueraRango[k]++;
        }
      }
    }
    int sobranMuestra = 0; if (m != null) { string lm; while ((lm = m.ReadLine()) != null) if (lm.Length > 0) sobranMuestra++; m.Dispose(); }
    int horasMal = 0; foreach (var kv in porHora) if (kv.Value != 2450) horasMal++;
    r.Add("FILAS|" + filas); r.Add("HORAS|" + porHora.Count); r.Add("HORAS_SIN_2450|" + horasMal);
    r.Add("COLUMNAS_MAL|" + columnas); r.Add("ID_FORMATO|" + malFormato); r.Add("ID_HORA|" + malHora); r.Add("ID_CELDA|" + malCelda); r.Add("ID_DUPLICADOS|" + duplicados);
    r.Add("NO_NUMERICOS|" + noNum); r.Add("NO_FINITOS|" + noFinito);
    string[] n = { "RH", "T", "U", "V" };
    for (int k = 0; k < 4; k++) r.Add("RANGO_" + n[k] + "|" + min[k].ToString("0.###", inv) + "|" + max[k].ToString("0.###", inv) + "|" + fueraRango[k]);
    r.Add("MUESTRA|" + (m == null && string.IsNullOrEmpty(muestra) ? "no" : "si") + "|" + ordenMuestra + "|" + faltanMuestra + "|" + sobranMuestra);
    r.Add("PRIMER_ERROR|" + primerError);
    return r.ToArray();
  }
}
'@

function Huella($ruta) { (Get-FileHash -Algorithm SHA256 $ruta).Hash.ToLower() }
$res = @{}; [ValidaVigia]::Revisar((Resolve-Path $Csv).Path, $(if ($Muestra) { (Resolve-Path $Muestra).Path } else { '' })) | ForEach-Object { $p = $_ -split '\|'; $res[$p[0]] = $p[1..($p.Length - 1)] }
$ok = $true
function Linea([bool]$pasa, [string]$texto) { if (-not $pasa) { $script:ok = $false }; '{0}  {1}' -f $(if ($pasa) { 'PASA ' } else { 'FALLA' }), $texto }

"Archivo: $((Resolve-Path $Csv).Path)  ($([math]::Round((Get-Item $Csv).Length / 1MB, 1)) MB)"
Linea ($res.ENCABEZADO[0] -eq 'id,RH,T,U,V') "encabezado: '$($res.ENCABEZADO[0])' (debe ser id,RH,T,U,V; sin columnas extra)"
Linea ([int]$res.FILAS[0] -eq $Filas) "filas de datos: $($res.FILAS[0]) (esperadas $Filas)"
Linea ([int]$res.HORAS_SIN_2450[0] -eq 0) "horas evaluadas: $($res.HORAS[0]); horas que no tienen sus 2450 celdas: $($res.HORAS_SIN_2450[0])"
Linea (([int]$res.COLUMNAS_MAL[0] + [int]$res.ID_FORMATO[0]) -eq 0) "filas con columnas de mas o de menos: $($res.COLUMNAS_MAL[0]); ids con formato raro: $($res.ID_FORMATO[0])"
Linea (([int]$res.ID_HORA[0] + [int]$res.ID_CELDA[0]) -eq 0) "ids con hora que no es 00, 03, ..., 21: $($res.ID_HORA[0]); con fila o columna fuera de 0-69 / 0-34: $($res.ID_CELDA[0])"
Linea ([int]$res.ID_DUPLICADOS[0] -eq 0) "ids repetidos: $($res.ID_DUPLICADOS[0])"
Linea (([int]$res.NO_NUMERICOS[0] + [int]$res.NO_FINITOS[0]) -eq 0) "valores no numericos: $($res.NO_NUMERICOS[0]); NaN o infinitos: $($res.NO_FINITOS[0])"
foreach ($v in @(@('RH', '%, entre 0 y 100'), @('T', 'kelvin, entre 200 y 330'), @('U', 'm/s, |U| < 60'), @('V', 'm/s, |V| < 60'))) {
  $x = $res["RANGO_$($v[0])"]; Linea ([int]$x[2] -eq 0) ("{0}: de {1} a {2} ({3}); fuera de rango: {4}" -f $v[0], $x[0], $x[1], $v[1], $x[2])
}
if ($Muestra) { $x = $res.MUESTRA; Linea ((([int]$x[1]) + ([int]$x[2]) + ([int]$x[3])) -eq 0) "ids y orden iguales a sample_submission.csv: distintos $($x[1]); faltan en la muestra $($x[2]); sobran en la muestra $($x[3])" }
else { "AVISO  no se comparo con sample_submission.csv (usa -Muestra para comprobar ids y orden)" }
if ($res.PRIMER_ERROR[0]) { "       primer problema: $($res.PRIMER_ERROR[0])" }

$shaCsv = Huella $Csv
"SHA-256 del CSV: $shaCsv"
if ($Meta) {
  $j = [IO.File]::ReadAllText((Resolve-Path $Meta).Path, [Text.Encoding]::UTF8) | ConvertFrom-Json
  $dir = Split-Path (Resolve-Path $Meta).Path
  Linea ($j.submission_sha256 -eq $shaCsv) "el CSV es el de la corrida de vigia.json (submission_sha256 $($j.submission_sha256.Substring(0, 16))...)"
  foreach ($a in @(@($j.archivo, $j.sha256), @($j.pesos_pt, $j.sha256_pt))) {
    $ruta = Join-Path $dir $a[0]
    if (Test-Path $ruta) { Linea ((Huella $ruta) -eq $a[1]) "$($a[0]) es el de esa misma corrida (sha256 $($a[1].Substring(0, 16))...)" } else { Linea $false "no encuentro $($a[0]) junto a vigia.json" }
  }
  if ($j.notebook) { "Notebook: $($j.notebook) - creado $($j.creado_utc) - torch $($j.entrenamiento.torch) en $($j.entrenamiento.dispositivo)" }
  if ($j.validacion) { "Validacion local (no es el score de Kaggle):"; $j.validacion.PSObject.Properties | ForEach-Object { '  {0,-28} skill local {1}' -f $_.Name, $_.Value.skill_local } }
}
if ($ok) { 'RESULTADO: el CSV pasa todas las comprobaciones.'; exit 0 } else { 'RESULTADO: hay problemas; no lo subas a Kaggle todavia.'; exit 1 }

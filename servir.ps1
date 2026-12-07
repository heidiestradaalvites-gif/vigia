# Servidor local mínimo para probar la app en Windows sin instalar nada.
# Sirve la raíz del repositorio (la app está en /app/ y lee los pesos de /models/).
# Uso: powershell -ExecutionPolicy Bypass -File servir.ps1   ->  http://localhost:8765
param([int]$Puerto = 8765)
$raiz = $PSScriptRoot
$tipos = @{ ".html" = "text/html; charset=utf-8"; ".js" = "text/javascript; charset=utf-8"; ".css" = "text/css; charset=utf-8"; ".json" = "application/json"; ".png" = "image/png"; ".onnx" = "application/octet-stream"; ".wasm" = "application/wasm"; ".md" = "text/plain; charset=utf-8" }
$l = New-Object System.Net.HttpListener
$l.Prefixes.Add("http://localhost:$Puerto/")
$l.Start()
Write-Host "Sirviendo $raiz en http://localhost:$Puerto"
while ($l.IsListening) {
  $c = $l.GetContext()
  $ruta = [Uri]::UnescapeDataString($c.Request.Url.AbsolutePath).TrimStart("/")
  if ($ruta -eq "" -or $ruta -eq "app") {
    $c.Response.StatusCode = 302
    $c.Response.RedirectLocation = "/app/" + $c.Request.Url.Query
    $c.Response.Close()
    continue
  }
  if ($ruta.EndsWith("/")) { $ruta += "index.html" }
  $archivo = [IO.Path]::GetFullPath((Join-Path $raiz $ruta))
  if ($archivo.StartsWith($raiz) -and (Test-Path $archivo -PathType Leaf)) {
    $bytes = [IO.File]::ReadAllBytes($archivo)
    $ext = [IO.Path]::GetExtension($archivo)
    if ($tipos.ContainsKey($ext)) { $c.Response.ContentType = $tipos[$ext] }
    $c.Response.Headers.Add("Cache-Control", "no-store")
    $c.Response.OutputStream.Write($bytes, 0, $bytes.Length)
  } else {
    $c.Response.StatusCode = 404
  }
  $c.Response.Close()
}

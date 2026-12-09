"""
Vigía · comprobación cruzada (opcional).

Corre models/vigia.onnx (el mismo archivo que carga la app) con el GFS que baja el script
OFICIAL gfs_forecast.py y muestra los valores de algunas celdas. Sirve para comparar, a la
misma hora, con lo que enseña la ficha de la app («Este punto, a la hora del mapa»).

    pip install numpy requests onnxruntime
    python app/comprobar_modelo.py                  # hora actual
    python app/comprobar_modelo.py --hora 2026120818   # una hora UTC concreta

Las dos rutas bajan el GFS por separado: si entre una y otra Open-Meteo publicó una corrida
nueva del GFS, los valores pueden diferir. Compara dentro de la misma hora de descarga.
"""
import argparse
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort

from gfs_forecast import get_gfs_forecast

RAIZ = Path(__file__).resolve().parent.parent
LUGARES = {"Huaraz": (-9.5278, -77.5278), "Carhuaz": (-9.2816, -77.6458), "Sihuas": (-8.5544, -77.6306)}


def ventanas(X, offs):
    """Ventana [t+o para o en offs] por hora, como la app y el notebook: si la hora t+o no está
    en la descarga (antes del inicio o después del final), se pone la hora t en su lugar."""
    n = len(X)
    idx = np.arange(n)
    return np.stack([X[np.where((idx + o >= 0) & (idx + o < n), idx + o, idx)] for o in offs], axis=1)


def main():
    ap = argparse.ArgumentParser(description="Compara el modelo de Vigía con la app")
    ap.add_argument("--hora", help="hora UTC en formato YYYYMMDDHH (por defecto, la actual)")
    a = ap.parse_args()

    meta = json.loads((RAIZ / "models" / "vigia.json").read_text(encoding="utf-8"))
    ruta = RAIZ / "models" / meta["archivo"]
    huella = hashlib.sha256(ruta.read_bytes()).hexdigest()
    if huella != meta["sha256"]:
        raise SystemExit("models/vigia.onnx no es el archivo que exportó el notebook (la huella no coincide).")

    offs = meta.get("offsets", [-2, -1, 0])                         # horas de la ventana: t + offset
    X, t = get_gfs_forecast(forecast_hours=48 + max(max(offs), 0), past_hours=3)   # mismo contrato que la app
    Xw = ventanas(X, offs)                                          # (H, K, 17, 13, 4), K = len(offsets)
    horas = np.array([int(s[-2:]) for s in t], dtype=np.int64)
    ses = ort.InferenceSession(str(ruta), providers=["CPUExecutionProvider"])
    Y = ses.run([meta["salida"]], {meta["entradas"]["x"]: Xw.astype(np.float32), meta["entradas"]["hora"]: horas})[0]
    assert Y.shape[1:] == (70, 35, 4), Y.shape

    hora = a.hora or datetime.now(timezone.utc).strftime("%Y%m%d%H")
    if hora not in set(t):
        raise SystemExit(f"La hora {hora} no está en la descarga ({t[0]} a {t[-1]} UTC).")
    k = list(t).index(hora)
    lima = (datetime.strptime(hora, "%Y%m%d%H") - timedelta(hours=5)).strftime("%d/%m %H:00")
    wlat, wlon = np.array(meta["wrf_lats"]), np.array(meta["wrf_lons"])
    print(f"Modelo: {meta['nombre']} · pesos {huella[:8]} · hora {hora} UTC ({lima} en Lima)")
    for nombre, (lat, lon) in LUGARES.items():
        j, i = int(np.abs(wlat - lat).argmin()), int(np.abs(wlon - lon).argmin())    # celda del centro más cercano
        rh, tk, u, v = Y[k, j, i]
        print(f"  {nombre:<8} celda fila {j}, columna {i} · {tk - 273.15:5.1f} °C · {rh:3.0f} % · {np.hypot(u, v) * 3.6:3.0f} km/h")


if __name__ == "__main__":
    main()

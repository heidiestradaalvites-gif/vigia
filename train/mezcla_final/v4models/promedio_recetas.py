# Ensamble de Kaggle (v4) en las 792 horas del test: promedio simple de las 4 recetas (cada una ya es el promedio de sus 3 redes).
# Entrada: v4_receta0.npy, v4_receta1.npy, v4_receta3.npy, v4_receta4.npy (los escribe v4infer.py en esta carpeta).
# Salida: v4_ens.npy, que usa make_v413b.py. (Reconstruido: el archivo original se hizo en una línea de consola;
# este promedio coincide con él hasta 3e-5, el redondeo de float32.)
import numpy as np
R = [np.load(f'v4_receta{i}.npy').astype(np.float64) for i in (0, 1, 3, 4)]
P = sum(R) / 4; P[..., 0] = P[..., 0].clip(0, 100)
np.save('v4_ens.npy', P.astype(np.float32)); print('v4_ens.npy', P.shape)

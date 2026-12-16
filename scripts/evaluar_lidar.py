"""Evaluación a posteriori: error de la odometría y del scan matching.

La pose real del simulador (columnas gt_*) se usa SOLO aquí, después del
experimento, como referencia para medir errores. El robot no la ha usado.

    python -m scripts.evaluar_lidar resultados/lidar/casa_sm_300s [otra_carpeta ...]

Para cada carpeta genera ``error_pose.png``, ``mapas_comparados.png`` (el
mismo conjunto de escaneos integrado con la odometría, con la pose corregida
y con la pose real) y ``evaluacion.json``.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .fronteras import dilatar
from .mapa_lidar import MapaLidar


def leer_csv(ruta):
    with open(ruta, newline='') as f:
        filas = list(csv.DictReader(f))
    col = lambda k: np.array([float(r[k]) for r in filas])
    d = {k: col(k) for k in ('t', 'x_odo', 'y_odo', 'th_odo', 'x', 'y', 'th',
                              'gt_x', 'gt_y', 'gt_th')}
    # Si la simulación se para a mano, el bucle aún registra algunas filas con
    # el tiempo congelado y la pose real ya reiniciada: se descartan.
    salto = np.hypot(np.diff(d['gt_x']), np.diff(d['gt_y'])) > 1.0   # pose reiniciada
    parado = np.nonzero((np.diff(d['t']) <= 0) | salto)[0]
    if len(parado):
        n = int(parado[0]) + 1
        d = {k: v[:n] for k, v in d.items()}
    # La pose estimada está en el marco del mapa, que puede estar girado
    # respecto al odométrico para dejar las paredes rectas: deshacer ese giro.
    resumen = Path(ruta).with_name('resumen.json')
    g = json.loads(resumen.read_text()).get('giro_inicial_mapa_rad', 0.0) if resumen.exists() else 0.0
    if g:
        c, s = math.cos(-g), math.sin(-g)
        d['x'], d['y'] = c * d['x'] - s * d['y'], s * d['x'] + c * d['y']
        d['th'] = np.arctan2(np.sin(d['th'] - g), np.cos(d['th'] - g))
    return d


def origen_odometrico(d):
    """Pose real (mundo) del origen del marco odométrico.

    La primera fila ya lleva un ciclo de movimiento (la odometría no vale 0),
    así que el origen es la pose real de esa fila "deshaciendo" la pose
    odométrica de esa misma fila. Antes se usaba directamente gt[0], lo que
    metía un giro constante de unos grados en toda la comparación."""
    th0 = d['gt_th'][0] - d['th_odo'][0]
    c, s = math.cos(th0), math.sin(th0)
    x0 = d['gt_x'][0] - (c * d['x_odo'][0] - s * d['y_odo'][0])
    y0 = d['gt_y'][0] - (s * d['x_odo'][0] + c * d['y_odo'][0])
    return x0, y0, th0


def al_mundo(d, pref):
    """Pasa una trayectoria del marco odométrico al mundo usando la pose real
    del origen. Es la única forma de comparar ambos marcos."""
    x0, y0, th0 = origen_odometrico(d)
    c, s = math.cos(th0), math.sin(th0)
    x, y, th = d[f'x{pref}'], d[f'y{pref}'], d[f'th{pref}']
    return x0 + c * x - s * y, y0 + s * x + c * y, np.arctan2(np.sin(th + th0), np.cos(th + th0))


def errores(d, pref):
    x, y, th = al_mundo(d, pref)
    ep = np.hypot(x - d['gt_x'], y - d['gt_y'])
    et = np.degrees(np.abs(np.arctan2(np.sin(th - d['gt_th']), np.cos(th - d['gt_th']))))
    return ep, et


def reconstruir(carpeta, d, poses, res=0.05):
    """Integra los escaneos guardados con una serie de poses (marco odométrico)."""
    z = np.load(carpeta / 'escaneos.npz')
    pts, idx, origen = z['puntos'], z['indices'], z['origen_lidar']
    m = MapaLidar(resolucion=res)
    for i in range(min(len(idx) - 1, len(poses))):
        m.integrar_escaneo(poses[i], origen, pts[idx[i]:idx[i + 1]], alcance=5.0, paso=2)
    return m


def recorte(m, margen=8):
    f, c = np.nonzero(m.observadas)
    return slice(max(f.min() - margen, 0), f.max() + margen), slice(max(c.min() - margen, 0), c.max() + margen)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('carpetas', type=Path, nargs='+')
    a = ap.parse_args()
    for carpeta in a.carpetas:
        d = leer_csv(carpeta / 'trayectoria.csv')
        ep_o, et_o = errores(d, '_odo')
        ep_e, et_e = errores(d, '')
        res = {
            'odometria': {'error_final_m': round(float(ep_o[-1]), 3),
                          'error_medio_m': round(float(ep_o.mean()), 3),
                          'error_max_m': round(float(ep_o.max()), 3),
                          'error_final_grados': round(float(et_o[-1]), 2)},
            'estimada': {'error_final_m': round(float(ep_e[-1]), 3),
                         'error_medio_m': round(float(ep_e.mean()), 3),
                         'error_max_m': round(float(ep_e.max()), 3),
                         'error_final_grados': round(float(et_e[-1]), 2)},
        }
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        ax[0].plot(d['t'], ep_o, label='Solo odometría')
        ax[0].plot(d['t'], ep_e, label='Pose estimada (scan matching)')
        ax[0].set(xlabel='t (s)', ylabel='Error de posición (m)')
        ax[1].plot(d['t'], et_o, label='Solo odometría')
        ax[1].plot(d['t'], et_e, label='Pose estimada (scan matching)')
        ax[1].set(xlabel='t (s)', ylabel='Error de orientación (°)')
        for x in ax:
            x.grid(alpha=.3)
            x.legend()
        fig.tight_layout()
        fig.savefig(carpeta / 'error_pose.png', dpi=150, bbox_inches='tight', pad_inches=0.15)
        plt.close(fig)

        if (carpeta / 'escaneos.npz').exists():
            # Pose real expresada en el marco odométrico (para el mapa de referencia).
            x0, y0, th0 = origen_odometrico(d)
            c, s = math.cos(th0), math.sin(th0)
            dx, dy = d['gt_x'] - x0, d['gt_y'] - y0
            gt_odo = np.column_stack((c * dx + s * dy, -s * dx + c * dy, d['gt_th'] - th0))
            fuentes = {
                'Solo odometría': np.column_stack((d['x_odo'], d['y_odo'], d['th_odo'])),
                'Scan matching': np.column_stack((d['x'], d['y'], d['th'])),
                'Pose real (referencia)': gt_odo,
            }
            mapas = {k: reconstruir(carpeta, d, v) for k, v in fuentes.items()}
            ref = mapas['Pose real (referencia)']
            sf, sc = recorte(ref, 30)
            occ_ref = ref.probabilidades()[sf, sc] >= .65
            # Tolerancia de 1 celda (5 cm): una pared desplazada media celda
            # no debería contar como fallo.
            occ_ref_t = dilatar(occ_ref, 1.5)
            fig, ax = plt.subplots(1, 3, figsize=(15, 5))
            for x, (nombre, m) in zip(ax, mapas.items()):
                p = m.probabilidades()[sf, sc]
                img = np.where(m.observadas[sf, sc], 1 - p, 0.5)
                x.imshow(img, cmap='gray', origin='lower', vmin=0, vmax=1)
                occ = p >= .65
                # Coincidencia de paredes con el mapa de referencia (índice de Jaccard).
                # Precisión: paredes del mapa que están (±5 cm) donde hay pared
                # real; exhaustividad: paredes reales que el mapa tiene (±5 cm).
                prec = (occ & occ_ref_t).sum() / max(occ.sum(), 1)
                rec = (dilatar(occ, 1.5) & occ_ref).sum() / max(occ_ref.sum(), 1)
                jac = 2 * prec * rec / max(prec + rec, 1e-9)       # F1
                x.set_title(f'{nombre}\nparedes coincidentes (F1, ±5 cm): {100 * jac:.0f} %')
                x.axis('off')
                res.setdefault('f1_paredes_5cm', {})[nombre] = round(float(jac), 3)
            fig.tight_layout()
            fig.savefig(carpeta / 'mapas_comparados.png', dpi=150, bbox_inches='tight', pad_inches=0.15)
            plt.close(fig)
        (carpeta / 'evaluacion.json').write_text(json.dumps(res, indent=2) + '\n')
        print(carpeta, json.dumps(res, indent=2))


if __name__ == '__main__':
    main()

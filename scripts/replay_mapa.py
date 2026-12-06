"""Construye un mapa aproximado desde un CSV de la práctica 1."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from .controladores import ANGULOS_SONAR
    from .mapa_ocupacion import MapaOcupacion
else:
    from controladores import ANGULOS_SONAR
    from mapa_ocupacion import MapaOcupacion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--salida', type=Path, required=True)
    parser.add_argument('--resolucion', type=float, default=0.05)
    args = parser.parse_args()
    mapa = MapaOcupacion(resolucion=args.resolucion)
    trayectoria = []
    with args.csv.open(newline='') as f:
        for r in csv.DictReader(f):
            pose = tuple(float(r[k]) for k in ('x_odo', 'y_odo', 'th_odo'))
            d = [float(r[f's{i}']) for i in range(16)]
            mapa.actualizar(pose, d, ANGULOS_SONAR)
            trayectoria.append(pose[:2])
    if not trayectoria:
        parser.error('CSV vacío')
    mapa.guardar(args.salida)
    p = mapa.probabilidades()
    fig, ax = plt.subplots(figsize=(9, 7))
    ox, oy = mapa.origen
    ax.imshow(p, cmap='gray_r', vmin=0, vmax=1, origin='lower',
              interpolation='nearest', extent=(ox, ox+mapa.ancho*mapa.resolucion,
                                               oy, oy+mapa.alto*mapa.resolucion))
    tr = np.asarray(trayectoria)
    ax.plot(*tr.T, linewidth=1, label='Trayectoria odométrica')
    ax.scatter(*tr[0], marker='o', label='Inicio', s=28)
    ax.scatter(*tr[-1], marker='x', label='Fin', s=36)
    filas, cols = np.where(mapa.observadas)
    if len(cols):
        ax.set_xlim(ox+cols.min()*mapa.resolucion-0.4, ox+(cols.max()+1)*mapa.resolucion+0.4)
        ax.set_ylim(oy+filas.min()*mapa.resolucion-0.4, oy+(filas.max()+1)*mapa.resolucion+0.4)
    ax.set(xlabel='x odométrico (m)', ylabel='y odométrico (m)',
           title=f'Mapa preliminar P1 — {args.csv.stem}')
    ax.legend(loc='best')
    fig.tight_layout()
    fig.savefig(args.salida/'vista_mapa.png', dpi=160)
    plt.close(fig)
    print(f'Barridos: {len(trayectoria)}')
    for etiqueta, mascara in [('Observadas', mapa.observadas), ('Libres (P ≤ 0.35)', p <= .35),
                               ('Ocupadas (P ≥ 0.65)', p >= .65)]:
        n = np.count_nonzero(mascara)
        print(f'{etiqueta}: {n} celdas, {n*mapa.resolucion**2:.2f} m²')
    print(f'Mapa guardado en {args.salida}')


if __name__ == '__main__':
    main()

'''
graficas.py

Dibuja la trayectoria de una o varias pruebas guardadas por experimento.py.

Ejemplos (desde la raíz del repo):
    python scripts\\graficas.py resultados\\simple_original_181500.csv
    python scripts\\graficas.py resultados\\simple_*.csv --salida comparacion_simple.png
'''

import argparse
import csv
import glob

import matplotlib.pyplot as plt

from controladores import alinear_odometria


def leer(fichero):
    xs, ys, ex, ey, odo = [], [], [], [], []
    with open(fichero) as f:
        for fila in csv.DictReader(f):
            xs.append(float(fila['x']))
            ys.append(float(fila['y']))
            if 'x_odo' in fila:
                odo.append((float(fila['x_odo']), float(fila['y_odo'])))
            if fila['escapando'] == '1':
                ex.append(float(fila['x']))
                ey.append(float(fila['y']))
    return xs, ys, ex, ey, odo


def main():
    p = argparse.ArgumentParser()
    p.add_argument('ficheros', nargs='+')
    p.add_argument('--salida', default=None, help='guardar PNG en vez de mostrar')
    p.add_argument('--odometria', action='store_true',
                   help='dibuja también la trayectoria estimada por odometría (discontinua)')
    args = p.parse_args()

    ficheros = []
    for patron in args.ficheros:          # en Windows el * no se expande solo
        ficheros += glob.glob(patron) or [patron]

    fig, ax = plt.subplots(figsize=(7, 7))
    for fichero in ficheros:
        xs, ys, ex, ey, odo = leer(fichero)
        etiqueta = fichero.replace('\\', '/').split('/')[-1].replace('.csv', '')
        linea, = ax.plot(xs, ys, linewidth=1, label=etiqueta)
        if args.odometria and odo:
            al = alinear_odometria(list(zip(xs, ys)), odo)
            ax.plot([p[0] for p in al], [p[1] for p in al], '--', linewidth=1,
                    color=linea.get_color(), label=etiqueta + ' (odometría)')
        ax.plot(xs[0], ys[0], 'go')                      # inicio
        ax.plot(xs[-1], ys[-1], 'rx')                    # fin
        if ex:
            ax.scatter(ex, ey, s=6, c='red', zorder=3)   # maniobras de escape
    ax.set_aspect('equal')
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    titulo = 'Trayectoria real del Pioneer P3DX (verde = inicio, x = fin, rojo = escape)'
    if args.odometria:
        titulo = 'Real (continua) frente a odometría (discontinua)'
    ax.set_title(titulo)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    if args.salida:
        fig.savefig(args.salida, dpi=150, bbox_inches='tight')
        print('guardado', args.salida)
    else:
        plt.show()


if __name__ == '__main__':
    main()

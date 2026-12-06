'''
experimento.py

Ejecuta un controlador durante un tiempo fijo, guarda la trayectoria en
resultados/<nombre>.csv y añade una línea de resumen a resultados/resumen.csv.

El robot solo usa sus sensores: los 16 sonares y los encoders de las ruedas
(odometría). La posición real del simulador (sim.getObjectPosition) se lee
ÚNICAMENTE para evaluar las pruebas (métricas y gráficas); ningún controlador
ni la maniobra de escape la utilizan.

Ejemplos (desde la raíz del repo, con la escena abierta en CoppeliaSim):
    python scripts\\experimento.py --controlador original --escena simple
    python scripts\\experimento.py --controlador reglas --escena simple
    python scripts\\experimento.py --controlador reglas --sin-escape --escena simple
    python scripts\\experimento.py --controlador potencial --v-base 2.0 --escena laberinto
'''

import argparse
import csv
import math
import os
import time

from core import Coppelia
from core import P3DX

import controladores as ctl

UMBRAL_CASI_CHOQUE = 0.08   # m: lectura por debajo de esto = casi choque
TAM_CELDA = 0.25            # m: tamaño de celda para medir la cobertura


def crear_controlador(args):
    if args.controlador == 'original':
        return ctl.avoid_original
    if args.controlador == 'reglas':
        return ctl.ReglasMejoradas(v_base=args.v_base, umbral_frente=args.umbral)
    if args.controlador == 'braitenberg':
        return ctl.Braitenberg(v_base=args.v_base)
    if args.controlador == 'potencial':
        return ctl.CamposPotencial(v_base=args.v_base, d0=args.umbral)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--controlador', default='reglas',
                   choices=['original', 'reglas', 'braitenberg', 'potencial'])
    p.add_argument('--escena', default='simple', help='etiqueta para los resultados')
    p.add_argument('--duracion', type=float, default=120.0, help='segundos de simulación')
    p.add_argument('--v-base', type=float, default=1.5, help='velocidad base (rad/s)')
    p.add_argument('--umbral', type=float, default=0.35,
                   help='reglas: umbral frontal / potencial: distancia de influencia')
    p.add_argument('--sin-escape', action='store_true', help='desactiva la maniobra de escape')
    args = p.parse_args()

    controlador = crear_controlador(args)
    escape = None if (args.sin_escape or args.controlador == 'original') else ctl.Escape()

    coppelia = Coppelia()
    sim = coppelia.sim
    robot = P3DX(sim, 'PioneerP3DX')
    h_robot = sim.getObject('/PioneerP3DX')   # solo para evaluación

    os.makedirs('resultados', exist_ok=True)
    nombre = '{}_{}{}_{}'.format(args.escena, args.controlador,
                                 '_sinescape' if args.sin_escape else '',
                                 time.strftime('%H%M%S'))
    fichero = open(os.path.join('resultados', nombre + '.csv'), 'w', newline='')
    log = csv.writer(fichero)
    log.writerow(['t', 'x', 'y', 'x_odo', 'y_odo', 'th_odo',
                  'w_r', 'w_l', 'd_min', 'escapando'] +
                 [f's{i}' for i in range(16)])

    distancia, casi_choques, suma_dmin, pasos = 0.0, 0, 0.0, 0
    celdas = set()
    x_ant = y_ant = None
    cerca_antes = False
    tray_real, tray_odo = [], []

    coppelia.start_simulation()
    odometria = ctl.Odometria(sim, robot.left_motor, robot.right_motor)
    print(f'*** ejecutando {nombre} durante {args.duracion:.0f} s de simulación')
    while coppelia.is_running():
        t = sim.getSimulationTime()
        if t >= args.duracion:
            break
        # --- percepción: sonares + odometría (lo único que usa el robot) ---
        d = robot.get_sonar()
        x_odo, y_odo, th_odo = odometria.actualizar()

        # --- decisión y acción ---
        w = escape.actualizar(t, x_odo, y_odo, d) if escape else None
        escapando = w is not None
        if w is None:
            w = controlador(d)
        robot.set_wheel_velocities(*w)

        # --- métricas (posición real del simulador: SOLO para evaluar) ---
        x, y, _ = sim.getObjectPosition(h_robot, sim.handle_world)
        tray_real.append((x, y))
        tray_odo.append((x_odo, y_odo))
        d_min = min(d)
        cerca = d_min < UMBRAL_CASI_CHOQUE
        if cerca and not cerca_antes:
            casi_choques += 1
        cerca_antes = cerca
        if x_ant is not None:
            distancia += math.hypot(x - x_ant, y - y_ant)
        x_ant, y_ant = x, y
        celdas.add((int(x // TAM_CELDA), int(y // TAM_CELDA)))
        suma_dmin += d_min
        pasos += 1
        log.writerow([f'{t:.3f}', f'{x:.4f}', f'{y:.4f}',
                      f'{x_odo:.4f}', f'{y_odo:.4f}', f'{th_odo:.4f}',
                      f'{w[0]:.3f}', f'{w[1]:.3f}',
                      f'{d_min:.3f}', int(escapando)] + [f'{v:.3f}' for v in d])

    coppelia.stop_simulation()
    fichero.close()

    # Error de la odometría al final de la prueba (deriva acumulada)
    odo_alineada = ctl.alinear_odometria(tray_real, tray_odo)
    if odo_alineada:
        (xr, yr), (xo, yo) = tray_real[-1], odo_alineada[-1]
        error_odo = math.hypot(xr - xo, yr - yo)
    else:
        error_odo = 0.0

    resumen = {
        'prueba': nombre,
        'escena': args.escena,
        'controlador': args.controlador,
        'escape': 'no' if escape is None else 'si',
        'v_base': args.v_base,
        'umbral': args.umbral,
        'duracion_s': round(t, 1),
        'distancia_m': round(distancia, 2),
        'celdas_visitadas': len(celdas),
        'casi_choques': casi_choques,
        'atascos': escape.num_atascos if escape else '-',
        'd_min_media_m': round(suma_dmin / max(pasos, 1), 3),
        'dist_odometria_m': round(odometria.distancia, 2),
        'error_odometria_final_m': round(error_odo, 2),
    }
    ruta_resumen = os.path.join('resultados', 'resumen.csv')
    nuevo = not os.path.exists(ruta_resumen)
    with open(ruta_resumen, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(resumen))
        if nuevo:
            w.writeheader()
        w.writerow(resumen)

    print('\n*** RESUMEN')
    for k, v in resumen.items():
        print(f'  {k:18s} {v}')


if __name__ == '__main__':
    main()

"""Prueba de integración sin CoppeliaSim: explora una casa sintética.

Ejecuta exactamente el mismo ``Explorador`` que ``explorar_lidar.py``, con
una cinemática diferencial simple y odometría con error sistemático, y guarda
los mismos ficheros de salida (sirven para probar ``secuencia_mapa.py`` y
``evaluar_lidar.py``).

    python -m tests.sim_exploracion --salida /tmp/sim_casa [--sin-correccion]
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.explorador import Explorador
from scripts.explorar_lidar import foto_mapa, guardar_resultados, meta_foto
from scripts.fronteras import PlanificadorFronteras
from scripts.mapa_lidar import MapaLidar
from scripts.navegacion import DIST_RUEDAS, RADIO_RUEDA, SeguidorCamino
from scripts.scan_matching import CorrectorScanMatching
from scripts import plano_casa
from tests.mundo2d import Mundo2D, desde_plano


def casa():
    """Casa sencilla de prueba: pasillo y cuatro habitaciones (puertas de 0.9 m)."""
    m = Mundo2D(ancho=12, alto=9, origen=(-6, -4.5))
    m.pared(-5, -3.5, 5, -3.5)
    m.pared(-5, 3.5, 5, 3.5)
    m.pared(-5, -3.5, -5, 3.5)
    m.pared(5, -3.5, 5, 3.5)
    for y in (0.6, -0.6):                      # paredes del pasillo con puertas
        s = 1 if y > 0 else -1
        puertas = [(-2.9, -2.0), (2.0, 2.9)] if s > 0 else [(-3.6, -2.7), (1.0, 1.9)]
        x = -5
        for a, b in puertas:
            m.pared(x, y, a, y)
            x = b
        m.pared(x, y, 5, y)
    m.pared(0, 0.6, 0, 3.5)                    # tabique entre habitaciones de arriba
    m.pared(-1.5, -0.6, -1.5, -3.5)            # tabique entre habitaciones de abajo
    m.pared(2.8, -2.0, 4.2, -2.0, grosor=0.6)  # "mueble" que genera huecos engañosos
    return m


def solape(mundo, x, y, radio=0.22):
    """Celdas de pared dentro del círculo del robot (el P3DX mide 0.45 x 0.38 m)."""
    c = int((x - mundo.origen[0]) / mundo.res)
    f = int((y - mundo.origen[1]) / mundo.res)
    r = int(radio / mundo.res)
    ventana = mundo.ocupado[max(f - r, 0):f + r + 1, max(c - r, 0):c + r + 1]
    ff, cc = np.ogrid[:ventana.shape[0], :ventana.shape[1]]
    f0, c0 = min(f, r), min(c, r)
    return int((ventana & ((ff - f0) ** 2 + (cc - c0) ** 2 <= r * r)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--duracion', type=float, default=400)
    ap.add_argument('--dt', type=float, default=0.1)
    ap.add_argument('--sin-correccion', action='store_true')
    ap.add_argument('--error-odo', type=float, default=0.005,
                    help='Diferencia relativa de radio entre ruedas (deriva)')
    ap.add_argument('--semilla', type=int, default=0)
    ap.add_argument('--plano', choices=('casa7', 'casa4'), default='casa7',
                    help='casa7 = escenario_casa (7 habitaciones); casa4 = prueba simple')
    ap.add_argument('--salida', type=Path, required=True)
    a = ap.parse_args()
    a.salida.mkdir(parents=True, exist_ok=True)

    if a.plano == 'casa7':
        mundo = desde_plano(plano_casa.rectangulos(), plano_casa.LIMITES)
        real = np.array(plano_casa.INICIO_ROBOT, float)
    else:
        mundo = casa()
        real = np.array([-4.0, 0.0, 0.0])      # pose real (mundo)
    inicio = real.copy()
    odo = np.zeros(3)                          # odometría (marco inicial)
    np.random.seed(a.semilla)
    escala_der, escala_izq = 1 + a.error_odo / 2, 1 - a.error_odo / 2   # radios mal calibrados

    mapa = MapaLidar(resolucion=0.05, ancho_m=30, alto_m=30)
    planif = PlanificadorFronteras(mapa)
    corrector = None if a.sin_correccion else CorrectorScanMatching(mapa)
    exp = Explorador(mapa, planif, SeguidorCamino(), corrector, alcance=5.0,
                     apertura=math.radians(240))
    w_r = w_l = 0.0
    fotos, meta, escaneos, idx = [], [], [], [0]
    t_calc, choques = [], 0
    t = 0.0
    with (a.salida / 'trayectoria.csv').open('w', newline='') as f:
        log = csv.writer(f)
        log.writerow(['t', 'x_odo', 'y_odo', 'th_odo', 'x', 'y', 'th', 'gt_x', 'gt_y', 'gt_th', 'estado'])
        while t < a.duracion:
            # Cinemática real con las velocidades del ciclo anterior.
            vr, vl = w_r * RADIO_RUEDA, w_l * RADIO_RUEDA
            v, w = (vr + vl) / 2, (vr - vl) / DIST_RUEDAS
            nx = real[0] + v * a.dt * math.cos(real[2])
            ny = real[1] + v * a.dt * math.sin(real[2])
            nuevo_solape = solape(mundo, nx, ny)
            if nuevo_solape == 0 or nuevo_solape < solape(mundo, real[0], real[1]):
                real[:2] = nx, ny
            else:
                choques += 1
                # Bloqueado: no avanza, pero sí puede girar sobre sí mismo.
                v = 0.0
                vr, vl = w * DIST_RUEDAS / 2, -w * DIST_RUEDAS / 2
            real[2] = math.atan2(math.sin(real[2] + w * a.dt), math.cos(real[2] + w * a.dt))
            # Odometría: encoders con radios mal calibrados (+ ruido pequeño).
            vr_o = vr * escala_der * (1 + np.random.normal(0, 0.01))
            vl_o = vl * escala_izq * (1 + np.random.normal(0, 0.01))
            vo, wo = (vr_o + vl_o) / 2, (vr_o - vl_o) / DIST_RUEDAS
            odo[0] += vo * a.dt * math.cos(odo[2] + wo * a.dt / 2)
            odo[1] += vo * a.dt * math.sin(odo[2] + wo * a.dt / 2)
            odo[2] = math.atan2(math.sin(odo[2] + wo * a.dt), math.cos(odo[2] + wo * a.dt))

            puntos = mundo.escanear(tuple(real), n=240)
            reloj = time.perf_counter()
            w_r, w_l, pose = exp.ciclo(t, tuple(odo), puntos)
            t_calc.append(time.perf_counter() - reloj)
            log.writerow([f'{t:.2f}', *odo.round(4), *np.round(pose, 4), *real.round(4), exp.seguidor.estado])
            escaneos.append(puntos.astype(np.float32))
            idx.append(idx[-1] + len(puntos))
            if len(fotos) <= t / 2.0:
                fotos.append(foto_mapa(mapa))
                meta.append(meta_foto(t, pose, exp.objetivo, planif))
            if exp.terminado:
                break
            t += a.dt
    args = SimpleNamespace(salida=a.salida, escena='casa_sintetica', resolucion=0.05,
                           paso_rayos=2, v_max=0.25, d0=3.0, w_dir=0.5, g_rincon=0.5,
                           w_visitas=0.3)
    guardar_resultados(args, mapa, exp, fotos, meta, escaneos, idx, np.zeros(2), t_calc,
                       len(t_calc), t, 'exploracion_completa' if exp.terminado else 'duracion',
                       0.0)
    for e in exp.eventos:
        print(*e)
    extra = {'choques_simulados': choques, 'pose_inicial_mundo': inicio.tolist()}
    (a.salida / 'sim_extra.json').write_text(json.dumps(extra) + '\n')
    print(extra)


if __name__ == '__main__':
    main()

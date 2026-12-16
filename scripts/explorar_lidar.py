"""Exploración autónoma con LiDAR en tiempo real (sin step-by-step).

Bucle (la simulación corre libre; el robot NO espera a los cálculos):
    encoders -> odometría -> LiDAR -> scan matching -> mapa -> fronteras
    -> seguimiento de camino + capa reactiva -> velocidades de las ruedas

La pose del simulador se registra en columnas ``gt_*`` SOLO para evaluar el
error a posteriori (``evaluar_lidar.py``); el robot nunca la usa.

Ejemplo (desde la raíz del repo, con la escena ya abierta en CoppeliaSim):
    python -m scripts.explorar_lidar --escena casa --duracion 300 \
        --salida resultados/lidar/casa_sm_300s
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np

from .controladores import Odometria
from .explorador import Explorador
from .fronteras import PlanificadorFronteras
from .lidar_sensor import LidarPlanar, marco_cinematico
from .mapa_lidar import MapaLidar
from .navegacion import SeguidorCamino
from .scan_matching import CorrectorScanMatching


class PoseReal:
    """Pose del marco cinemático en el mundo. SOLO PARA EVALUACIÓN."""

    def __init__(self, sim, robot, robot_id='PioneerP3DX'):
        self.sim = sim
        self.base, self.rot, self.origen = marco_cinematico(sim, robot, robot_id)

    def leer(self):
        m = np.asarray(self.sim.getObjectMatrix(self.base, -1), float).reshape(3, 4)
        p = m[:, :3] @ self.origen + m[:, 3]
        eje_x = m[:, :3] @ self.rot[0]
        return float(p[0]), float(p[1]), math.atan2(eje_x[1], eje_x[0])


def argumentos():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--escena', default='casa', help='Etiqueta (la escena se abre a mano)')
    ap.add_argument('--duracion', type=float, default=300.0, help='Segundos de simulación')
    ap.add_argument('--resolucion', type=float, default=0.05)
    ap.add_argument('--tam-mapa', type=float, default=30.0, help='Lado del mapa (m)')
    ap.add_argument('--alcance', type=float, default=5.0, help='Alcance útil del LiDAR (m)')
    ap.add_argument('--apertura', type=float, default=240.0,
                    help='Apertura del LiDAR en grados (Hokuyo URG-04LX: 240)')
    ap.add_argument('--formato-lidar', choices=('rangos', 'xyz'), default='rangos',
                    help='rangos = una distancia por rayo (Hokuyo del profesor)')
    ap.add_argument('--invertir-lidar', action='store_true',
                    help='Si diag_lidar muestra izquierda y derecha cambiadas')
    ap.add_argument('--paso-rayos', type=int, default=2, help='Usar 1 de cada N rayos en el mapa')
    ap.add_argument('--marco-lidar', choices=('sensor', 'mundo'), default='sensor',
                    help='Marco de lidarData (lo indica diag_lidar.py)')
    ap.add_argument('--sin-correccion', action='store_true',
                    help='Desactiva el scan matching (solo odometría)')
    ap.add_argument('--v-max', type=float, default=0.25, help='m/s')
    ap.add_argument('--replan', type=float, default=3.0, help='Segundos entre replanificaciones')
    ap.add_argument('--d0', type=float, default=3.0,
                    help='Distancia (m) a la que la utilidad de una frontera se reduce a la mitad')
    ap.add_argument('--w-dir', type=float, default=0.5,
                    help='Premio a las fronteras que quedan de frente')
    ap.add_argument('--g-rincon', type=float, default=0.5,
                    help='Fronteras con menos de estos m² por descubrir se ignoran')
    ap.add_argument('--w-visitas', type=float, default=0.3)
    ap.add_argument('--foto-cada', type=float, default=2.0,
                    help='Segundos entre fotogramas guardados para secuencia_mapa.py (0 = ninguno)')
    ap.add_argument('--sin-manhattan', action='store_true',
                    help='No usar la dirección de las paredes para corregir la orientación')
    ap.add_argument('--sin-autocalibrar', action='store_true',
                    help='No autocalibrar el factor de giro de los encoders')
    ap.add_argument('--sin-tiempo-real', action='store_true',
                    help='No activar el modo "real-time" de Coppelia (la simulación '
                         'iría más rápida que el reloj, ~4x en vuestro equipo)')
    ap.add_argument('--sin-escaneos', action='store_true',
                    help='No guardar los escaneos (impide reconstruir mapas a posteriori)')
    ap.add_argument('--salida', type=Path, required=True)
    return ap.parse_args()


def main():
    from core import Coppelia, P3DX

    a = argumentos()
    a.salida.mkdir(parents=True, exist_ok=True)
    mapa = MapaLidar(resolucion=a.resolucion, ancho_m=a.tam_mapa, alto_m=a.tam_mapa)
    planif = PlanificadorFronteras(mapa, d0=a.d0, w_dir=a.w_dir, g_rincon=a.g_rincon,
                                   w_visitas=a.w_visitas)
    corrector = None if a.sin_correccion else CorrectorScanMatching(
        mapa, manhattan=not a.sin_manhattan, autocalibrar=not a.sin_autocalibrar)

    coppelia = Coppelia()
    sim = coppelia.sim
    if sim.getSimulationState() != sim.simulation_stopped:
        raise RuntimeError('Detén la simulación antes de lanzar el experimento')
    robot = P3DX(sim, 'PioneerP3DX', use_lidar=True)
    lidar = LidarPlanar(sim, robot, alcance=a.alcance, marco=a.marco_lidar,
                        formato=a.formato_lidar, apertura=math.radians(a.apertura),
                        invertir=a.invertir_lidar)
    real = PoseReal(sim, robot)
    explorador = Explorador(mapa, planif, SeguidorCamino(v_max=a.v_max), corrector,
                            origen_lidar=lidar.origen_xy, alcance=a.alcance,
                            apertura=math.radians(a.apertura) if a.apertura else None,
                            paso_rayos=a.paso_rayos, replan=a.replan)
    sim.setStepping(False)          # tiempo real: el simulador no espera al cliente
    if not a.sin_tiempo_real:
        # Modo real-time de Coppelia: 1 s simulado = 1 s de reloj, como un robot
        # real. Sin él la simulación corre ~4x y el controlador "ve" menos ciclos.
        try:
            sim.setBoolParam(sim.boolparam_realtime_simulation, True)
        except Exception as e:
            print('No se pudo activar el modo tiempo real:', e)

    fotos, fotos_meta = [], []
    escaneos, idx_escaneos = [], [0]
    ciclos, t_calc = 0, []
    motivo_fin = 'duracion'
    t, t_foto = 0.0, -1e9
    iniciada = False

    f = (a.salida / 'trayectoria.csv').open('w', newline='')
    log = csv.writer(f)
    log.writerow(['t', 'dt_ciclo', 'x_odo', 'y_odo', 'th_odo', 'x', 'y', 'th',
                  'gt_x', 'gt_y', 'gt_th', 'w_r', 'w_l', 'estado', 'n_puntos',
                  'corr_dx', 'corr_dy', 'corr_dth', 'obj_x', 'obj_y', 'obj_u',
                  'celdas_observadas'])
    try:
        coppelia.start_simulation()
        iniciada = True
        odometria = Odometria(sim, robot.left_motor, robot.right_motor)
        # Esperar a la primera lectura del LiDAR (su script publica tras el 1er paso).
        t_espera = time.time()
        while len(lidar.datos()) == 0 and time.time() - t_espera < 10:
            time.sleep(0.05)
        reloj_prev = time.perf_counter()
        reloj_inicio, t_inicio = reloj_prev, sim.getSimulationTime()
        w_prev = None
        while True:
            reloj = time.perf_counter()
            dt_ciclo, reloj_prev = reloj - reloj_prev, reloj
            t = sim.getSimulationTime()
            if t >= a.duracion or (ciclos % 50 == 49 and not coppelia.is_running()):
                break
            explorador.factor_tiempo = (t - t_inicio) / max(reloj - reloj_inicio, 1e-6)

            pose_odo = odometria.actualizar()
            puntos = lidar.leer()
            gt = real.leer()        # SOLO registro para evaluar (mismo instante que la lectura)
            w_r, w_l, pose = explorador.ciclo(t, pose_odo, puntos)
            # Solo se envían velocidades nuevas si cambian (cada llamada cuesta tiempo).
            if w_prev is None or abs(w_r - w_prev[0]) > 0.02 or abs(w_l - w_prev[1]) > 0.02:
                robot.set_wheel_velocities(w_r, w_l)
                w_prev = (w_r, w_l)
            if explorador.terminado:
                motivo_fin = 'exploracion_completa'
                break

            # --- Registro ------------------------------------------------
            ciclos += 1
            t_calc.append(time.perf_counter() - reloj)
            obj = explorador.objetivo
            corr = corrector.ultima_correccion if corrector else (0, 0, 0)
            n_obs = int(np.count_nonzero(mapa.observadas))
            log.writerow([f'{t:.3f}', f'{dt_ciclo:.4f}', *[f'{v:.4f}' for v in pose_odo],
                          *[f'{v:.4f}' for v in pose], *[f'{v:.4f}' for v in gt],
                          f'{w_r:.3f}', f'{w_l:.3f}', explorador.seguidor.estado, len(puntos),
                          *[f'{v:.4f}' for v in corr],
                          *(('%.3f' % obj.xy[0], '%.3f' % obj.xy[1], '%.3f' % obj.utilidad)
                            if obj else ('', '', '')),
                          n_obs])
            if not a.sin_escaneos:
                escaneos.append(puntos.astype(np.float32))
                idx_escaneos.append(idx_escaneos[-1] + len(puntos))
            if a.foto_cada > 0 and t - t_foto >= a.foto_cada:
                t_foto = t
                fotos.append(foto_mapa(mapa))
                fotos_meta.append(meta_foto(t, pose, obj, planif))
            if ciclos % 50 == 0:
                print(f't={t:6.1f}s  {1/max(np.mean(t_calc[-50:]), 1e-6):5.1f} Hz  '
                      f'observadas={n_obs}  estado={explorador.seguidor.estado}', flush=True)
    finally:
        f.close()
        try:
            if iniciada and coppelia.is_running():
                robot.set_wheel_velocities(0.0, 0.0)
        finally:
            if iniciada:
                coppelia.stop_simulation()

    guardar_resultados(a, mapa, explorador, fotos, fotos_meta, escaneos, idx_escaneos,
                       lidar.origen_xy, t_calc, ciclos, t, motivo_fin,
                       odometria.distancia if iniciada else 0.0)


def foto_mapa(mapa):
    """Blanco = libre, negro = ocupado, gris = desconocido (uint8)."""
    return np.where(mapa.observadas, np.rint((1 - mapa.probabilidades()) * 255),
                    128).astype(np.uint8)


def meta_foto(t, pose, obj, planif):
    return {'t': round(float(t), 3), 'pose': [float(v) for v in pose],
            'objetivo': [float(v) for v in obj.xy] if obj else None,
            'camino': [[float(x), float(y)] for x, y in obj.camino[::4]] if obj else [],
            'fronteras': planif.ultimas_fronteras[::3].round(3).tolist()}


def guardar_resultados(a, mapa, explorador, fotos, fotos_meta, escaneos, idx_escaneos,
                       origen_lidar, t_calc, ciclos, t, motivo_fin, distancia):
    corrector = explorador.corrector
    mapa.guardar(a.salida)
    np.save(a.salida / 'visitas.npy', explorador.visitas)
    if fotos:
        np.savez_compressed(a.salida / 'fotogramas.npz', mapas=np.stack(fotos))
        (a.salida / 'fotogramas.json').write_text(json.dumps(
            {'resolucion': mapa.resolucion, 'origen': list(mapa.origen), 'fotos': fotos_meta}))
    if escaneos:
        np.savez_compressed(a.salida / 'escaneos.npz', puntos=np.concatenate(escaneos),
                            indices=np.asarray(idx_escaneos), origen_lidar=origen_lidar)
    p = mapa.probabilidades()
    r2 = a.resolucion ** 2
    resumen = {
        'escena': a.escena, 'motivo_fin': motivo_fin, 'duracion_simulada_s': round(t, 2),
        'scan_matching': corrector is not None, 'ciclos': ciclos,
        'frecuencia_media_hz': round(1 / float(np.mean(t_calc)), 2) if t_calc else 0,
        'factor_tiempo_real': round(float(getattr(explorador, 'factor_tiempo', 0)), 2),
        'ciclos_por_segundo_simulado': round(ciclos / max(t, 1e-6), 2),
        'tiempo_ciclo_ms': {'media': round(1000 * float(np.mean(t_calc)), 2) if t_calc else None,
                            'p95': round(1000 * float(np.percentile(t_calc, 95)), 2)
                            if t_calc else None},
        'resolucion_m': a.resolucion, 'paso_rayos': a.paso_rayos, 'v_max_m_s': a.v_max,
        'utilidad': {'d0': a.d0, 'w_dir': a.w_dir, 'g_rincon': a.g_rincon,
                     'w_visitas': a.w_visitas},
        'area_observada_m2': round(float(np.count_nonzero(mapa.observadas)) * r2, 3),
        'area_libre_m2': round(float(np.count_nonzero(mapa.observadas & (p <= .35))) * r2, 3),
        'distancia_odometrica_m': round(distancia, 3),
        'objetivos_elegidos': explorador.objetivos,
        'objetivos_descartados': explorador.n_descartes,
        'correcciones_aceptadas': corrector.aceptadas if corrector else 0,
        'factor_giro_autocalibrado': round(corrector.k_giro, 3) if corrector else None,
        'manhattan': bool(corrector and corrector.manhattan),
        # giro aplicado al marco del mapa para dejar las paredes rectas; la
        # pose estimada (x, y, th del CSV) está en ese marco girado
        'giro_inicial_mapa_rad': round(corrector.giro_inicial, 5) if corrector else 0.0,
        'intentos_correccion': corrector.intentos if corrector else 0,
    }
    (a.salida / 'resumen.json').write_text(json.dumps(resumen, indent=2) + '\n')
    print(json.dumps(resumen, indent=2))


if __name__ == '__main__':
    main()

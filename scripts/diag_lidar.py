"""Diagnóstico del LiDAR antes de explorar (ejecutar UNA vez por escena).

Con la escena abierta y la simulación PARADA:
    python -m scripts.diag_lidar

Comprueba que existe /PioneerP3DX/lidar, el formato de ``signal.lidarData``
(ternas xyz y en qué marco), la apertura y el alcance aparentes, y cuánto
tarda un ciclo de lectura por ZMQ en modo tiempo real (sin stepping).
Guarda un dibujo del primer escaneo en ``diag_lidar.png``.
"""
import math
import time

import numpy as np


def main():
    from core import Coppelia, P3DX
    from .lidar_sensor import LidarPlanar

    coppelia = Coppelia()
    sim = coppelia.sim
    if sim.getSimulationState() != sim.simulation_stopped:
        raise RuntimeError('Detén la simulación antes de lanzar el diagnóstico')
    robot = P3DX(sim, 'PioneerP3DX', use_lidar=True)
    sim.setStepping(False)
    coppelia.start_simulation()
    try:
        t0 = time.time()
        datos, error = [], None
        while len(datos) == 0 and time.time() - t0 < 10:
            try:
                datos = robot.get_lidar()
            except Exception as e:      # la señal aún no existe
                error = e
            time.sleep(0.1)
        if len(datos) == 0:
            print('El LiDAR no ha publicado datos en 10 s. Último error:', error)
            print('Comprueba en la jerarquía de la escena que /PioneerP3DX/lidar tiene su '
                  'script y que publica la señal "lidarData".')
            return
        time.sleep(0.5)
        datos = np.asarray(robot.get_lidar(), float)
        print(f'\nlidarData: {datos.size} valores')
        print('Primeros valores:', datos[:8].round(3).tolist())
        print(f'Mínimo {np.nanmin(datos):.3f} m | máximo {np.nanmax(datos):.3f} m | '
              f'valores == máximo: {(datos >= np.nanmax(datos) - 1e-6).sum()} | '
              f'ceros: {(datos <= 0).sum()}')
        print('Formato esperado: una distancia por rayo, repartidas en 240° (Hokuyo URG-04LX).')
        lidar = LidarPlanar(sim, robot, alcance=float(np.nanmax(datos)) + 0.01)
        p = lidar.leer()
        rel = p - lidar.origen_xy
        ang = np.degrees(np.arctan2(rel[:, 1], rel[:, 0]))
        print(f'Puntos válidos: {len(p)} | ángulos (marco robot): '
              f'{ang.min():.0f}° a {ang.max():.0f}° | alcance visto {np.hypot(*rel.T).max():.2f} m')
        print(f'LiDAR en el marco del robot: x={lidar.t[0]:.3f} y={lidar.t[1]:.3f} m')
        # Distancias en 3 direcciones, para comparar con lo que se ve en Coppelia.
        for nombre, a0 in (('delante', 0), ('izquierda', 90), ('derecha', -90)):
            m = np.abs(((ang - a0) + 180) % 360 - 180) < 3
            if m.any():
                print(f'  Distancia {nombre:9s} (±3°): {np.hypot(*rel[m].T).min():.2f} m')

        # Velocidad de la simulación respecto al reloj real (sin stepping
        # Coppelia no espera al cliente y puede ir más rápida que el tiempo real).
        ts0, tw0 = sim.getSimulationTime(), time.time()
        time.sleep(1.0)
        factor = (sim.getSimulationTime() - ts0) / (time.time() - tw0)
        print(f'Simulación a {factor:.1f}x el tiempo real')

        # Prueba de sentido (solo diagnóstico, con stepping para que el giro sea
        # exacto): girar a la izquierda y comparar odometría, pose real y escaneo.
        # Visto desde el robot, el escaneo debe girar en sentido CONTRARIO.
        from .controladores import Odometria
        from .explorar_lidar import PoseReal
        real = PoseReal(sim, robot)
        sim.setStepping(True)
        try:
            robot.set_wheel_velocities(0.0, 0.0)
            for _ in range(10):
                sim.step()
            odo = Odometria(sim, robot.left_motor, robot.right_motor)
            th_real0 = real.leer()[2]
            antes = lidar.leer()
            robot.set_wheel_velocities(0.5, -0.5)       # derecha adelante: giro antihorario
            pasos = 0
            while abs(odo.actualizar()[2]) < np.radians(30) and pasos < 400:
                sim.step()
                pasos += 1
            robot.set_wheel_velocities(0.0, 0.0)
            for _ in range(20):
                sim.step()
            sim.step()
            dth = odo.actualizar()[2]
            dth_real = np.arctan2(np.sin(real.leer()[2] - th_real0), np.cos(real.leer()[2] - th_real0))
            despues = lidar.leer()
        finally:
            sim.setStepping(False)
        mejor, giro_scan = None, 0.0
        for phi in np.radians(np.arange(-90, 90.5, 0.5)):
            c, s_ = np.cos(phi), np.sin(phi)
            rot = antes @ np.array([[c, s_], [-s_, c]])
            d = np.sqrt(((rot[:, None, :] - despues[None, :, :]) ** 2).sum(-1)).min(1)
            coste = np.median(d)
            if mejor is None or coste < mejor:
                mejor, giro_scan = coste, phi
        print(f'Giro: odometría {np.degrees(dth):+.1f}° | pose real {np.degrees(dth_real):+.1f}° | '
              f'aparente del escaneo {np.degrees(giro_scan):+.1f}°')
        if np.sign(dth) != np.sign(dth_real) or abs(dth - dth_real) > np.radians(10):
            print('==> AVISO: la odometría no coincide con el giro real. Pásale esto a Claude.')
        if np.sign(giro_scan) == -np.sign(dth_real):
            print('==> Sentido de los rayos CORRECTO (no hace falta --invertir-lidar)')
        else:
            print('==> Sentido INVERTIDO: usar --invertir-lidar')

        # Coste de un ciclo de lectura en tiempo real.
        n, t0 = 50, time.perf_counter()
        for _ in range(n):
            sim.getJointPosition(robot.left_motor)
            sim.getJointPosition(robot.right_motor)
            lidar.leer()
        dt = (time.perf_counter() - t0) / n
        print(f'Lectura encoders + LiDAR: {1000 * dt:.1f} ms por ciclo ({1 / dt:.0f} Hz máx.)')
        print(f'Paso de simulación: {sim.getSimulationTimeStep() * 1000:.0f} ms')

        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(p[:, 0], p[:, 1], s=3)
        ax.plot([0], [0], 'r^', ms=10, label='Robot (X hacia delante)')
        ax.set_aspect('equal')
        ax.grid(alpha=.3)
        ax.legend()
        ax.set(xlabel='x robot (m)', ylabel='y robot (m)', title='Primer escaneo del LiDAR')
        fig.savefig('diag_lidar.png', dpi=120)
        print('Dibujo guardado en diag_lidar.png (las paredes deben verse rectas '
              'y delante del robot lo que tenga delante en Coppelia).')
    finally:
        coppelia.stop_simulation()


if __name__ == '__main__':
    main()

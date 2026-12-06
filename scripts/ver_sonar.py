'''
ver_sonar.py

Muestra en la terminal las 16 lecturas de los sonares del Pioneer P3DX.
El robot se queda quieto: mueve obstáculos a su alrededor con el ratón
(durante la simulación) y observa qué sonar cambia.

Uso (desde la raíz del repo, con la escena abierta en CoppeliaSim):
    python scripts\\ver_sonar.py
Para terminar: botón STOP en CoppeliaSim.
'''

import time

from core import Coppelia
from core import P3DX

# Ángulo aproximado de cada sonar (grados, 0 = delante, positivo = izquierda)
ANGULOS = [90, 50, 30, 10, -10, -30, -50, -90,
           -90, -130, -150, -170, 170, 150, 130, 90]


def main():
    coppelia = Coppelia()
    robot = P3DX(coppelia.sim, 'PioneerP3DX')

    coppelia.start_simulation()
    robot.set_wheel_velocities(0.0, 0.0)          # robot parado

    while coppelia.is_running():
        lecturas = robot.get_sonar()
        print('\n--- t = {:.1f} s ---'.format(coppelia.sim.getSimulationTime()))
        for i, d in enumerate(lecturas):
            barra = '#' * int((1.0 - d) * 20)     # más almohadillas = más cerca
            aviso = '  <-- detecta algo' if d < robot.SONAR_MAX else ''
            print(f'sonar {i:2d} ({ANGULOS[i]:+4d}°): {d:5.2f} m {barra}{aviso}')
        time.sleep(0.5)

    coppelia.stop_simulation()


if __name__ == '__main__':
    main()

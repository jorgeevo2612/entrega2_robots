"""Geometría de los sonares respecto al marco odométrico del robot."""

import math

import numpy as np


def normalizar(vector):
    norma = np.linalg.norm(vector)

    if norma < 1e-9:
        raise ValueError("No se puede normalizar un vector nulo")

    return vector / norma


def obtener_geometria(sim, robot, robot_id="PioneerP3DX"):
    """Transformaciones de los sensores al marco cinemático del robot.

    Origen: punto medio entre las ruedas.
    Eje X: hacia delante.
    Eje Y: hacia la izquierda.
    """

    base = sim.getObject(f"/{robot_id}")

    matrices = [
        np.asarray(
            sim.getObjectMatrix(sensor, base),
            dtype=float
        ).reshape(3, 4)
        for sensor in robot.sonar
    ]

    # Posiciones de las ruedas respecto a la base.
    izquierda = np.asarray(
        sim.getObjectPosition(robot.left_motor, base)
    )

    derecha = np.asarray(
        sim.getObjectPosition(robot.right_motor, base)
    )

    origen = (izquierda + derecha) / 2.0

    # Eje lateral: desde la rueda derecha a la izquierda.
    eje_y = normalizar(izquierda - derecha)

    # Dirección frontal estimada con los dos sonares centrales.
    frente = matrices[3][:, 2] + matrices[4][:, 2]

    # Construcción de un sistema de referencia ortonormal.
    eje_x = normalizar(
        frente - np.dot(frente, eje_y) * eje_y
    )

    eje_z = normalizar(np.cross(eje_x, eje_y))

    rotacion = np.vstack((eje_x, eje_y, eje_z))

    geometria = []

    for matriz in matrices:
        orientacion = rotacion @ matriz[:, :3]

        posicion = rotacion @ (matriz[:, 3] - origen)

        angulo = math.atan2(
            orientacion[1, 2],
            orientacion[0, 2]
        )

        geometria.append({
            "offset": posicion[:2],
            "angulo": angulo,
            "posicion": posicion,
            "rotacion": orientacion
        })

    return geometria


def main():
    from core import Coppelia, P3DX
    from scripts.controladores import ANGULOS_SONAR

    coppelia = Coppelia()
    robot = P3DX(coppelia.sim, "PioneerP3DX")

    geometria = obtener_geometria(coppelia.sim, robot)

    print("\nGeometría de los sonares")
    print("-" * 75)

    print(
        f"{'Sensor':>6} {'X (m)':>10} {'Y (m)':>10}"
        f" {'Ángulo real':>14} {'Ángulo P1':>12}"
        f" {'Error':>10}"
    )

    for i, sensor in enumerate(geometria):
        dx, dy = sensor["offset"]

        real = math.degrees(sensor["angulo"])
        esperado = math.degrees(ANGULOS_SONAR[i])

        error = (real - esperado + 180) % 360 - 180

        print(
            f"{i:6d} {dx:10.4f} {dy:10.4f}"
            f" {real:14.2f} {esperado:12.2f}"
            f" {error:10.2f}"
        )


if __name__ == "__main__":
    main()
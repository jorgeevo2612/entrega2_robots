"""Lectura del LiDAR planar y paso de sus puntos al marco cinemático del robot.

El modelo de CoppeliaSim publica la propiedad ``signal.lidarData`` como una
lista plana de floats. En la escena del profesor (Hokuyo URG-04LX) son 684
DISTANCIAS, una por rayo, repartidas en 240° (``formato='rangos'``). También
se admite ``formato='xyz'`` (ternas de puntos) para otros modelos.
``scripts/diag_lidar.py`` comprueba el formato en la escena real.

Solo se usa la posición del LiDAR *respecto al robot* (montaje fijo, igual que
la geometría de los sonares). La pose global del simulador no se utiliza.
"""
import math

import numpy as np


def _normalizar(v):
    n = np.linalg.norm(v)
    if n < 1e-9:
        raise ValueError('Vector nulo')
    return v / n


def marco_cinematico(sim, robot, robot_id='PioneerP3DX'):
    """Rotación y origen del marco cinemático expresados en el marco base.

    Mismo criterio que ``geometria_sonar.obtener_geometria``: origen en el
    punto medio de las ruedas, X hacia delante, Y hacia la izquierda.
    Devuelve (base, rotacion 3x3 cuyas filas son los ejes, origen 3).
    """
    base = sim.getObject(f'/{robot_id}')
    izq = np.asarray(sim.getObjectPosition(robot.left_motor, base), float)
    der = np.asarray(sim.getObjectPosition(robot.right_motor, base), float)
    origen = (izq + der) / 2.0
    eje_y = _normalizar(izq - der)
    s3 = np.asarray(sim.getObjectMatrix(robot.sonar[3], base), float).reshape(3, 4)
    s4 = np.asarray(sim.getObjectMatrix(robot.sonar[4], base), float).reshape(3, 4)
    frente = s3[:, 2] + s4[:, 2]
    eje_x = _normalizar(frente - np.dot(frente, eje_y) * eje_y)
    eje_z = _normalizar(np.cross(eje_x, eje_y))
    return base, np.vstack((eje_x, eje_y, eje_z)), origen


def decodificar_rangos(datos, apertura):
    """Lista de distancias (una por rayo, de -apertura/2 a +apertura/2) ->
    puntos (N, 3) en el marco del sensor, en su plano XY.

    Es el formato del Hokuyo URG-04LX del profesor: 684 distancias en 240°.
    Las lecturas no válidas (0, negativas o no finitas) se devuelven como NaN.
    """
    r = np.asarray(datos, dtype=float).ravel()
    a = np.linspace(-apertura / 2, apertura / 2, r.size)
    r = np.where(np.isfinite(r) & (r > 0), r, np.nan)
    return np.column_stack((r * np.cos(a), r * np.sin(a), np.zeros_like(r)))


def decodificar(datos):
    """Lista plana -> array (N, 3). Lanza ValueError si no son ternas."""
    arr = np.asarray(datos, dtype=float).ravel()
    if arr.size % 3:
        raise ValueError(f'lidarData tiene {arr.size} valores: no son ternas xyz')
    return arr.reshape(-1, 3)


class LidarPlanar:
    """Convierte cada lectura en puntos 2D del marco cinemático."""

    def __init__(self, sim, robot, robot_id='PioneerP3DX', alcance=5.0,
                 alcance_min=0.05, marco='sensor', formato='rangos',
                 apertura=math.radians(240), invertir=False):
        if marco not in ('sensor', 'mundo'):
            raise ValueError("marco debe ser 'sensor' o 'mundo'")
        if formato not in ('rangos', 'xyz'):
            raise ValueError("formato debe ser 'rangos' o 'xyz'")
        self.sim, self.robot, self.marco = sim, robot, marco
        self.formato, self.apertura, self.invertir = formato, apertura, invertir
        self.alcance, self.alcance_min = alcance, alcance_min
        self.base, rot, origen = marco_cinematico(sim, robot, robot_id)
        m = np.asarray(sim.getObjectMatrix(robot.lidar, self.base), float).reshape(3, 4)
        # Transformación fija sensor -> marco cinemático.
        self.R = rot @ m[:, :3]
        self.t = rot @ (m[:, 3] - origen)
        self.origen_xy = self.t[:2].copy()

    def transformar(self, xyz):
        """Puntos del sensor (N,3) -> puntos 2D del robot (N,2), filtrados."""
        if xyz.size == 0:
            return np.empty((0, 2))
        if self.marco == 'mundo':
            # Algunos modelos dan los puntos en el marco absoluto: se pasan al
            # marco del sensor con su propia matriz (solo geometría relativa).
            m = np.asarray(self.sim.getObjectMatrix(self.robot.lidar, -1), float).reshape(3, 4)
            xyz = (xyz - m[:, 3]) @ m[:, :3]
        d = np.linalg.norm(xyz, axis=1)
        validos = np.isfinite(d) & (d > self.alcance_min) & (d < self.alcance)
        p = xyz[validos] @ self.R.T + self.t
        return p[:, :2]

    def datos(self):
        """Lectura cruda; lista vacía si el script del LiDAR aún no ha
        publicado ``signal.lidarData`` (pasa en los primeros pasos)."""
        try:
            # Directo a la propiedad (1 llamada) en vez de robot.get_lidar(), que
            # consulta además el estado de la simulación (2 llamadas por ciclo).
            return self.sim.getFloatArrayProperty(self.robot.lidar, 'signal.lidarData')
        except Exception:
            return []

    def decodificar(self, datos):
        if self.formato == 'xyz':
            return decodificar(datos)
        datos = list(datos)[::-1] if self.invertir else datos
        xyz = decodificar_rangos(datos, self.apertura)
        return xyz[np.isfinite(xyz[:, 0])]

    def leer(self):
        return self.transformar(self.decodificar(self.datos()))


def distancias_por_sector(puntos, origen_xy, sectores):
    """Distancia mínima en cada sector angular [(a0, a1), ...] (rad, marco robot).

    Útil para la capa reactiva de seguridad. Devuelve inf si no hay puntos.
    """
    if len(puntos) == 0:
        return [math.inf] * len(sectores)
    v = puntos - origen_xy
    ang = np.arctan2(v[:, 1], v[:, 0])
    dist = np.hypot(v[:, 0], v[:, 1])
    res = []
    for a0, a1 in sectores:
        m = (ang >= a0) & (ang <= a1)
        res.append(float(dist[m].min()) if m.any() else math.inf)
    return res

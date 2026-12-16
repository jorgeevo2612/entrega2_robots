"""Seguimiento del camino hacia la frontera con capa reactiva de seguridad."""
import math

import numpy as np

from .lidar_sensor import distancias_por_sector

RADIO_RUEDA = 0.0975
DIST_RUEDAS = 0.331

SECTORES = {
    'frente': (math.radians(-25), math.radians(25)),
    'izq': (math.radians(25), math.radians(85)),
    'der': (math.radians(-85), math.radians(-25)),
    'delante': (math.radians(-60), math.radians(60)),
}


def ruedas(v, w):
    """(v m/s, w rad/s) -> (w_r, w_l) en rad/s de cada rueda."""
    return ((v + w * DIST_RUEDAS / 2) / RADIO_RUEDA,
            (v - w * DIST_RUEDAS / 2) / RADIO_RUEDA)


def normalizar(a):
    return math.atan2(math.sin(a), math.cos(a))


class SeguidorCamino:

    def __init__(self, v_max=0.25, w_max=0.8, k_ang=1.8, anticipacion=0.35,
                 tolerancia=0.30, d_parada=0.42, d_lateral=0.32, d_contacto=0.26,
                 semiancho=0.24, max_evasion=30, w_giro=0.5):
        self.v_max, self.w_max, self.k_ang = v_max, w_max, k_ang
        self.anticipacion, self.tolerancia = anticipacion, tolerancia
        self.d_parada, self.d_lateral = d_parada, d_lateral
        self.d_contacto = d_contacto
        self.semiancho = semiancho       # medio ancho del P3DX (0.19 m) + margen
        self.max_evasion = max_evasion   # ciclos girando antes de cambiar de lado
        self.ciclos_evasion = 0
        # Giros más lentos: en Coppelia el deslizamiento de las ruedas (y por
        # tanto el error de giro de la odometría) crece con la velocidad de
        # giro (x1,2 a <20°/s, x1,8 a 40-80°/s). Se prioriza un mapa estable
        # frente a explorar más rápido.
        self.w_giro = w_giro
        self.camino = []
        self.mirar_a = None
        self.i = 0
        self.estado = 'sin_camino'
        self.giro_evasion = 0
        self.avance_libre = 0

    def fijar(self, camino, mirar_a=None):
        """Nuevo camino. ``mirar_a``: punto hacia el que girarse al llegar
        (el centro de la frontera), para que el LiDAR, que no ve hacia atrás,
        observe la zona desconocida."""
        self.camino = list(camino)
        self.mirar_a = mirar_a
        self.i = 0
        self.estado = 'siguiendo' if self.camino else 'sin_camino'

    def distancias(self, puntos):
        """Distancias mínimas por sector, medidas desde el centro del robot."""
        d = distancias_por_sector(puntos, np.zeros(2), list(SECTORES.values()))
        return dict(zip(SECTORES, d))

    def _punto_anticipacion(self, pose):
        """Avanza el índice del camino y devuelve el punto de anticipación."""
        x, y, _ = pose
        dists = [math.hypot(px - x, py - y) for px, py in self.camino[self.i:]]
        self.i += int(np.argmin(dists))
        objetivo = self.camino[-1]
        for p in self.camino[self.i:]:
            if math.hypot(p[0] - x, p[1] - y) >= self.anticipacion:
                objetivo = p
                break
        return objetivo

    @staticmethod
    def pasillo_libre(puntos, angulo, largo, semiancho):
        """True si no hay puntos en el rectángulo que va del robot en la
        dirección ``angulo`` (marco robot), de ``largo`` x 2·``semiancho``.
        Sirve para saber si el robot cabe por una puerta aunque haya
        obstáculos a los lados del cono frontal."""
        if len(puntos) == 0:
            return True
        p = np.asarray(puntos)[:, :2]
        c, s = math.cos(angulo), math.sin(angulo)
        a = p[:, 0] * c + p[:, 1] * s           # coordenada a lo largo
        b = -p[:, 0] * s + p[:, 1] * c          # coordenada lateral
        return not np.any((a > 0) & (a < largo) & (np.abs(b) < semiancho))

    def control(self, pose, puntos):
        """Devuelve (w_r, w_l) y actualiza ``self.estado``."""
        d = self.distancias(puntos)
        x, y, th = pose
        # Dirección del camino (en el marco del robot), si hay camino.
        err_camino = None
        if self.camino:
            obj = self._punto_anticipacion(pose)
            err_camino = normalizar(math.atan2(obj[1] - y, obj[0] - x) - th)
        # Si la dirección del camino está despejada para el ancho del robot
        # (p. ej. el hueco de una puerta), no hace falta evadir aunque haya
        # marcos cerca del cono frontal: se sigue el camino.
        camino_libre = err_camino is not None and self.pasillo_libre(
            puntos, err_camino, self.d_parada + 0.05, self.semiancho)
        # 1) Capa reactiva: obstáculo delante -> girar. Hacia el lado del
        # camino si lo hay (así gira hacia la puerta y no hacia el lado más
        # abierto, que suele ser el de la habitación que ya conoce); si la
        # evasión dura demasiado se cambia al lado más despejado.
        bloqueado = d['frente'] < self.d_parada or \
            (self.giro_evasion != 0 and d['frente'] < self.d_parada + 0.15)
        if bloqueado and not (camino_libre and abs(err_camino) < math.radians(30)):
            if self.giro_evasion == 0:
                self.ciclos_evasion = 0
                if err_camino is not None and abs(err_camino) > math.radians(5):
                    self.giro_evasion = 1 if err_camino > 0 else -1
                else:
                    self.giro_evasion = 1 if d['izq'] >= d['der'] else -1
            self.ciclos_evasion += 1
            if self.ciclos_evasion == self.max_evasion:
                self.giro_evasion = 1 if d['izq'] >= d['der'] else -1
            self.estado = 'evitando'
            return ruedas(0.0, self.w_giro * self.giro_evasion)
        if self.giro_evasion != 0:
            # Fin de la evasión: avanzar un poco en la dirección despejada antes
            # de volver al camino (evita el ciclo girar-volver-girar). Si el
            # camino ya está libre, se vuelve a él directamente.
            self.giro_evasion = 0
            self.avance_libre = 0 if camino_libre else 8
        if self.avance_libre > 0 and d['delante'] >= self.d_contacto:
            self.avance_libre -= 1
            self.estado = 'avance_libre'
            return ruedas(0.6 * self.v_max, 0.0)
        self.avance_libre = 0
        if not self.camino:
            self.estado = 'sin_camino'
            return ruedas(0.0, 0.0)

        # 2) Llegada: girarse hacia la frontera.
        if self.estado == 'orientando' or \
                math.hypot(self.camino[-1][0] - x, self.camino[-1][1] - y) < self.tolerancia:
            if self.mirar_a is not None:
                err = normalizar(math.atan2(self.mirar_a[1] - y, self.mirar_a[0] - x) - th)
                if abs(err) > math.radians(15):
                    self.estado = 'orientando'
                    return ruedas(0.0, max(-self.w_giro, min(self.w_giro, 1.5 * err)))
            self.estado = 'llegado'
            return ruedas(0.0, 0.0)
        # 3) Pure pursuit simplificado hacia el punto de anticipación.
        err = err_camino
        w = max(-self.w_max, min(self.w_max, self.k_ang * err))
        v = 0.0 if abs(err) > math.radians(45) else self.v_max * max(0.0, math.cos(err))
        # Algo casi tocando por delante (p. ej. el marco de una puerta):
        # retroceder en línea recta para despegarse. Los obstáculos laterales
        # (más de 60°) no bloquean: al avanzar el robot se separa de ellos.
        if d['delante'] < self.d_contacto and not (camino_libre and abs(err) < math.radians(20)):
            self.estado = 'despegando'
            return ruedas(-0.06, 0.0)
        # Repulsión lateral suave para no rozar marcos de puertas (más
        # suave si el camino está libre: dentro de una puerta los dos lados
        # están cerca y la repulsión solo haría zigzaguear).
        rep = 0.15 if camino_libre else 0.4
        if d['izq'] < self.d_lateral:
            w -= rep
        if d['der'] < self.d_lateral:
            w += rep
        self.estado = 'siguiendo'
        return ruedas(v, w)

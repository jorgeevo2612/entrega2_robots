"""Actualización vectorizada (NumPy) de la rejilla con un escaneo LiDAR.

Misma rejilla log-odds de la entrega original (``MapaOcupacion``), pero los
cientos de rayos de cada escaneo se trazan a la vez: cada rayo se muestrea
cada media celda y las celdas repetidas se agrupan con ``np.unique``. Así el
mapa se puede actualizar en cada ciclo del bucle en tiempo real.
"""
import math

import numpy as np

from .mapa_ocupacion import MapaOcupacion


def componer(pose, puntos):
    """Puntos 2D del marco robot -> marco odométrico/mapa."""
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    p = np.asarray(puntos, float).reshape(-1, 2)
    return np.column_stack((x + c*p[:, 0] - s*p[:, 1], y + s*p[:, 0] + c*p[:, 1]))


def rayos_sin_impacto(puntos, origen_xy, alcance, apertura=None, factor=1.5):
    """Reconstruye los rayos que no devolvieron impacto.

    Muchos modelos de LiDAR solo publican los puntos con impacto. Si entre dos
    impactos consecutivos falta un hueco angular mayor que ``factor`` veces el
    paso angular típico, ahí hubo rayos que no chocaron con nada dentro del
    alcance: se devuelven sus extremos a distancia ``alcance`` (marco robot)
    para marcar ese espacio como libre.
    """
    rel = np.asarray(puntos, float).reshape(-1, 2) - np.asarray(origen_xy, float)
    if len(rel) < 3:
        return np.empty((0, 2))
    ang = np.sort(np.arctan2(rel[:, 1], rel[:, 0]))
    paso = float(np.median(np.diff(ang)))
    if paso <= 0:
        return np.empty((0, 2))
    bordes = list(zip(ang[:-1], ang[1:]))
    if apertura is not None:
        bordes = [(-apertura / 2 - paso, ang[0])] + bordes + [(ang[-1], apertura / 2 + paso)]
    nuevos = [np.arange(a0 + paso, a1 - paso / 2, paso)
              for a0, a1 in bordes if a1 - a0 > factor * paso]
    if not nuevos:
        return np.empty((0, 2))
    a = np.concatenate(nuevos)
    return np.column_stack((np.cos(a), np.sin(a))) * alcance + np.asarray(origen_xy, float)


class MapaLidar(MapaOcupacion):

    def celdas(self, xy):
        """Array (N,2) de coordenadas -> (col, fila) enteros."""
        cols = np.floor((xy[:, 0] - self.origen[0]) / self.resolucion).astype(np.int64)
        filas = np.floor((xy[:, 1] - self.origen[1]) / self.resolucion).astype(np.int64)
        return cols, filas

    def _dentro_v(self, cols, filas):
        return (cols >= 0) & (cols < self.ancho) & (filas >= 0) & (filas < self.alto)

    def integrar_escaneo(self, pose, origen_xy, puntos, alcance=None, paso=1,
                         rellenar=True, apertura=None):
        """Integra un escaneo.

        pose: (x, y, theta) del robot en el marco del mapa.
        origen_xy: posición del LiDAR en el marco robot.
        puntos: (N,2) impactos en el marco robot (ya filtrados por alcance).
        alcance: si se da, los puntos a >= 98 % del alcance cuentan como
        "sin impacto" (solo aportan espacio libre).
        paso: usar uno de cada ``paso`` rayos (submuestreo).
        rellenar: con ``alcance`` dado, añade los rayos sin impacto que faltan
        (ver ``rayos_sin_impacto``); ``apertura`` (rad) permite rellenar
        también los extremos del abanico.
        Cada celda recibe como máximo una actualización por escaneo y la
        evidencia de obstáculo tiene prioridad sobre la de espacio libre.
        """
        puntos = np.asarray(puntos, float).reshape(-1, 2)
        if rellenar and alcance is not None and len(puntos):
            vacios = rayos_sin_impacto(puntos, origen_xy, alcance, apertura)
            puntos = np.vstack((puntos, vacios))
        puntos = puntos[::max(1, int(paso))]
        if len(puntos) == 0:
            return 0
        o = componer(pose, [origen_xy])[0]
        fin = componer(pose, puntos)
        v = fin - o
        largo = np.hypot(v[:, 0], v[:, 1])
        impacto = np.ones(len(puntos), bool)
        if alcance is not None:
            rel = puntos - np.asarray(origen_xy, float)
            impacto = np.hypot(rel[:, 0], rel[:, 1]) < 0.98 * alcance

        # Muestreo de los rayos: K muestras por rayo, cada media celda.
        h = self.resolucion / 2
        k = int(np.ceil(largo.max() / h)) + 1
        t = np.arange(k) * h                                  # (K,)
        validas = t[None, :] < (largo[:, None] - h)           # sin la celda final
        muestras = o + (v / np.maximum(largo, 1e-9)[:, None])[:, None, :] * t[None, :, None]
        mxy = muestras[validas]
        cl, fl = self.celdas(mxy)
        dentro = self._dentro_v(cl, fl)
        libres = np.unique(fl[dentro] * self.ancho + cl[dentro])

        # Rayos sin impacto: la celda final también es libre.
        if (~impacto).any():
            cf, ff = self.celdas(fin[~impacto])
            d = self._dentro_v(cf, ff)
            libres = np.union1d(libres, ff[d] * self.ancho + cf[d])

        co, fo = self.celdas(fin[impacto])
        d = self._dentro_v(co, fo)
        ocupadas = np.unique(fo[d] * self.ancho + co[d])
        libres = np.setdiff1d(libres, ocupadas, assume_unique=True)

        plano = self.log_odds.reshape(-1)
        obs = self.observadas.reshape(-1)
        for idx, inc in ((libres, self.incremento_libre), (ocupadas, self.incremento_ocupado)):
            if idx.size:
                plano[idx] = np.clip(plano[idx] + inc, -self.limite, self.limite)
                obs[idx] = True
        return int(libres.size + ocupadas.size)

    def estados(self, p_libre=0.35, p_ocupado=0.65):
        """Máscaras booleanas (libre, ocupada, desconocida)."""
        p = self.probabilidades()
        libre = self.observadas & (p <= p_libre)
        ocupada = self.observadas & (p >= p_ocupado)
        desconocida = ~self.observadas
        return libre, ocupada, desconocida

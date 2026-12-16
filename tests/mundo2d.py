"""Mundo 2D sintético para probar el LiDAR sin CoppeliaSim."""
import math

import numpy as np


class Mundo2D:
    """Rejilla fina de paredes y LiDAR simulado por marcha de rayos."""

    def __init__(self, ancho=12.0, alto=8.0, res=0.01, origen=(-6.0, -4.0)):
        self.res, self.origen = res, origen
        self.ocupado = np.zeros((int(alto / res), int(ancho / res)), bool)

    def pared(self, x0, y0, x1, y1, grosor=0.1):
        c0 = int((min(x0, x1) - grosor / 2 - self.origen[0]) / self.res)
        c1 = int((max(x0, x1) + grosor / 2 - self.origen[0]) / self.res)
        f0 = int((min(y0, y1) - grosor / 2 - self.origen[1]) / self.res)
        f1 = int((max(y0, y1) + grosor / 2 - self.origen[1]) / self.res)
        self.ocupado[max(f0, 0):f1, max(c0, 0):c1] = True

    def escanear(self, pose, n=240, apertura=math.radians(240), alcance=5.0):
        """Impactos en el marco del robot (N,2); rayos sin impacto se omiten."""
        x, y, th = pose
        ang = np.linspace(-apertura / 2, apertura / 2, n)
        t = np.arange(0, alcance, self.res / 2)
        px = x + np.cos(th + ang)[:, None] * t[None, :]
        py = y + np.sin(th + ang)[:, None] * t[None, :]
        c = ((px - self.origen[0]) / self.res).astype(int)
        f = ((py - self.origen[1]) / self.res).astype(int)
        dentro = (c >= 0) & (c < self.ocupado.shape[1]) & (f >= 0) & (f < self.ocupado.shape[0])
        golpe = np.zeros_like(dentro)
        golpe[dentro] = self.ocupado[f[dentro], c[dentro]]
        hay = golpe.any(axis=1)
        primero = np.argmax(golpe, axis=1)
        d = t[primero[hay]]
        a = ang[hay]
        return np.column_stack((d * np.cos(a), d * np.sin(a)))


def casa_dos_habitaciones():
    """Dos habitaciones de 4x4 m unidas por una puerta de 0.9 m en x=0."""
    m = Mundo2D()
    m.pared(-4, -2, 4, -2)
    m.pared(-4, 2, 4, 2)
    m.pared(-4, -2, -4, 2)
    m.pared(4, -2, 4, 2)
    m.pared(0, -2, 0, -0.45)      # tabique con puerta entre y=-0.45 y y=0.45
    m.pared(0, 0.45, 0, 2)
    return m


def desde_plano(rectangulos, limites, margen=1.0, res=0.01):
    """Mundo 2D a partir de rectángulos (x0, y0, x1, y1) del plano."""
    xmin, ymin, xmax, ymax = limites
    m = Mundo2D(ancho=xmax - xmin + 2 * margen, alto=ymax - ymin + 2 * margen, res=res,
                origen=(xmin - margen, ymin - margen))
    for x0, y0, x1, y1 in rectangulos:
        c0 = max(int((x0 - m.origen[0]) / res), 0)
        c1 = int(math.ceil((x1 - m.origen[0]) / res))
        f0 = max(int((y0 - m.origen[1]) / res), 0)
        f1 = int(math.ceil((y1 - m.origen[1]) / res))
        m.ocupado[f0:f1, c0:c1] = True
    return m

"""Rejilla probabilística 2D con rayos de los sonares."""
import json
import math
from pathlib import Path

import numpy as np


def bresenham(x0, y0, x1, y1):
    """Índices (columna, fila) del segmento, incluidos ambos extremos."""
    dx, dy = abs(x1-x0), -abs(y1-y0)
    sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
    error = dx + dy
    while True:
        yield x0, y0
        if (x0, y0) == (x1, y1):
            break
        e = 2 * error
        if e >= dy:
            error += dy
            x0 += sx
        if e <= dx:
            error += dx
            y0 += sy


class MapaOcupacion:
    def __init__(self, resolucion=0.05, ancho_m=30., alto_m=30.,
                 p_libre=0.30, p_ocupado=0.70, limite=5.):
        if not (resolucion > 0 and ancho_m > 0 and alto_m > 0 and limite > 0):
            raise ValueError('Dimensiones, resolución y límite deben ser positivos')
        if not 0 < p_libre < 0.5 < p_ocupado < 1:
            raise ValueError('Probabilidades de actualización inválidas')
        self.resolucion = resolucion
        self.ancho = math.ceil(ancho_m / resolucion)
        self.alto = math.ceil(alto_m / resolucion)
        self.origen = (-self.ancho * resolucion / 2, -self.alto * resolucion / 2)
        self.log_odds = np.zeros((self.alto, self.ancho), dtype=np.float32)
        self.observadas = np.zeros_like(self.log_odds, dtype=bool)
        self.incremento_libre = math.log(p_libre / (1-p_libre))
        self.incremento_ocupado = math.log(p_ocupado / (1-p_ocupado))
        self.limite = limite

    def mundo_a_celda(self, x, y):
        return (math.floor((x-self.origen[0])/self.resolucion),
                math.floor((y-self.origen[1])/self.resolucion))

    def celda_a_mundo(self, col, fila):
        return (self.origen[0]+(col+0.5)*self.resolucion,
                self.origen[1]+(fila+0.5)*self.resolucion)

    def _dentro(self, col, fila):
        return 0 <= col < self.ancho and 0 <= fila < self.alto

    def _acumular(self, celdas, incremento):
        if not celdas:
            return
        col, fila = np.asarray(list(celdas)).T
        self.log_odds[fila, col] = np.clip(self.log_odds[fila, col]+incremento,
                                           -self.limite, self.limite)
        self.observadas[fila, col] = True

    def actualizar(self, pose, distancias, angulos, alcance=1.0, offsets=None):
        """Pose odométrica (x,y,theta); ángulos en radianes.

        En CSV P1, distancia >= alcance se interpreta como no detección.
        offsets opcionales: (dx,dy) de cada sonar en el marco del robot.
        Una celda recibe como máximo una actualización por barrido; se
        prioriza la evidencia de obstáculo si hay conflicto entre rayos.
        """
        x, y, theta = pose
        if not all(map(math.isfinite, pose)) or not math.isfinite(alcance) or alcance <= 0:
            raise ValueError('Pose o alcance inválidos')
        if len(distancias) != len(angulos):
            raise ValueError('Debe haber un ángulo por lectura')
        if offsets is None:
            offsets = [(0., 0.)] * len(angulos)
        if len(offsets) != len(angulos):
            raise ValueError('Debe haber un offset por sonar')
        libres, ocupadas = set(), set()
        ct, st = math.cos(theta), math.sin(theta)
        for d, a, (dx, dy) in zip(distancias, angulos, offsets):
            if not math.isfinite(d) or d <= 0:
                continue
            deteccion = d < alcance
            d = min(d, alcance)
            sx, sy = x + ct*dx-st*dy, y + st*dx+ct*dy
            ex, ey = sx+d*math.cos(theta+a), sy+d*math.sin(theta+a)
            inicio, fin = self.mundo_a_celda(sx, sy), self.mundo_a_celda(ex, ey)
            rayo = list(bresenham(*inicio, *fin))
            libres.update(c for c in (rayo[:-1] if deteccion else rayo) if self._dentro(*c))
            if deteccion and self._dentro(*fin):
                ocupadas.add(fin)
        self._acumular(libres-ocupadas, self.incremento_libre)
        self._acumular(ocupadas, self.incremento_ocupado)

    def actualizar_rayos(self, pose, rayos):
        """Actualiza rayos (origen_xy, extremo_xy, detectado) en el marco robot.

        Los extremos incluyen el desplazamiento del sensor. Un punto detectado
        ocupa la celda final; un rayo sin detección solo aporta espacio libre.
        """
        x, y, theta = pose
        if not all(map(math.isfinite, pose)):
            raise ValueError('Pose inválida')
        ct, st = math.cos(theta), math.sin(theta)

        def transformar(punto):
            px, py = punto
            return self.mundo_a_celda(x + ct*px - st*py,
                                      y + st*px + ct*py)

        libres, ocupadas = set(), set()
        for origen, extremo, detectado in rayos:
            if not all(map(math.isfinite, (*origen, *extremo))):
                continue
            inicio, fin = transformar(origen), transformar(extremo)
            rayo = list(bresenham(*inicio, *fin))
            libres.update(c for c in (rayo[:-1] if detectado else rayo)
                          if self._dentro(*c))
            if detectado and self._dentro(*fin):
                ocupadas.add(fin)
        self._acumular(libres-ocupadas, self.incremento_libre)
        self._acumular(ocupadas, self.incremento_ocupado)

    def probabilidades(self):
        return 1. / (1. + np.exp(-self.log_odds))

    def guardar(self, carpeta):
        """NPY: fila 0 corresponde al menor y; PNG: norte/ +y arriba."""
        from PIL import Image
        carpeta = Path(carpeta)
        carpeta.mkdir(parents=True, exist_ok=True)
        p = self.probabilidades()
        np.save(carpeta/'mapa_ocupacion.npy', p)
        np.save(carpeta/'observadas.npy', self.observadas)
        Image.fromarray(np.rint((1-p[::-1])*255).astype(np.uint8)).save(carpeta/'mapa_ocupacion.png')
        metadata = {'resolution': self.resolucion, 'width': self.ancho,
                    'height': self.alto, 'origin': list(self.origen),
                    'frame': 'initial_robot_pose', 'array_index': '[row_y, col_x]',
                    'row_zero': 'min_y', 'png_row_zero': 'max_y',
                    'array_values': 'occupancy_probability',
                    'free_threshold': 0.35, 'occupied_threshold': 0.65}
        (carpeta/'mapa_metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')

import math

import numpy as np

from scripts.fronteras import PlanificadorFronteras, bfs_distancias, componentes
from scripts.mapa_lidar import MapaLidar
from scripts.scan_matching import CorrectorScanMatching, aplicar, incremento
from tests.mundo2d import casa_dos_habitaciones


def celda_p(m, x, y):
    c, f = m.mundo_a_celda(x, y)
    return m.probabilidades()[f, c]


def test_escaneo_libre_y_ocupado():
    m = MapaLidar(resolucion=0.05, ancho_m=10, alto_m=10)
    puntos = np.array([[2.0, y] for y in np.linspace(-0.5, 0.5, 21)])
    m.integrar_escaneo((0, 0, 0), (0, 0), puntos)
    assert celda_p(m, 2.01, 0.0) > 0.6
    assert celda_p(m, 1.0, 0.0) < 0.4
    assert celda_p(m, 3.0, 0.0) == 0.5            # detrás de la pared: desconocido


def test_escaneo_respeta_pose():
    m = MapaLidar(resolucion=0.05, ancho_m=10, alto_m=10)
    m.integrar_escaneo((1.0, 1.0, math.pi / 2), (0, 0), np.array([[1.0, 0.0]]))
    assert celda_p(m, 1.01, 2.01) > 0.6           # 1 m "delante" = +y en el mundo


def test_bfs_y_componentes():
    t = np.ones((5, 5), bool)
    t[:, 2] = False
    t[4, 2] = True
    d = bfs_distancias(t, np.pad(np.ones((1, 1), bool), ((0, 4), (0, 4))))
    assert d[0, 4] == 8                           # rodea por el hueco de abajo
    et, n = componentes(np.eye(4, dtype=bool) | np.eye(4, dtype=bool)[::-1])
    assert n == 1


def test_frontera_en_la_puerta():
    mundo = casa_dos_habitaciones()
    m = MapaLidar(resolucion=0.05, ancho_m=20, alto_m=20)
    pose = (-2.0, 0.0, 0.0)
    for th in np.linspace(0, 2 * math.pi, 8, endpoint=False):
        p = (pose[0], pose[1], th)
        m.integrar_escaneo(p, (0, 0), mundo.escanear(p), alcance=5.0)
    obj = PlanificadorFronteras(m).planificar(pose)
    assert obj is not None
    # La mejor frontera está en el hueco de la puerta (x≈0, |y|<0.45).
    assert abs(obj.xy[0]) < 0.6 and abs(obj.xy[1]) < 0.6, obj
    assert obj.camino and math.dist(obj.camino[0], pose[:2]) < 0.65


def test_scan_matching_reduce_error():
    mundo = casa_dos_habitaciones()
    m = MapaLidar(resolucion=0.05, ancho_m=20, alto_m=20)
    real = [(-3.0 + 0.1 * i, 0.3 * math.sin(i / 5), 0.05 * i) for i in range(25)]
    # Odometría con deriva: error angular acumulado y escala de avance.
    odo = [real[0]]
    for a, b in zip(real, real[1:]):
        d = incremento(a, b)
        odo.append(aplicar(odo[-1], (d[0] * 1.04, d[1], d[2] + math.radians(0.6))))
    corr = CorrectorScanMatching(m, min_ocupadas=50, recalc_campo=1)
    errores_odo, errores_sm = [], []
    for pr, po in zip(real, odo):
        pts = mundo.escanear(pr)
        est = corr.actualizar(po, pts)
        m.integrar_escaneo(est, (0, 0), pts, alcance=5.0)
        errores_odo.append(math.dist(po[:2], pr[:2]))
        errores_sm.append(math.dist(est[:2], pr[:2]))
    assert errores_sm[-1] < 0.5 * errores_odo[-1], (errores_sm[-1], errores_odo[-1])
    assert corr.aceptadas > 0

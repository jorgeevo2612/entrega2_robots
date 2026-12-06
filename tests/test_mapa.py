import math
import numpy as np
from scripts.mapa_ocupacion import MapaOcupacion, bresenham


def test_bresenham_extremos():
    for fin in [(3,0),(0,3),(-3,-2),(2,-3),(0,0)]:
        r = list(bresenham(0,0,*fin))
        assert r[0] == (0,0) and r[-1] == fin
        assert len(r) == max(map(abs, fin))+1


def test_inicial_y_conversion():
    m = MapaOcupacion()
    assert m.log_odds.shape == (600,600)
    assert np.all(m.probabilidades() == .5)
    assert not m.observadas.any()
    for c in [(0,0),(300,300),(599,599)]:
        assert m.mundo_a_celda(*m.celda_a_mundo(*c)) == c


def test_deteccion_y_espacio_libre():
    m = MapaOcupacion(resolucion=.1)
    m.actualizar((.05,.05,0), [.5], [0])
    c,f = m.mundo_a_celda(.55,.05)
    assert m.probabilidades()[f,c] > .5
    c,f = m.mundo_a_celda(.25,.05)
    assert m.probabilidades()[f,c] < .5


def test_sin_deteccion():
    m = MapaOcupacion()
    m.actualizar((0,0,0), [1.], [0])
    assert not np.any(m.log_odds > 0)
    assert np.any(m.log_odds < 0)


def test_orientacion_y_offset():
    m = MapaOcupacion(resolucion=.1)
    m.actualizar((.05,.05,math.pi/2), [.4], [0], offsets=[(.2,0)])
    c,f = m.mundo_a_celda(.05,.65)
    assert m.log_odds[f,c] > 0


def test_saturacion_y_conflicto():
    m = MapaOcupacion(resolucion=.1)
    for _ in range(30):
        m.actualizar((.05,.05,0), [.5,1.], [0,0])
    c,f = m.mundo_a_celda(.55,.05)
    assert m.log_odds[f,c] == m.limite
    assert np.max(np.abs(m.log_odds)) <= m.limite


def test_limite_mapa():
    m = MapaOcupacion(resolucion=.1, ancho_m=1, alto_m=1)
    m.actualizar((.35,.05,0), [.4], [0])
    assert not np.any(m.log_odds > 0)
    assert np.any(m.log_odds < 0)

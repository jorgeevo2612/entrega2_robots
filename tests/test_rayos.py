import math
import numpy as np
from scripts.mapa_ocupacion import MapaOcupacion
from scripts.experimento_mapa import construir_rayos


def test_punto_detectado_fuera_del_eje():
    sensor = {'posicion': np.array([.2, .1, 0.]), 'rotacion': np.eye(3)}
    rayos = construir_rayos([{'detectado': True, 'punto': [.3, .2, .4]}], [sensor])
    np.testing.assert_allclose(rayos[0][1], [.5, .3])
    mapa = MapaOcupacion(resolucion=.05)
    mapa.actualizar_rayos((0., 0., 0.), rayos)
    col, fila = mapa.mundo_a_celda(*rayos[0][1])
    assert mapa.probabilidades()[fila, col] > .65


def test_sin_deteccion_y_pose_rotada():
    sensor = {'posicion': np.array([.2, 0., 0.]),
              'rotacion': np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])}
    rayos = construir_rayos([{'detectado': False, 'punto': None}], [sensor])
    mapa = MapaOcupacion(resolucion=.05)
    mapa.actualizar_rayos((0., 0., math.pi/2), rayos)
    assert np.count_nonzero(mapa.probabilidades() >= .65) == 0
    assert np.count_nonzero(mapa.probabilidades() <= .35) > 0

import math

import numpy as np

from scripts.exploracion import ExploradorMemoria, EscapeConOrientacion
from scripts.mapa_ocupacion import MapaOcupacion


def nuevo(**kwargs):
    return ExploradorMemoria(MapaOcupacion(ancho_m=6, alto_m=6), **kwargs)


def test_visitas_solo_al_entrar():
    e = nuevo()
    for t, x in enumerate([.01, .02, .30, .31, .01]):
        e.registrar(t, (x, .01, 0.))
    assert e.entradas == 3
    assert e.revisitas == 1
    assert np.count_nonzero(e.visitas) == 2


def test_prioriza_zona_no_visitada():
    e = nuevo()
    # Igual distancia y novedad; solo cambia el historial de visitas.
    for s in (.35, .65, .9):
        a = math.radians(50)
        c, f = e.celda_visitas(s*math.cos(a), s*math.sin(a))
        e.visitas[f, c] = 4
    opcion = e.elegir((0., 0., 0.), [1.]*16, (50, -50))
    assert opcion is not None
    assert opcion[1] < 0


def test_prioriza_zona_desconocida():
    e = nuevo()
    # Toda la mitad izquierda del robot (+y) ya es conocida.
    e.mapa.observadas[e.mapa.alto//2:, :] = True
    assert e.elegir((0., 0., 0.), [1.]*16, (50, -50))[1] < 0


def test_rechaza_sector_bloqueado_por_sonar_o_mapa():
    e = nuevo()
    d = [1.]*16
    d[1] = .10
    assert e.puntuar((0., 0., 0.), math.radians(50), d) is None
    c, f = e.mapa.mundo_a_celda(.5, 0.)
    e.mapa.log_odds[f, c] = 5.
    assert e.puntuar((0., 0., 0.), 0., [1.]*16) is None


def test_estancamiento_activa_giro_y_no_se_repite_cada_ciclo():
    e = nuevo()
    pose = (0., 0., 0.)
    for t in range(13):
        e.registrar(t, pose)
    assert e.estancado()
    w = e.decidir(12., pose, [1.]*16)
    assert w[0] == -w[1] and w[0] != 0
    assert e.num_estancamientos == 1
    assert e.decidir(12.05, pose, [1.]*16) == w
    assert e.num_estancamientos == 1


def test_nueva_area_evitar_estancamiento():
    e = nuevo()
    e.registrar(0., (0., 0., 0.))
    e.mapa.observadas[:10, :10] = True  # .25 m2 nuevos
    e.registrar(12., (0., 0., 0.))
    assert not e.estancado()


def test_giro_odométrico_no_activa_escape():
    e = EscapeConOrientacion()
    for t in np.linspace(0, 3.5, 36):
        theta = math.atan2(math.sin(2.9+.6*t), math.cos(2.9+.6*t))
        assert e.actualizar(t, 0., 0., theta, [1.]*16) is None
    assert e.num_atascos == 0


def test_atasco_sin_espacio_trasero_no_retrocede():
    e = EscapeConOrientacion()
    d = [1.]*16
    d[11] = .10
    assert e.actualizar(0., 0., 0., 0., d) is None
    w = e.actualizar(3., 0., 0., 0., d)
    assert w == (1., -1.)
    assert e.num_atascos == 1


def test_atasco_con_espacio_trasero_retrocede():
    e = EscapeConOrientacion()
    d = [1.]*16
    assert e.actualizar(0., 0., 0., 0., d) is None
    assert e.actualizar(3., 0., 0., 0., d) == (-1., -1.)
    d[8] = .1
    assert e.actualizar(3.1, 0., 0., 0., d) == (1., -1.)


def test_ventaja_minima_para_giro_voluntario(monkeypatch):
    pose = (0., 0., 0.)
    d = [1.]*16
    for ventaja, espera_giro in ((.15, True), (.30, False)):
        e = nuevo(ventaja_min=ventaja)
        monkeypatch.setattr(e, 'elegir', lambda *args: (.70, math.radians(50)))
        monkeypatch.setattr(e, 'puntuar', lambda *args: .45)
        w = e.decidir(0., pose, d)
        assert (e.num_giros == 1) == espera_giro
        assert (w[0] == -w[1]) == espera_giro


def test_intervalo_decision_configurable(monkeypatch):
    e = nuevo(intervalo=5.)
    pose = (0., 0., 0.)
    d = [1.]*16
    llamadas = []
    monkeypatch.setattr(e, 'elegir', lambda *args: llamadas.append(True))
    for t in (0., 1., 3., 4.99, 5.):
        e.decidir(t, pose, d)
    assert len(llamadas) == 2


def test_hibrido_respeta_reglas_mientras_hay_progreso():
    from scripts.exploracion import ExploradorHibrido
    from scripts.controladores import ReglasMejoradas
    e = ExploradorHibrido(MapaOcupacion(ancho_m=6, alto_m=6))
    base = ReglasMejoradas(v_base=2.5)
    pose = (0., 0., 0.)
    for t, d in enumerate(([1.]*16, [.1]*16, [1.]*16)):
        assert e.decidir(t, pose, d) == base(d)
    assert e.num_giros == 0


def test_hibrido_interviene_solo_tras_estancamiento_y_reinicia_ventana():
    from scripts.exploracion import ExploradorHibrido
    e = ExploradorHibrido(MapaOcupacion(ancho_m=6, alto_m=6))
    pose = (0., 0., 0.)
    for t in range(13):
        e.registrar(t, pose)
    w = e.decidir(12., pose, [1.]*16)
    assert w[0] == -w[1] and e.num_estancamientos == 1
    objetivo = e.objetivo
    assert objetivo is not None
    assert e.decidir(13., (0., 0., objetivo), [1.]*16) == (2.5, 2.5)
    assert not e.estancado()
    for t in range(14, 24):
        e.registrar(t, (0., 0., objetivo))
        assert e.decidir(t, (0., 0., objetivo), [1.]*16) == (2.5, 2.5)
    assert e.num_giros == 1


def test_hibrido_no_inicia_giro_si_todos_los_sectores_bloqueados():
    from scripts.exploracion import ExploradorHibrido
    e = ExploradorHibrido(MapaOcupacion(ancho_m=6, alto_m=6))
    for t in range(13):
        e.registrar(t, (0., 0., 0.))
    e.decidir(12., (0., 0., 0.), [.1]*16)
    assert e.objetivo is None and e.num_estancamientos == 0

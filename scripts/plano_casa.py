"""Plano de ``escenario_casa``: 7 habitaciones + pasillo en L (14 x 10 m).

Lo usan ``crear_escenario_casa.py`` (construye la escena en CoppeliaSim) y
``tests/sim_exploracion.py`` (mismo plano en el simulador 2D), de modo que lo
probado fuera de Coppelia es exactamente la misma casa.

Casos límite pensados para el explorador:
  H1  Dormitorio grande con puerta normal (caso fácil).
  H2  Salón con PUERTA ESTRECHA (0.80 m) y una mesa en el centro que tapa
      parte de la habitación (sombras que obligan a rodearla).
  H3  Vestidor al que SOLO se entra desde H2 (habitación dentro de otra).
  H4  Habitación en U: un tabique interior crea un rincón oculto que no se
      ve desde la puerta.
  H5  Cocina alargada con sofá/encimera y DOS puertas (forma un bucle con H7).
  H6  Despacho al fondo del pasillo vertical (pasillo largo: reto para la
      odometría y el scan matching).
  H7  Sala de columnas: muchos huecos entre pilares que parecen fronteras.
Pasillo en L: horizontal (y ∈ [-0.6, 0.6]) y vertical (x ∈ [3.0, 4.2]).
El robot empieza en (-6.0, 0.0) mirando hacia +x.
"""

GROSOR = 0.10          # m
ALTO_PARED = 0.80      # m (por encima del LiDAR del Pioneer)
INICIO_ROBOT = (-6.0, 0.0, 0.0)
LIMITES = (-7.0, -5.0, 7.0, 5.0)   # xmin, ymin, xmax, ymax


def _pared_h(y, x0, x1, puertas=()):
    """Pared horizontal en y desde x0 a x1 con huecos [(a, b), ...]."""
    tramos, x = [], x0
    for a, b in sorted(puertas):
        if a > x:
            tramos.append((x, y, a, y))
        x = b
    if x < x1:
        tramos.append((x, y, x1, y))
    return tramos


def _pared_v(x, y0, y1, puertas=()):
    tramos, y = [], y0
    for a, b in sorted(puertas):
        if a > y:
            tramos.append((x, y, x, a))
        y = b
    if y < y1:
        tramos.append((x, y, x, y1))
    return tramos


def paredes():
    """Segmentos (x0, y0, x1, y1) de pared, con grosor ``GROSOR``."""
    p = []
    # Contorno exterior.
    p += _pared_h(-5, -7, 7) + _pared_h(5, -7, 7)
    p += _pared_v(-7, -5, 5) + _pared_v(7, -5, 5)
    # Pasillo horizontal: pared norte (H1, H2) y sur (H4, H5).
    p += _pared_h(0.6, -7, 3.0, puertas=[(-5.5, -4.5), (0.1, 0.9)])      # H2: 0.80 m
    p += _pared_h(-0.6, -7, 3.0, puertas=[(-4.0, -3.1), (1.5, 2.4)])
    # Tabiques entre habitaciones.
    p += _pared_v(-3.0, 0.6, 5)                                           # H1 | H2
    p += _pared_v(-2.5, -5, -0.6)                                         # H4 | H5
    # H3 (vestidor) dentro de H2: solo se entra desde H2.
    p += _pared_h(3.3, 1.5, 3.0, puertas=[(1.9, 2.8)])
    p += _pared_v(1.5, 3.3, 5)
    # Pasillo vertical: oeste (H2/H3) y este (H6/H7).
    p += _pared_v(3.0, 0.6, 5)
    p += _pared_v(4.2, -0.6, 5, puertas=[(0.2, 1.1), (3.0, 3.9)])
    # Fondo del pasillo horizontal hacia H5 (x 3.0–4.2, y = -0.6).
    p += _pared_h(-0.6, 3.0, 4.2)
    # H6 | H7.
    p += _pared_h(1.5, 4.2, 7)
    # H5 | H7 con segunda puerta (bucle H5 - H7 - pasillo).
    p += _pared_v(4.2, -5, -0.6, puertas=[(-3.0, -2.1)])
    # H4: tabique interior que forma la U y el rincón oculto.
    p += _pared_v(-5.0, -5, -2.0)
    return p


def muebles():
    """Rectángulos (x0, y0, x1, y1, alto) de obstáculos interiores."""
    m = [
        (-1.2, 2.2, 0.3, 3.0, 0.45),      # mesa del salón (H2)
        (-2.0, -4.8, 0.5, -4.2, 0.45),    # encimera de la cocina (H5)
        (1.6, -2.6, 3.0, -1.9, 0.45),     # sofá en H5
        (-6.8, 4.0, -5.4, 4.8, 0.45),     # cama/armario en H1
    ]
    # H7: sala de columnas (pilares de 0.2 m en rejilla).
    for x in (5.0, 6.0):
        for y in (-4.0, -2.8, -1.6, -0.4):
            m.append((x - 0.1, y - 0.1, x + 0.1, y + 0.1, ALTO_PARED))
    return m


def rectangulos():
    """Todo como rectángulos (x0, y0, x1, y1) en el plano, para el sim 2D."""
    r = []
    g = GROSOR / 2
    for x0, y0, x1, y1 in paredes():
        r.append((min(x0, x1) - g, min(y0, y1) - g, max(x0, x1) + g, max(y0, y1) + g))
    for x0, y0, x1, y1, _ in muebles():
        r.append((x0, y0, x1, y1))
    return r

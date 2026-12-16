"""Exploración por fronteras (Yamauchi, 1997) con utilidad recompensa/coste.

Frontera: celda libre y transitable que toca alguna celda desconocida. El
hueco de una puerta que el LiDAR aún no ha visto por dentro aparece así de
forma automática, y deja de ser frontera en cuanto esa zona queda mapeada.

Utilidad de cada grupo de fronteras (objetivo = su celda más cercana):

    U = G · (1 + w_dir · cos Δθ) / (1 + d / d0)  -  w_visitas · V

  G   área desconocida (m²) cerca del grupo (ventana de radio ``radio_ganancia``):
      lo que se espera descubrir. Un salón por explorar vale mucho más que la
      sombra de la esquina de un mueble.
  d   coste del camino (m) hasta la frontera. Al DIVIDIR (ganancia por metro)
      una zona grande y lejana puede ganar a una pequeña y cercana.
  Δθ  ángulo entre la orientación del robot y la dirección al objetivo: premia
      seguir de frente ("ir al fondo de la sala") en vez de girarse por cada hueco.
  Las fronteras con G < ``g_rincon`` (rincones, sombras de muebles) se ignoran:
      ir a por ellas obliga a cruzar la casa otra vez para descubrir casi nada.
      Cuando solo quedan esas, la exploración se da por terminada.
  V   área ya recorrida por el robot cerca del objetivo (m²).
La penalización por visitas solo influye al ELEGIR el objetivo; el camino
puede atravesar celdas ya pisadas (p. ej. el pasillo de la casa).
Todo es NumPy: dilatación por desplazamientos y BFS por frentes de onda.
"""
from dataclasses import dataclass, field
import math

import numpy as np

VECINOS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
VECINOS4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def desplazar(m, df, dc, relleno=False):
    """Desplaza una máscara df filas y dc columnas (sin dar la vuelta)."""
    r = np.full_like(m, relleno)
    h, w = m.shape
    r[max(df, 0):h + min(df, 0), max(dc, 0):w + min(dc, 0)] = \
        m[max(-df, 0):h + min(-df, 0), max(-dc, 0):w + min(-dc, 0)]
    return r


def dilatar(m, radio_celdas):
    """Dilatación con disco de radio dado (en celdas)."""
    r = int(math.ceil(radio_celdas))
    out = m.copy()
    for df in range(-r, r + 1):
        for dc in range(-r, r + 1):
            if (df or dc) and df*df + dc*dc <= radio_celdas**2:
                out |= desplazar(m, df, dc)
    return out


def bfs_distancias(transitable, inicio, coste=None, max_iter=100000):
    """Coste de camino mínimo desde ``inicio`` por frentes de onda (8-vecindad).

    ``coste``: array opcional de enteros >= 1 (coste de ENTRAR en cada celda).
    Con coste unitario es un BFS normal. Con costes mayores cerca de las
    paredes, los caminos van por el centro de pasillos y puertas.
    Devuelve un array float con inf en las celdas no alcanzables.
    """
    dist = np.full(transitable.shape, np.inf)
    if coste is None:
        coste = np.ones(transitable.shape, np.int32)
    valores = [int(c) for c in np.unique(coste[transitable])]
    alcanzado = inicio & transitable
    dist[alcanzado] = 0
    pendiente = transitable & ~alcanzado
    # Historial de frentes: frente[k] = celdas alcanzadas con coste k.
    frentes = {0: alcanzado.copy()}
    k = 0
    vacios = 0
    while pendiente.any() and k < max_iter and vacios <= max(valores):
        k += 1
        nuevo = np.zeros_like(alcanzado)
        for c in valores:
            f = frentes.get(k - c)
            if f is None or not f.any():
                continue
            # Dilatación 3x3 separable: 4 desplazamientos en vez de 8.
            fila = f | desplazar(f, 0, 1) | desplazar(f, 0, -1)
            vecinos = fila | desplazar(fila, 1, 0) | desplazar(fila, -1, 0)
            nuevo |= vecinos & pendiente & (coste == c)
        dist[nuevo] = k
        pendiente &= ~nuevo
        frentes[k] = nuevo
        frentes.pop(k - max(valores) - 1, None)
        vacios = 0 if nuevo.any() else vacios + 1
    return dist


def componentes(mascara):
    """Etiquetado de componentes conexas (8-vecindad) sin SciPy."""
    etiquetas = np.zeros(mascara.shape, np.int32)
    pendientes = set(zip(*np.nonzero(mascara)))
    n = 0
    h, w = mascara.shape
    while pendientes:
        n += 1
        pila = [pendientes.pop()]
        while pila:
            f, c = pila.pop()
            etiquetas[f, c] = n
            for df, dc in VECINOS8:
                v = (f + df, c + dc)
                if v in pendientes:
                    pendientes.remove(v)
                    pila.append(v)
    return etiquetas, n


def suma_ventana(m, radio):
    """Suma de ``m`` en una ventana cuadrada (2r+1)^2 centrada en cada celda."""
    r = int(radio)
    ii = np.pad(m.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    h, w = m.shape
    f = np.arange(h)
    c = np.arange(w)
    f0, f1 = np.clip(f - r, 0, h), np.clip(f + r + 1, 0, h)
    c0, c1 = np.clip(c - r, 0, w), np.clip(c + r + 1, 0, w)
    return (ii[f1][:, c1] - ii[f0][:, c1] - ii[f1][:, c0] + ii[f0][:, c0])


@dataclass
class Objetivo:
    celda: tuple          # (fila, col) en la rejilla del mapa
    xy: tuple             # coordenadas en el marco del mapa
    utilidad: float
    ganancia_m2: float
    distancia_m: float
    visitas: float
    tam_celdas: int
    camino: list = field(default_factory=list)   # lista de (x, y)
    centroide: tuple = None                      # centro del grupo de fronteras


class PlanificadorFronteras:

    def __init__(self, mapa, radio_robot=0.30, min_celdas=6, radio_ganancia=1.5,
                 d0=3.0, w_dir=0.5, g_rincon=0.5, w_visitas=0.3,
                 margen=1.5, caducidad=60.0):
        self.mapa = mapa
        self.radio_robot = radio_robot
        self.min_celdas = min_celdas
        self.radio_ganancia = radio_ganancia
        self.d0, self.w_dir, self.w_visitas = d0, w_dir, w_visitas
        self.g_rincon = g_rincon
        self.margen = margen             # zona extra alrededor de lo observado
        self.descartados = []            # (xy, radio, t): objetivos inalcanzables
        self.caducidad = caducidad       # s que dura un descarte (el mapa cambia)
        self.motivo = 'ok'               # por qué planificar() devolvió None
        self.ultimas_fronteras = np.empty((0, 2))

    def descartar(self, xy, radio=0.5, t=0.0):
        self.descartados.append((xy, radio, t))

    def olvidar_descartes(self, t=None):
        """Borra los descartes caducados (o todos si t es None)."""
        if t is None:
            self.descartados = []
        else:
            self.descartados = [d for d in self.descartados if t - d[2] < self.caducidad]

    def _recorte(self, pose):
        """Ventana de trabajo: bounding box de lo observado + margen."""
        m = self.mapa
        filas, cols = np.nonzero(m.observadas)
        c, f = m.mundo_a_celda(pose[0], pose[1])
        mg = int(self.margen / m.resolucion)
        if len(filas) == 0:
            f0, f1, c0, c1 = f - mg, f + mg, c - mg, c + mg
        else:
            f0, f1 = min(filas.min(), f) - mg, max(filas.max(), f) + mg
            c0, c1 = min(cols.min(), c) - mg, max(cols.max(), c) + mg
        f0, c0 = max(f0, 0), max(c0, 0)
        f1, c1 = min(f1 + 1, m.alto), min(c1 + 1, m.ancho)
        return slice(f0, f1), slice(c0, c1)

    def planificar(self, pose, visitas=None, t=None):
        """Devuelve el mejor ``Objetivo`` o None si no quedan fronteras útiles.

        visitas: array opcional con el mismo tamaño que el mapa (veces que el
        robot ha pasado por cada celda), para penalizar zonas ya recorridas.
        Si devuelve None, ``self.motivo`` dice por qué: 'sin_inicio' (el robot
        está dentro de la zona inflada), 'sin_fronteras' o 'pequenas' (de
        verdad no queda nada por explorar) o 'descartadas' (quedan fronteras,
        pero todas se han descartado por inalcanzables).
        """
        if t is not None:
            self.olvidar_descartes(t)
        self.motivo = 'ok'
        m = self.mapa
        res = m.resolucion
        sf, sc = self._recorte(pose)
        libre, ocupada, desconocida = (e[sf, sc] for e in m.estados())
        inflado = dilatar(ocupada, self.radio_robot / res)
        transitable = libre & ~inflado

        # Celdas de salida: las transitables a menos de 2 radios del robot
        # (la odometría puede dejar al robot "dentro" de la zona inflada).
        c, f = m.mundo_a_celda(pose[0], pose[1])
        f -= sf.start
        c -= sc.start
        ff, cc = np.ogrid[:transitable.shape[0], :transitable.shape[1]]
        cerca = (ff - f)**2 + (cc - c)**2 <= (2 * self.radio_robot / res)**2
        inicio = cerca & transitable
        if not inicio.any():
            self.motivo = 'sin_inicio'
            return None
        # Coste 4 en la franja cercana a obstáculos (entre radio_robot y
        # radio_robot + 0.15 m): el camino prefiere el centro de pasillos y
        # puertas, pero puede pasar por una puerta estrecha si no hay otra.
        cerca_obstaculo = dilatar(ocupada, (self.radio_robot + 0.15) / res) & transitable
        coste = np.where(cerca_obstaculo, 4, 1).astype(np.int32)
        dist = bfs_distancias(transitable, inicio, coste)

        hay_desconocida = np.zeros_like(desconocida)
        for df, dc in VECINOS4:
            hay_desconocida |= desplazar(desconocida, df, dc)
        frontera = transitable & hay_desconocida & np.isfinite(dist)
        filas, cols = np.nonzero(frontera)
        self.ultimas_fronteras = np.column_stack(
            [m.origen[0] + (cols + sc.start + .5) * res,
             m.origen[1] + (filas + sf.start + .5) * res]) if len(filas) else np.empty((0, 2))
        if not frontera.any():
            self.motivo = 'sin_fronteras'
            return None

        etiquetas, n = componentes(frontera)
        rg = self.radio_ganancia / res
        ganancia = suma_ventana(desconocida, rg) * res * res
        vis = (suma_ventana(visitas[sf, sc] > 0, rg) * res * res if visitas is not None
               else np.zeros_like(ganancia))
        mejor = None
        hubo_descartadas = False
        for k in range(1, n + 1):
            grupo = etiquetas == k
            tam = int(grupo.sum())
            if tam < self.min_celdas:
                continue
            d = np.where(grupo, dist, np.inf)
            i = np.unravel_index(np.argmin(d), d.shape)
            xy = (m.origen[0] + (i[1] + sc.start + .5) * res,
                  m.origen[1] + (i[0] + sf.start + .5) * res)
            if any(math.dist(xy, q) < r for q, r, _ in self.descartados):
                hubo_descartadas = True
                continue
            g = float(ganancia[grupo].max())
            dm = float(d[i]) * res
            if g < self.g_rincon:
                continue                  # rincón: no merece el viaje
            v = float(vis[i])
            dth = math.atan2(xy[1] - pose[1], xy[0] - pose[0]) - pose[2]
            u = g * (1 + self.w_dir * math.cos(dth)) / (1 + dm / self.d0)
            u -= self.w_visitas * v
            if mejor is None or u > mejor.utilidad:
                ff_, cc_ = np.nonzero(grupo)
                centro = (m.origen[0] + (cc_.mean() + sc.start + .5) * res,
                          m.origen[1] + (ff_.mean() + sf.start + .5) * res)
                mejor = Objetivo((i[0] + sf.start, i[1] + sc.start), xy, u, g, dm, v, tam,
                                 centroide=centro)
        if mejor is None:
            self.motivo = 'descartadas' if hubo_descartadas else 'pequenas'
            return None
        mejor.camino = self._camino(dist, (mejor.celda[0] - sf.start, mejor.celda[1] - sc.start),
                                    sf.start, sc.start)
        return mejor

    def _camino(self, dist, objetivo, f_off, c_off):
        """Descenso por el campo de distancias desde el objetivo hasta el robot."""
        res = self.mapa.resolucion
        ox, oy = self.mapa.origen
        f, c = objetivo
        camino = [(f, c)]
        h, w = dist.shape
        while dist[f, c] > 0:
            mejor = None
            for df, dc in VECINOS8:
                nf, nc = f + df, c + dc
                if 0 <= nf < h and 0 <= nc < w and dist[nf, nc] < dist[f, c]:
                    if mejor is None or dist[nf, nc] < dist[mejor]:
                        mejor = (nf, nc)
            if mejor is None:
                break
            f, c = mejor
            camino.append((f, c))
        camino.reverse()
        return [(ox + (c + c_off + .5) * res, oy + (f + f_off + .5) * res) for f, c in camino]

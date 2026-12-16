"""Corrección de la deriva odométrica con *scan matching* contra el mapa.

Idea (similar a Hector SLAM / correlative scan matching, versión simple):
1. La odometría predice cuánto se ha movido el robot desde el último ciclo y
   se aplica ese incremento a la última pose corregida.
2. Alrededor de esa predicción se prueban pequeñas correcciones (dx, dy, dθ)
   y se puntúa cada una por lo bien que caen los impactos del LiDAR sobre las
   paredes ya mapeadas (campo de verosimilitud = ocupación suavizada).
3. Se acepta la mejor corrección solo si mejora claramente a la predicción.

No se usa la pose del simulador: solo encoders + LiDAR + el propio mapa.
"""
import math

import numpy as np

from .mapa_lidar import componer


def normalizar(a):
    return math.atan2(math.sin(a), math.cos(a))


def incremento(p0, p1):
    """Movimiento relativo de p0 a p1 expresado en el marco de p0."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    c, s = math.cos(p0[2]), math.sin(p0[2])
    return (c*dx + s*dy, -s*dx + c*dy, normalizar(p1[2] - p0[2]))


def aplicar(p, d):
    """Compone la pose p con el incremento d (en el marco de p)."""
    c, s = math.cos(p[2]), math.sin(p[2])
    return (p[0] + c*d[0] - s*d[1], p[1] + s*d[0] + c*d[1], normalizar(p[2] + d[2]))


def suavizar(campo, pasadas=2):
    """Suavizado 3x3 repetido (aproxima un núcleo gaussiano) sin SciPy."""
    out = campo.astype(np.float32)
    for _ in range(pasadas):
        p = np.pad(out, 1, mode='edge')
        out = (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] + p[1:-1, :-2] + p[1:-1, 1:-1] +
               p[1:-1, 2:] + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]) / 9.0
    return out


class CorrectorScanMatching:

    def __init__(self, mapa, rango_xy=0.03, paso_xy=0.01, rango_th=math.radians(5),
                 paso_th=math.radians(0.5), max_puntos=180, min_ocupadas=150,
                 mejora_min=0.0, recalc_campo=5, k_prior=30.0, autocalibrar=True,
                 manhattan=True, ganancia_manhattan=0.2, alinear_paredes=True):
        self.mapa = mapa
        self.dxs = np.arange(-rango_xy, rango_xy + 1e-9, paso_xy)
        self.dths = np.arange(-rango_th, rango_th + 1e-9, paso_th)
        self.max_puntos = max_puntos
        self.min_ocupadas = min_ocupadas
        self.mejora_min = mejora_min
        self.recalc_campo = recalc_campo
        # Penalización por alejarse de la predicción odométrica: en un pasillo
        # largo la dirección longitudinal no está restringida por las paredes y,
        # sin este término, la corrección "resbala" a lo largo del pasillo.
        self.k_prior = k_prior
        # Autocalibración del giro: en Coppelia los encoders sobreestiman el
        # giro (deslizamiento de las ruedas), de forma sistemática. Se estima
        # online k = giro_lidar / giro_odometría por mínimos cuadrados con
        # olvido, usando las correcciones aceptadas, y se aplica a la
        # predicción. Empieza en k = 1 (sin corregir).
        self.autocalibrar = autocalibrar
        self.k_giro = 1.0
        self._sxy, self._sxx = 0.05, 0.05     # prior: equivale a ~13° de giro con k=1
        # Hipótesis de "mundo Manhattan": en una casa casi todas las paredes
        # son paralelas o perpendiculares entre sí. La dirección dominante de
        # las paredes vistas en cada escaneo es una referencia ABSOLUTA de
        # orientación (no acumula error), a diferencia de la odometría y del
        # propio scan matching, que solo corrigen respecto a lo ya mapeado.
        self.manhattan = manhattan
        self.ganancia_manhattan = ganancia_manhattan
        self.phi_ref = None                    # dirección de referencia (mód. 90°)
        # Con alinear_paredes el marco del mapa se gira al principio para que
        # las paredes queden horizontales/verticales (mapa "recto"). El giro
        # aplicado se guarda para poder comparar luego con la pose real.
        self.alinear_paredes = alinear_paredes
        self.giro_inicial = 0.0
        self.pose = (0.0, 0.0, 0.0)          # pose corregida
        self.odo_prev = None
        self._campo = None
        self.n_ocupadas = 0
        self._ciclos = 0
        self.ultima_correccion = (0.0, 0.0, 0.0)
        self.aceptadas = 0
        self.intentos = 0

    @staticmethod
    def direccion_dominante(puntos, salto=3, min_seg=0.03, max_seg=0.25):
        """Dirección dominante (módulo 90°) de los tramos rectos del escaneo,
        en el marco de los puntos. Devuelve (ángulo, consistencia 0..1, n)."""
        if len(puntos) <= salto:
            return 0.0, 0.0, 0
        d = puntos[salto:] - puntos[:-salto]
        L = np.hypot(d[:, 0], d[:, 1])
        ok = (L > min_seg) & (L < max_seg)
        if ok.sum() < 30:
            return 0.0, 0.0, int(ok.sum())
        a = 4 * np.arctan2(d[ok, 1], d[ok, 0])     # x4: ángulos módulo 90°
        S, C = np.sin(a).sum(), np.cos(a).sum()
        return math.atan2(S, C) / 4, math.hypot(S, C) / ok.sum(), int(ok.sum())

    def _manhattan(self, pred, puntos):
        """Corrige la orientación predicha con la dirección de las paredes."""
        phi, R, n = self.direccion_dominante(puntos)
        if R < 0.5:
            return pred
        phi_mapa = phi + pred[2]
        if self.phi_ref is None:
            return pred
        err = math.atan2(math.sin(4 * (phi_mapa - self.phi_ref)),
                         math.cos(4 * (phi_mapa - self.phi_ref))) / 4
        return (pred[0], pred[1], normalizar(pred[2] - self.ganancia_manhattan * R * err))

    def _campo_verosimilitud(self):
        if self._campo is None or self._ciclos % self.recalc_campo == 0:
            p = self.mapa.probabilidades()
            ocupado = np.where(self.mapa.observadas, np.clip((p - 0.5) * 2, 0, 1), 0)
            self._campo = suavizar(ocupado)
            self.n_ocupadas = int(np.count_nonzero(ocupado > 0.3))
        return self._campo

    def puntuar(self, poses, puntos):
        """Puntuación media de los puntos para un array de poses (P,3)."""
        return self.puntuar_puntos(poses, puntos).mean(axis=1)

    def puntuar_puntos(self, poses, puntos):
        """Valor del campo en cada punto (P, N) para cada pose."""
        m = self.mapa
        campo = self._campo if self._campo is not None else self._campo_verosimilitud()
        x, y, th = poses[:, 0:1], poses[:, 1:2], poses[:, 2:3]
        c, s = np.cos(th), np.sin(th)
        px = x + c*puntos[None, :, 0] - s*puntos[None, :, 1]
        py = y + s*puntos[None, :, 0] + c*puntos[None, :, 1]
        # Interpolación bilineal: da gradiente por debajo del tamaño de celda,
        # necesario para detectar correcciones de 1-2 cm.
        u = (px - m.origen[0]) / m.resolucion - 0.5
        v = (py - m.origen[1]) / m.resolucion - 0.5
        c0, f0 = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
        a, b = u - c0, v - f0
        dentro = (c0 >= 0) & (c0 < m.ancho - 1) & (f0 >= 0) & (f0 < m.alto - 1)
        c0, f0 = np.where(dentro, c0, 0), np.where(dentro, f0, 0)
        val = ((1 - a) * (1 - b) * campo[f0, c0] + a * (1 - b) * campo[f0, c0 + 1] +
               (1 - a) * b * campo[f0 + 1, c0] + a * b * campo[f0 + 1, c0 + 1])
        return np.where(dentro, val, 0.0)

    def actualizar(self, pose_odo, puntos):
        """Recibe la pose odométrica y los impactos (marco robot).

        Devuelve la pose corregida. Llamar ANTES de integrar el escaneo en el
        mapa, para comparar con lo que ya se conocía.
        """
        self._ciclos += 1
        if self.odo_prev is None:
            self.odo_prev = pose_odo
            self.pose = pose_odo
            if self.manhattan:
                # La referencia de las paredes se toma SOLO del primer escaneo:
                # es el único instante en que la orientación es exacta (el
                # robot aún no se ha movido). Antes se promediaban 20 ciclos con
                # el robot ya girando y la odometría sin calibrar, y la
                # referencia quedaba torcida 2-3°.
                phi, R, n = self.direccion_dominante(np.asarray(puntos, float).reshape(-1, 2))
                if R >= 0.5:
                    phi_mapa = phi + pose_odo[2]
                    if self.alinear_paredes:
                        # girar el marco del mapa para que las paredes queden
                        # a 0°/90° (giro de menos de 45°)
                        self.giro_inicial = -math.atan2(math.sin(4 * phi_mapa),
                                                        math.cos(4 * phi_mapa)) / 4
                        c, s_ = math.cos(self.giro_inicial), math.sin(self.giro_inicial)
                        x, y, th = pose_odo
                        self.pose = (c * x - s_ * y, s_ * x + c * y,
                                     normalizar(th + self.giro_inicial))
                        self.phi_ref = 0.0
                    else:
                        self.phi_ref = math.atan2(math.sin(4 * phi_mapa),
                                                  math.cos(4 * phi_mapa)) / 4
            return self.pose
        th_prev = self.pose[2]
        inc = incremento(self.odo_prev, pose_odo)
        inc = (inc[0], inc[1], inc[2] * self.k_giro)
        pred = aplicar(self.pose, inc)
        self.odo_prev = pose_odo
        self.pose = pred
        self.ultima_correccion = (0.0, 0.0, 0.0)
        puntos = np.asarray(puntos, float).reshape(-1, 2)
        if self.manhattan:
            pred = self._manhattan(pred, puntos)
            self.pose = pred
        self._campo_verosimilitud()
        if len(puntos) < 20 or self.n_ocupadas < self.min_ocupadas:
            return self.pose
        if len(puntos) > self.max_puntos:
            puntos = puntos[np.linspace(0, len(puntos) - 1, self.max_puntos).astype(int)]
        # Solo puntúan los impactos que, con la pose predicha, caen cerca de
        # paredes ya conocidas. Los que caen en zona nueva se excluyen: si no,
        # el ajuste "tira hacia atrás" para que caigan sobre lo ya mapeado
        # (sesgo típico al avanzar por un pasillo hacia zona desconocida).
        conocidos = self.puntuar_puntos(np.array([pred]), puntos)[0] > 0.3
        if conocidos.sum() < 20:
            return self.pose
        puntos = puntos[conocidos]
        self.intentos += 1
        gx, gy, gt = np.meshgrid(self.dxs, self.dxs, self.dths, indexing='ij')
        # Las correcciones (dx, dy) se aplican en el marco del mapa.
        cand = np.column_stack((pred[0] + gx.ravel(), pred[1] + gy.ravel(), pred[2] + gt.ravel()))
        punt = self.puntuar(cand, puntos) - self.k_prior * (gx.ravel()**2 + gy.ravel()**2)
        base = float(self.puntuar(np.array([pred]), puntos)[0])
        i = int(np.argmax(punt))
        if punt[i] > base + self.mejora_min:
            self.pose = (float(cand[i, 0]), float(cand[i, 1]), normalizar(float(cand[i, 2])))
            self.ultima_correccion = (self.pose[0] - pred[0], self.pose[1] - pred[1],
                                      normalizar(self.pose[2] - pred[2]))
            self.aceptadas += 1
        if self.autocalibrar and abs(inc[2]) > math.radians(0.5):
            # giro "medido" por el LiDAR en este ciclo frente al de los encoders
            d_odo = inc[2] / self.k_giro
            d_lidar = normalizar(self.pose[2] - th_prev)
            olvido = 0.995
            self._sxy = olvido * self._sxy + d_odo * d_lidar
            self._sxx = olvido * self._sxx + d_odo * d_odo
            self.k_giro = min(1.2, max(0.6, self._sxy / self._sxx))
        return self.pose

"""Exploración local con memoria espacial; sin planificador global."""
from collections import deque
import math

import numpy as np

from .controladores import ANGULOS_SONAR, Escape, ReglasMejoradas


def normalizar(angulo):
    return math.atan2(math.sin(angulo), math.cos(angulo))


class EscapeConOrientacion(Escape):
    """No confunde un giro normal con un atasco por falta de traslación."""

    def __init__(self, giro_min=math.radians(25), **kwargs):
        super().__init__(**kwargs)
        self.giro_min = giro_min
        self.historial = deque()

    def actualizar(self, t, x, y, theta, d):
        if self.fase == 'atras':
            if t - self.t_fase < self.t_atras and min(d[8:16]) > .2:
                return -self.v, -self.v
            self.fase, self.t_fase = 'giro', t
        if self.fase == 'giro':
            if t - self.t_fase < self.t_giro:
                g = self.v * self.sentido
                return g, -g
            self.fase = None
            self.historial.clear()

        self.historial.append((t, x, y, theta))
        while self.historial and t - self.historial[0][0] > self.ventana:
            self.historial.popleft()
        t0, x0, y0, _ = self.historial[0]
        if t - t0 < .9 * self.ventana:
            return None
        giros = [p[3] for p in self.historial]
        giro = sum(abs(normalizar(b-a)) for a, b in zip(giros, giros[1:]))
        if math.hypot(x-x0, y-y0) >= self.desp_min or giro >= self.giro_min:
            return None
        self.num_atascos += 1
        self.sentido = 1 if sum(d[:4]) >= sum(d[4:8]) else -1
        self.historial.clear()
        self.t_fase = t
        # Comprobar el espacio trasero ANTES de ordenar el retroceso.
        if min(d[8:16]) > .2:
            self.fase = 'atras'
            return -self.v, -self.v
        self.fase = 'giro'
        g = self.v * self.sentido
        return g, -g


class ExploradorMemoria:
    """Amplía las reglas P1 con decisiones locales basadas en el mapa.

    Cuenta entradas en celdas de 25 cm, no ciclos de simulación. La
    navegación de avance y frenado sigue delegada al controlador P1.
    """
    def __init__(self, mapa, v_base=2.5, umbral_frente=.35,
                 resolucion_visitas=.25, ventana=12., ganancia_min=.20,
                 intervalo=3., pesos=(.45, .90, .70), ventaja_min=.15):
        if min(resolucion_visitas, ventana, ganancia_min, intervalo) <= 0:
            raise ValueError('Parámetros de exploración deben ser positivos')
        if not math.isfinite(ventaja_min) or ventaja_min < 0:
            raise ValueError('La ventaja mínima debe ser finita y no negativa')
        self.ventaja_min = ventaja_min
        self.mapa = mapa
        self.reglas = ReglasMejoradas(v_base=v_base, umbral_frente=umbral_frente)
        self.res_visitas = resolucion_visitas
        self.visitas = np.zeros((math.ceil(mapa.alto*mapa.resolucion/resolucion_visitas),
                                 math.ceil(mapa.ancho*mapa.resolucion/resolucion_visitas)),
                                dtype=np.int32)
        self.ultima_celda = None
        self.entradas = self.revisitas = 0
        self.ventana, self.ganancia_min = ventana, ganancia_min
        self.intervalo, self.pesos = intervalo, pesos
        self.progreso = deque()
        self.ultimo_muestreo = -math.inf
        self.proxima_decision = 0.
        self.objetivo = None
        self.inicio_giro = 0.
        self.num_giros = self.num_estancamientos = 0
        self.umbral_ocupado = math.log(.65/.35)

    def celda_visitas(self, x, y):
        ox, oy = self.mapa.origen
        return (math.floor((x-ox)/self.res_visitas),
                math.floor((y-oy)/self.res_visitas))

    def registrar(self, t, pose):
        col, fila = self.celda_visitas(*pose[:2])
        if 0 <= fila < self.visitas.shape[0] and 0 <= col < self.visitas.shape[1]:
            if (col, fila) != self.ultima_celda:
                self.entradas += 1
                self.revisitas += int(self.visitas[fila, col] > 0)
                self.visitas[fila, col] += 1
                self.ultima_celda = col, fila
        else:
            self.ultima_celda = None
        if t - self.ultimo_muestreo >= 1.:
            area = np.count_nonzero(self.mapa.observadas)*self.mapa.resolucion**2
            self.progreso.append((t, area))
            self.ultimo_muestreo = t
            while len(self.progreso) > 1 and t-self.progreso[1][0] >= self.ventana:
                self.progreso.popleft()

    def estancado(self):
        if len(self.progreso) < 2:
            return False
        t0, a0 = self.progreso[0]
        t1, a1 = self.progreso[-1]
        return t1-t0 >= self.ventana and a1-a0 < self.ganancia_min

    def espacio(self, angulo, d):
        # Sector de +-30 grados; los sensores laterales duplicados se incluyen.
        sector = [v for a, v in zip(ANGULOS_SONAR, d)
                  if abs(normalizar(a-angulo)) <= math.radians(30)+1e-8]
        if not sector or not all(math.isfinite(v) for v in sector):
            return 0.
        return max(0., min(1., min(sector)))

    def puntuar(self, pose, angulo, d):
        """Devuelve None si el sector no es un candidato local admisible."""
        libre = self.espacio(angulo, d)
        if libre < max(.38, self.reglas.umbral_frente):
            return None
        x, y, theta = pose
        a = theta + angulo
        # No planificamos una ruta: solo inspeccionamos el entorno inmediato.
        # Evitar direcciones cuyo eje atraviesa una celda ocupada conocida.
        alcance = min(.9, libre)
        for s in np.linspace(.25, alcance, max(2, math.ceil(alcance/self.mapa.resolucion))):
            c, f = self.mapa.mundo_a_celda(x+s*math.cos(a), y+s*math.sin(a))
            if not self.mapa._dentro(c, f) or self.mapa.log_odds[f, c] >= self.umbral_ocupado:
                return None
        novedades, visitas = [], []
        radio = max(1, math.ceil(.30/self.mapa.resolucion))
        for s in (.35, .65, .9):
            s = min(s, alcance)
            px, py = x+s*math.cos(a), y+s*math.sin(a)
            c, f = self.mapa.mundo_a_celda(px, py)
            zona = self.mapa.observadas[max(0,f-radio):f+radio+1,
                                        max(0,c-radio):c+radio+1]
            novedades.append(1-float(zona.mean()) if zona.size else 0.)
            vc, vf = self.celda_visitas(px, py)
            if 0 <= vf < self.visitas.shape[0] and 0 <= vc < self.visitas.shape[1]:
                # Penalización acotada para no dominar todos los criterios.
                visitas.append(1-math.exp(-float(self.visitas[vf, vc])))
            else:
                visitas.append(1.)
        alpha, beta, gamma = self.pesos
        return (alpha*libre + beta*float(np.mean(novedades))
                - gamma*float(np.mean(visitas)) - .12*abs(angulo)/math.pi)

    def elegir(self, pose, d, candidatos):
        opciones = []
        for grados in candidatos:
            a = math.radians(grados)
            s = self.puntuar(pose, a, d)
            if s is not None:
                opciones.append((s, a))
        return max(opciones, key=lambda par: par[0]) if opciones else None

    def cancelar_giro(self, t):
        self.objetivo = None
        self.reglas.sentido = 0
        self.proxima_decision = t+self.intervalo

    def _girar(self, t, theta):
        error = normalizar(self.objetivo-theta)
        if abs(error) <= math.radians(10) or t-self.inicio_giro >= 6.5:
            self.cancelar_giro(t)
            return None
        g = math.copysign(self.reglas.v_giro, error)
        return g, -g

    def decidir(self, t, pose, d):
        """Llamar después de registrar() y de la capa de escape."""
        theta = pose[2]
        if self.objetivo is not None:
            w = self._girar(t, theta)
            if w is not None:
                return w
        estancado = self.estancado()
        if t < self.proxima_decision or (self.reglas.sentido != 0 and not estancado):
            return self.reglas(d)
        self.proxima_decision = t+self.intervalo
        frente = min(d[2:6])
        bloqueado = frente < self.reglas.umbral_frente
        if estancado:
            candidatos = (50, -50, 90, -90, 130, -130, 180)
        elif bloqueado:
            candidatos = (50, -50, 90, -90)
        else:
            # Dejar actuar a las reglas de protección lateral.
            if min(d[0], d[1], d[6], d[7]) < self.reglas.umbral_lado:
                return self.reglas(d)
            candidatos = (0, 50, -50)
        opcion = self.elegir(pose, d, candidatos)
        if opcion is None:
            return self.reglas(d)
        puntuacion, angulo = opcion
        recto = self.puntuar(pose, 0., d)
        if not bloqueado and not estancado and recto is not None:
            if puntuacion < recto+self.ventaja_min:
                return self.reglas(d)
        if abs(angulo) < 1e-8:
            return self.reglas(d)
        self.objetivo = normalizar(theta+angulo)
        self.inicio_giro = t
        self.num_giros += 1
        self.reglas.sentido = 0
        if estancado:
            self.num_estancamientos += 1
            self.progreso.clear()
        return self._girar(t, theta)


class ExploradorHibrido(ExploradorMemoria):
    """Reglas P1 mientras hay progreso; memoria solo para salir de mesetas.

    Tras un cambio de rumbo se reinicia la ventana de progreso para dar
    tiempo al controlador reactivo a avanzar antes de volver a intervenir.
    No planifica rutas ni sustituye la evitación de obstáculos de la P1.
    """

    def decidir(self, t, pose, d):
        theta = pose[2]
        if self.objetivo is not None:
            # Un giro exploratorio no tiene prioridad sobre una proximidad crítica.
            w = self._girar(t, theta) if min(d) >= .08 else None
            if w is not None:
                return w
            self.cancelar_giro(t)
            self.progreso.clear()
            self.ultimo_muestreo = -math.inf
            return self.reglas(d)

        if not self.estancado() or t < self.proxima_decision:
            return self.reglas(d)

        self.proxima_decision = t + self.intervalo
        opcion = self.elegir(pose, d, (50, -50, 90, -90, 130, -130, 180))
        if opcion is None or min(d) < .08:
            return self.reglas(d)

        _, angulo = opcion
        self.objetivo = normalizar(theta + angulo)
        self.inicio_giro = t
        self.num_giros += 1
        self.num_estancamientos += 1
        self.reglas.sentido = 0
        self.progreso.clear()
        return self._girar(t, theta)

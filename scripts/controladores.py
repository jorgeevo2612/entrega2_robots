'''
controladores.py

Controladores para el Pioneer P3DX. Todos reciben la lista de 16 lecturas
de los sonares (metros, 1.0 = no detecta nada) y devuelven (w_r, w_l):
velocidad angular de la rueda derecha e izquierda (rad/s).

    w_r == w_l  -> recto
    w_r >  w_l  -> gira a la izquierda
    w_l >  w_r  -> gira a la derecha

Índices de los sonares (0 = delante, + = izquierda):
    0:+90  1:+50  2:+30  3:+10  4:-10  5:-30  6:-50  7:-90   (delanteros)
    8:-90  9:-130 10:-150 11:-170 12:+170 13:+150 14:+130 15:+90 (traseros)
'''

import math

ANGULOS_SONAR = [math.radians(a) for a in
                 (90, 50, 30, 10, -10, -30, -50, -90,
                  -90, -130, -150, -170, 170, 150, 130, 90)]


# ---------------------------------------------------------------------------
# 0. Controlador original del profesor (scripts/avoid.py), como referencia
# ---------------------------------------------------------------------------
def avoid_original(readings):
    if (readings[3] < 0.1) or (readings[4] < 0.2):
        w_r, w_l = -0.8, +0.1
    elif readings[1] < 0.1:
        w_r, w_l = +0.6, +1.3
    elif readings[5] < 0.4:
        w_r, w_l = +0.9, +0.1
    else:
        w_r, w_l = +1.5, +1.5
    return w_r, w_l


# ---------------------------------------------------------------------------
# 1. Reglas mejoradas: usa los 8 sonares delanteros, es simétrico y
#    mantiene el sentido de giro mientras el frente siga bloqueado
#    (histéresis) para no oscilar en las esquinas.
# ---------------------------------------------------------------------------
class ReglasMejoradas:

    def __init__(self, v_base=1.5, v_giro=1.0, umbral_frente=0.35,
                 umbral_lado=0.25, dist_frenado=0.8):
        self.v_base = v_base              # velocidad en recto (rad/s)
        self.v_giro = v_giro              # velocidad al girar sobre sí mismo
        self.umbral_frente = umbral_frente
        self.umbral_lado = umbral_lado
        self.dist_frenado = dist_frenado  # empieza a frenar por debajo de esto
        self.sentido = 0                  # +1 izquierda, -1 derecha, 0 ninguno

    def __call__(self, d):
        frente = min(d[2], d[3], d[4], d[5])   # cono de ±30°
        izq = min(d[0], d[1])                  # lateral izquierdo
        der = min(d[6], d[7])                  # lateral derecho

        # Regla 1: algo delante -> girar sobre sí mismo hacia el lado más libre
        if frente < self.umbral_frente:
            if self.sentido == 0:              # se decide una vez y se mantiene
                libre_izq = sum(d[0:4])
                libre_der = sum(d[4:8])
                self.sentido = +1 if libre_izq >= libre_der else -1
            g = self.v_giro * self.sentido
            return +g, -g
        self.sentido = 0

        # Velocidad proporcional a lo despejado que esté el frente
        v = self.v_base * min(1.0, frente / self.dist_frenado)
        v = max(v, 0.3 * self.v_base)

        # Regla 2 y 3: algo a un lado -> girar suavemente hacia el otro
        if izq < self.umbral_lado and izq <= der:
            return 0.4 * v, v                  # gira a la derecha
        if der < self.umbral_lado:
            return v, 0.4 * v                  # gira a la izquierda

        # Regla 4: libre -> recto
        return v, v


# ---------------------------------------------------------------------------
# 2. Braitenberg con pesos (versión parametrizable de scripts/braitenberg.py)
# ---------------------------------------------------------------------------
class Braitenberg:

    def __init__(self, v_base=2.0, dist_no_deteccion=0.5, dist_max_deteccion=0.2):
        self.v_base = v_base
        self.d_no = dist_no_deteccion
        self.d_max = dist_max_deteccion
        self.pesos_l = [-0.2, -0.4, -0.6, -0.8, -1.0, -1.2, -1.4, -1.6] + [0.0] * 8
        self.pesos_r = [-1.6, -1.4, -1.2, -1.0, -0.8, -0.6, -0.4, -0.2] + [0.0] * 8

    def __call__(self, d):
        w_r = w_l = self.v_base
        for i, dist in enumerate(d):
            if dist < self.d_no:
                dist = max(dist, self.d_max)
                activacion = 1 - (dist - self.d_max) / (self.d_no - self.d_max)
                w_l += self.pesos_l[i] * activacion
                w_r += self.pesos_r[i] * activacion
        return w_r, w_l


# ---------------------------------------------------------------------------
# 3. Campos de potencial artificial: cada obstáculo detectado empuja al robot
#    en sentido contrario y una fuerza constante tira de él hacia delante.
# ---------------------------------------------------------------------------
class CamposPotencial:

    def __init__(self, v_base=1.5, d0=0.6, k_rep=0.4, k_giro=2.0, f_avance=1.0):
        self.v_base = v_base      # velocidad máxima en recto
        self.d0 = d0              # distancia de influencia de los obstáculos
        self.k_rep = k_rep        # ganancia de repulsión
        self.k_giro = k_giro      # ganancia de giro
        self.f_avance = f_avance  # fuerza de atracción hacia delante

    def __call__(self, d):
        fx, fy = self.f_avance, 0.0
        for i in range(8):                      # sonares delanteros
            if d[i] < self.d0:
                dist = max(d[i], 0.05)
                fuerza = self.k_rep * (1.0 / dist - 1.0 / self.d0)
                fx -= fuerza * math.cos(ANGULOS_SONAR[i])
                fy -= fuerza * math.sin(ANGULOS_SONAR[i])
        theta = math.atan2(fy, fx)              # dirección deseada (+ izquierda)
        v = self.v_base * max(math.cos(theta), 0.0)   # frena si debe girar mucho
        w = self.k_giro * theta
        return v + w, v - w


# ---------------------------------------------------------------------------
# Odometría: estima la pose (x, y, theta) del robot integrando el giro de las
# ruedas (encoders = posición angular de cada motor). Es la única fuente de
# "posición" que usa el robot; NO se usa la posición global del simulador.
# El origen (0, 0, 0) es la pose en la que arranca el robot.
# ---------------------------------------------------------------------------
class Odometria:

    RADIO_RUEDA = 0.0975    # m (Pioneer P3DX, rueda de 195 mm)
    DIST_RUEDAS = 0.331     # m (separación entre ruedas)

    def __init__(self, sim, motor_izq, motor_der):
        self.sim = sim
        self.motor_izq = motor_izq
        self.motor_der = motor_der
        self.ang_izq = sim.getJointPosition(motor_izq)
        self.ang_der = sim.getJointPosition(motor_der)
        self.x = self.y = self.theta = 0.0
        self.distancia = 0.0

    @staticmethod
    def _dif_angulo(a, b):
        '''Diferencia a - b normalizada a [-pi, pi] (el encoder da vueltas).'''
        return math.atan2(math.sin(a - b), math.cos(a - b))

    def actualizar(self):
        izq = self.sim.getJointPosition(self.motor_izq)
        der = self.sim.getJointPosition(self.motor_der)
        d_izq = self.RADIO_RUEDA * self._dif_angulo(izq, self.ang_izq)
        d_der = self.RADIO_RUEDA * self._dif_angulo(der, self.ang_der)
        self.ang_izq, self.ang_der = izq, der

        ds = (d_der + d_izq) / 2.0                     # avance del centro
        dtheta = (d_der - d_izq) / self.DIST_RUEDAS    # giro
        self.x += ds * math.cos(self.theta + dtheta / 2.0)
        self.y += ds * math.sin(self.theta + dtheta / 2.0)
        self.theta = math.atan2(math.sin(self.theta + dtheta),
                                math.cos(self.theta + dtheta))
        self.distancia += abs(ds)
        return self.x, self.y, self.theta


def alinear_odometria(real, odo, dist_ref=0.3):
    '''SOLO PARA EVALUAR: lleva la trayectoria odométrica (marco del robot)
    al marco del mundo para compararla con la posición real del simulador.
    Usa el primer tramo recorrido (dist_ref metros) para estimar el giro.
    real, odo: listas de (x, y). Devuelve la lista odo alineada.'''
    if not real:
        return []
    x0, y0 = real[0]
    giro = 0.0
    for (xr, yr), (xo, yo) in zip(real, odo):
        if math.hypot(xo, yo) >= dist_ref:
            giro = math.atan2(yr - y0, xr - x0) - math.atan2(yo, xo)
            break
    c, s = math.cos(giro), math.sin(giro)
    return [(x0 + c * xo - s * yo, y0 + s * xo + c * yo) for xo, yo in odo]


# ---------------------------------------------------------------------------
# Maniobra de escape: si el robot casi no se ha movido en `ventana` segundos,
# retrocede (si no hay nada detrás) y gira hacia el lado más libre.
# Se combina con cualquiera de los controladores anteriores.
# La posición (x, y) que recibe es la estimada por ODOMETRÍA.
# ---------------------------------------------------------------------------
class Escape:

    def __init__(self, ventana=3.0, desplazamiento_min=0.10,
                 t_atras=1.0, t_giro=1.2, v=1.0):
        self.ventana = ventana
        self.desp_min = desplazamiento_min
        self.t_atras = t_atras
        self.t_giro = t_giro
        self.v = v
        self.historial = []        # [(t, x, y)]
        self.fase = None           # None, 'atras' o 'giro'
        self.t_fase = 0.0
        self.sentido = +1
        self.num_atascos = 0

    def actualizar(self, t, x, y, d):
        '''x, y: posición estimada por odometría.
        Devuelve (w_r, w_l) si está escapando, o None si no hace falta.'''
        if self.fase == 'atras':
            if t - self.t_fase < self.t_atras and min(d[9:15]) > 0.2:
                return -self.v, -self.v
            self.fase, self.t_fase = 'giro', t
        if self.fase == 'giro':
            if t - self.t_fase < self.t_giro:
                g = self.v * self.sentido
                return +g, -g
            self.fase = None
            self.historial = []

        self.historial.append((t, x, y))
        while self.historial and t - self.historial[0][0] > self.ventana:
            self.historial.pop(0)
        t0, x0, y0 = self.historial[0]
        if t - t0 >= 0.9 * self.ventana and math.hypot(x - x0, y - y0) < self.desp_min:
            self.num_atascos += 1
            self.sentido = +1 if sum(d[0:4]) >= sum(d[4:8]) else -1
            self.fase, self.t_fase = 'atras', t
            self.historial = []
            return -self.v, -self.v
        return None

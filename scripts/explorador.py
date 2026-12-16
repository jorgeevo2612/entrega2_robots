"""Lógica de un ciclo de exploración, independiente del simulador.

La usan ``explorar_lidar.py`` (CoppeliaSim, tiempo real) y
``tests/sim_exploracion.py`` (mundo 2D sintético), de modo que lo probado
fuera de Coppelia es exactamente lo que corre dentro.
"""
import math

import numpy as np


class Explorador:

    def __init__(self, mapa, planificador, seguidor, corrector=None, origen_lidar=(0, 0),
                 alcance=5.0, apertura=None, paso_rayos=2, replan=3.0, t_atasco=8.0,
                 histeresis=0.3):
        self.mapa, self.planif, self.seguidor = mapa, planificador, seguidor
        self.corrector = corrector
        self.origen_lidar, self.alcance, self.apertura = origen_lidar, alcance, apertura
        self.paso_rayos, self.replan, self.t_atasco = paso_rayos, replan, t_atasco
        self.histeresis = histeresis
        self.visitas = np.zeros(mapa.log_odds.shape, np.int32)
        self.objetivo = None
        self.t_plan = -1e9
        self.progreso = None
        self.celda_prev = None
        self.sin_fronteras = 0
        self.terminado = False
        self.objetivos = 0
        self.recuperar_hasta = -1.0
        self.n_descartes = 0
        self.eventos = []            # (t, tipo, x, y) para analizar el comportamiento

    def _visitar(self, pose):
        c, f = self.mapa.mundo_a_celda(pose[0], pose[1])
        if (c, f) != self.celda_prev and 0 <= f < self.visitas.shape[0] \
                and 0 <= c < self.visitas.shape[1]:
            self.visitas[f, c] += 1
            self.celda_prev = (c, f)

    def _decidir(self, t, pose):
        if self.progreso is None or math.dist(pose[:2], self.progreso[1]) > 0.25:
            self.progreso = (t, pose[:2])
        if t - self.progreso[0] > self.t_atasco and self.objetivo is not None:
            self.planif.descartar(self.objetivo.xy, t=t)   # no consigue llegar: descartar
            self.n_descartes += 1
            self.eventos.append((round(t, 2), 'descartado', *self.objetivo.xy))
            self.recuperar_hasta = t + 2.5        # maniobra de recuperación
            self.objetivo = None
            self.progreso = (t, pose[:2])
        if not (self.seguidor.estado == 'llegado' or t - self.t_plan >= self.replan
                or (self.objetivo is None and t - self.t_plan >= 1.0)):
            return
        self.t_plan = t
        nuevo = self.planif.planificar(pose, self.visitas, t)
        if nuevo is None:
            motivo = self.planif.motivo
            self.objetivo = None
            self.seguidor.fijar([])
            self.eventos.append((round(t, 2), motivo, *pose[:2]))
            if motivo == 'descartadas':
                # Quedan fronteras, pero todas se dieron por inalcanzables. No es
                # el final: el mapa ha cambiado desde entonces, así que se
                # olvidan los descartes y se vuelve a intentar.
                self.planif.olvidar_descartes()
                self.t_plan = -1e9
            elif motivo == 'sin_inicio':
                # Según el mapa el robot está pegado a un obstáculo:
                # maniobra de recuperación y volver a planificar.
                self.recuperar_hasta = t + 1.5
            else:
                # 'sin_fronteras' / 'pequenas': de verdad no queda nada útil.
                self.sin_fronteras += 1
                if self.sin_fronteras >= 3 and t > 10:
                    self.terminado = True
            return
        self.sin_fronteras = 0
        viejo = self.objetivo
        if (viejo is None or self.seguidor.estado == 'llegado'
                or nuevo.utilidad > viejo.utilidad + self.histeresis
                or math.dist(nuevo.xy, viejo.xy) < 0.5):
            if viejo is None or math.dist(nuevo.xy, viejo.xy) >= 0.5:
                self.objetivos += 1
                self.eventos.append((round(t, 2), 'objetivo', *nuevo.xy))
            self.objetivo = nuevo
            self.seguidor.fijar(nuevo.camino, nuevo.centroide)
        else:
            viejo.utilidad = nuevo.utilidad     # histéresis: mantener el objetivo

    def ciclo(self, t, pose_odo, puntos):
        """Un ciclo completo. Devuelve (w_r, w_l, pose_estimada)."""
        pose = self.corrector.actualizar(pose_odo, puntos) if self.corrector else pose_odo
        self.mapa.integrar_escaneo(pose, self.origen_lidar, puntos, alcance=self.alcance,
                                   paso=self.paso_rayos, apertura=self.apertura)
        self._visitar(pose)
        self._decidir(t, pose)
        if t < self.recuperar_hasta:
            # Atascado: retroceder girando para salir del sitio antes de seguir.
            from .navegacion import ruedas
            return (*ruedas(-0.08, 0.6), pose)
        w_r, w_l = self.seguidor.control(pose, puntos)
        if self.objetivo is None and self.seguidor.estado == 'sin_camino':
            w_r, w_l = 1.0, -1.0           # sin objetivo: girar en el sitio para ver más
        return w_r, w_l, pose

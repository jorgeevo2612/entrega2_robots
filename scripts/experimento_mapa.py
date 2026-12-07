"""Experimento P2: comparación del controlador reactivo y exploración con memoria."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .controladores import Odometria, ReglasMejoradas, Escape
from .mapa_ocupacion import MapaOcupacion
from .exploracion import ExploradorMemoria, ExploradorHibrido, EscapeConOrientacion


def construir_rayos(lecturas, geometria, alcance=1.0):
    """Proyecta los puntos 3D del sonar al plano del marco cinemático."""
    if len(lecturas) != len(geometria):
        raise ValueError('Número de lecturas y sensores diferente')
    rayos = []
    for lectura, sensor in zip(lecturas, geometria):
        origen = np.asarray(sensor['posicion'], dtype=float)
        rotacion = np.asarray(sensor['rotacion'], dtype=float)
        detectado = lectura['detectado']
        if detectado:
            punto = np.asarray(lectura['punto'], dtype=float)
        else:
            punto = np.array([0., 0., alcance])
        extremo = origen + rotacion @ punto
        rayos.append((origen[:2], extremo[:2], detectado))
    return rayos


def guardar_vista(mapa, trayectoria, salida, escena):
    p = mapa.probabilidades()
    ox, oy = mapa.origen
    r = mapa.resolucion
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.imshow(p, cmap='gray_r', vmin=0, vmax=1, origin='lower',
              interpolation='nearest',
              extent=(ox, ox+mapa.ancho*r, oy, oy+mapa.alto*r))
    tr = np.asarray(trayectoria)
    if len(tr):
        ax.plot(*tr.T, linewidth=1, label='Trayectoria odométrica')
        ax.scatter(*tr[0], marker='o', label='Inicio', s=28)
        ax.scatter(*tr[-1], marker='x', label='Fin', s=36)
        ax.legend(loc='best')
    filas, cols = np.where(mapa.observadas)
    if len(cols):
        ax.set_xlim(ox+cols.min()*r-.4, ox+(cols.max()+1)*r+.4)
        ax.set_ylim(oy+filas.min()*r-.4, oy+(filas.max()+1)*r+.4)
    ax.set(xlabel='x odométrico (m)', ylabel='y odométrico (m)',
           title=f'Mapa en tiempo real — {escena}')
    fig.tight_layout()
    fig.savefig(salida/'vista_mapa.png', dpi=160)
    plt.close(fig)


def main():
    from core import Coppelia, P3DX
    from .geometria_sonar import obtener_geometria

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--escena', default='simple', help='Etiqueta; cargar escena manualmente')
    parser.add_argument('--duracion', type=float, default=120.)
    parser.add_argument('--v-base', type=float, default=1.5)
    parser.add_argument('--umbral', type=float, default=.35)
    parser.add_argument('--resolucion', type=float, default=.05)
    parser.add_argument('--modo', choices=('reactivo', 'memoria', 'hibrido'), default='reactivo')
    parser.add_argument('--ventana-exploracion', type=float, default=12.)
    parser.add_argument('--ganancia-min', type=float, default=.20, help='m² nuevos en la ventana')
    parser.add_argument('--intervalo-decision', type=float, default=3.,
                        help='Segundos entre decisiones de exploración')
    parser.add_argument('--ventaja-min', type=float, default=.15,
                        help='Ventaja mínima para girar con el frente libre')
    parser.add_argument('--sin-escape', action='store_true')
    parser.add_argument('--salida', type=Path, required=True)
    args = parser.parse_args()
    if args.duracion <= 0 or args.v_base <= 0 or args.umbral <= 0:
        parser.error('Duración, velocidad y umbral deben ser positivos')
    if not np.isfinite(args.intervalo_decision) or args.intervalo_decision <= 0:
        parser.error('El intervalo de decisión debe ser positivo y finito')
    if not np.isfinite(args.ventaja_min) or args.ventaja_min < 0:
        parser.error('La ventaja mínima debe ser no negativa y finita')
    salida = args.salida
    salida.mkdir(parents=True, exist_ok=True)
    mapa = MapaOcupacion(resolucion=args.resolucion)
    controlador = ReglasMejoradas(v_base=args.v_base, umbral_frente=args.umbral)
    clase_explorador = ExploradorHibrido if args.modo == 'hibrido' else ExploradorMemoria
    memoria = (clase_explorador(mapa, v_base=args.v_base, umbral_frente=args.umbral,
                                ventana=args.ventana_exploracion,
                                ganancia_min=args.ganancia_min,
                                intervalo=args.intervalo_decision,
                                ventaja_min=args.ventaja_min)
               if args.modo in ('memoria', 'hibrido') else None)
    escape = (None if args.sin_escape else
              EscapeConOrientacion() if args.modo == 'memoria' else Escape())
    # Medimos revisitas con idéntica definición en ambos modos.
    registro = memoria if memoria is not None else ExploradorMemoria(mapa)
    coppelia = Coppelia()
    sim = coppelia.sim
    if sim.getSimulationState() != sim.simulation_stopped:
        raise RuntimeError('Detén la simulación antes de ejecutar el experimento')
    robot = P3DX(sim, 'PioneerP3DX')
    geometria = obtener_geometria(sim, robot)
    (salida/'geometria_sonar.json').write_text(json.dumps(
        [{k: v.tolist() if isinstance(v, np.ndarray) else v
          for k, v in sensor.items()} for sensor in geometria], indent=2)+'\n')
    trayectoria = []
    casi_choques = 0
    cerca_antes = False
    ultimo_aviso = -5.
    t = 0.
    sim.setStepping(True)
    iniciada = False
    try:
        coppelia.start_simulation()
        iniciada = True
        odometria = Odometria(sim, robot.left_motor, robot.right_motor)
        robot.set_wheel_velocities(0., 0.)
        sim.step()  # Primer ciclo de detección antes de leer los sonares.
        with (salida/'trayectoria.csv').open('w', newline='') as f:
            log = csv.writer(f)
            log.writerow(['t', 'x_odo', 'y_odo', 'th_odo', 'w_r', 'w_l',
                          'd_min', 'escapando'] + [f's{i}' for i in range(16)] +
                         [f'hit{i}' for i in range(16)] +
                         [f'p{i}_{eje}' for i in range(16) for eje in 'xyz'] +
                         ['celdas_observadas', 'entradas', 'revisitas'])
            while coppelia.is_running():
                t = sim.getSimulationTime()
                if t >= args.duracion - 1e-8:
                    break
                pose = odometria.actualizar()
                lecturas = robot.get_sonar_detallado()
                distancias = [r['distancia'] for r in lecturas]
                rayos = construir_rayos(lecturas, geometria, robot.SONAR_MAX)
                mapa.actualizar_rayos(pose, rayos)
                trayectoria.append(pose[:2])
                registro.registrar(t, pose)
                if escape is None:
                    w = None
                elif args.modo == 'hibrido' and memoria.objetivo is not None:
                    # No tratar un giro deliberado como falta de traslación.
                    escape.historial.clear()
                    w = None
                elif args.modo == 'memoria':
                    w = escape.actualizar(t, *pose, distancias)
                else:
                    w = escape.actualizar(t, *pose[:2], distancias)
                escapando = w is not None
                if escapando and memoria is not None:
                    memoria.cancelar_giro(t)
                if w is None:
                    w = (memoria.decidir(t, pose, distancias) if memoria is not None
                         else controlador(distancias))
                if args.modo == 'hibrido' and escape is not None and memoria.objetivo is not None:
                    escape.historial.clear()
                robot.set_wheel_velocities(*w)
                d_min = min(distancias)
                cerca = d_min < .08
                if cerca and not cerca_antes:
                    casi_choques += 1
                cerca_antes = cerca
                log.writerow([t, *pose, *w, d_min, int(escapando), *distancias,
                              *[int(r['detectado']) for r in lecturas],
                              *[valor for r in lecturas for valor in
                                (r['punto'] if r['detectado'] else ('', '', ''))],
                              int(np.count_nonzero(mapa.observadas)),
                              registro.entradas, registro.revisitas])
                if t-ultimo_aviso >= 5.:
                    print(f't={t:.1f} s | barridos={len(trayectoria)} | '
                          f'observadas={np.count_nonzero(mapa.observadas)}', flush=True)
                    ultimo_aviso = t
                sim.step()
    finally:
        try:
            if iniciada and coppelia.is_running():
                robot.set_wheel_velocities(0., 0.)
        finally:
            # Liberar stepping antes de esperar a que el simulador se detenga.
            sim.setStepping(False)
            if iniciada:
                coppelia.stop_simulation()

    mapa.guardar(salida)
    guardar_vista(mapa, trayectoria, salida, args.escena)
    p = mapa.probabilidades()
    np.save(salida/'visitas.npy', registro.visitas)
    resumen = {'escena': args.escena, 'modo': args.modo, 'duracion_simulada_s': t,
               'v_base': args.v_base, 'umbral_frontal_m': args.umbral,
               'escape': not args.sin_escape, 'resolucion_m': args.resolucion,
               'barridos': len(trayectoria),
               'celdas_observadas': int(np.count_nonzero(mapa.observadas)),
               'celdas_libres': int(np.count_nonzero(p <= .35)),
               'celdas_ocupadas': int(np.count_nonzero(p >= .65)),
               'casi_choques': casi_choques,
               'activaciones_escape': escape.num_atascos if escape else 0,
               'distancia_odometrica_m': round(odometria.distancia, 4),
               'resolucion_visitas_m': registro.res_visitas,
               'celdas_visitadas': int(np.count_nonzero(registro.visitas)),
               'entradas_celdas': registro.entradas, 'revisitas': registro.revisitas,
               'tasa_revisitas': round(registro.revisitas/max(1, registro.entradas), 4),
               'giros_exploracion': memoria.num_giros if memoria else 0,
               'maniobras_por_estancamiento': memoria.num_estancamientos if memoria else 0}
    if memoria is not None:
        resumen.update(ventana_exploracion_s=memoria.ventana,
                       ganancia_min_m2=memoria.ganancia_min,
                       intervalo_decision_s=memoria.intervalo,
                       ventaja_min=memoria.ventaja_min if args.modo == 'memoria' else None,
                       pesos_exploracion=list(memoria.pesos))
    for estado in ('observadas', 'libres', 'ocupadas'):
        resumen[f'area_{estado}_m2'] = round(resumen[f'celdas_{estado}']*mapa.resolucion**2, 4)
    (salida/'resumen.json').write_text(json.dumps(resumen, indent=2)+'\n')
    print(json.dumps(resumen, indent=2))
    print(f'Mapa guardado en {salida}')


if __name__ == '__main__':
    main()

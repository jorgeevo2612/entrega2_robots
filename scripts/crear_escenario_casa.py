"""Construye ``escenario_casa`` en CoppeliaSim a partir de ``plano_casa.py``.

Uso (CoppeliaSim abierto con ``scenes/pioneer-lidar-hokuyo.ttt`` cargada,
simulación PARADA):

    python -m scripts.crear_escenario_casa --guardar "C:\\ruta\\al\\repo\\scenes\\escenario_casa.ttt"

Qué hace:
  1. Quita el suelo pequeño de la escena (5 x 5 m) y crea uno de 16 x 12 m.
  2. Crea paredes (0.10 m de grosor, 0.80 m de alto) y muebles como cuboides
     estáticos, colisionables, detectables y medibles (sonar y LiDAR los ven).
  3. Coloca al Pioneer en la posición inicial mirando hacia +x.
  4. Opcionalmente guarda la escena (ruta del sistema donde corre Coppelia,
     es decir, de Windows). Si no se indica, guardarla con File > Save scene as.
Si se ejecuta dos veces, borra la casa anterior y la vuelve a crear.
"""
import argparse
import math

import numpy as np

from . import plano_casa

GRIS_PARED = [0.85, 0.85, 0.82]
MADERA = [0.55, 0.38, 0.22]
PILAR = [0.35, 0.35, 0.38]
SUELO = [0.72, 0.70, 0.66]


def cuboide(sim, padre, nombre, x0, y0, x1, y1, alto, z0, color):
    h = sim.createPrimitiveShape(sim.primitiveshape_cuboid,
                                 [abs(x1 - x0), abs(y1 - y0), alto], 0)
    sim.setObjectPosition(h, [(x0 + x1) / 2, (y0 + y1) / 2, z0 + alto / 2], sim.handle_world)
    sim.setObjectAlias(h, nombre)
    sim.setShapeColor(h, None, sim.colorcomponent_ambient_diffuse, color)
    sim.setObjectInt32Param(h, sim.shapeintparam_static, 1)
    sim.setObjectInt32Param(h, sim.shapeintparam_respondable, 1)
    try:
        sim.setObjectSpecialProperty(h, sim.objectspecialproperty_collidable |
                                     sim.objectspecialproperty_measurable |
                                     sim.objectspecialproperty_detectable)
    except Exception:     # API de propiedades de versiones recientes
        for prop in ('collidable', 'measurable', 'detectable'):
            sim.setBoolProperty(h, prop, True)
    sim.setObjectParent(h, padre, True)
    return h


def borrar_si_existe(sim, ruta):
    try:
        h = sim.getObject(ruta)
    except Exception:
        return False
    sim.removeObjects(sim.getObjectsInTree(h))
    return True


def colocar_robot(sim, x, y, yaw, robot_id='PioneerP3DX'):
    """Pone el marco cinemático del Pioneer en (x, y) mirando a ``yaw``."""
    from core import P3DX
    from .lidar_sensor import marco_cinematico
    robot = P3DX(sim, robot_id)
    base, rot, origen = marco_cinematico(sim, robot, robot_id)
    m = np.asarray(sim.getObjectMatrix(base, sim.handle_world), float).reshape(3, 4)
    eje_x = m[:, :3] @ rot[0]
    giro = yaw - math.atan2(eje_x[1], eje_x[0])
    c, s = math.cos(giro), math.sin(giro)
    rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    r_nueva = rz @ m[:, :3]
    centro = r_nueva @ origen                 # origen cinemático tras el giro
    t_nueva = np.array([x - centro[0], y - centro[1], m[2, 3]])
    sim.setObjectMatrix(base, np.column_stack((r_nueva, t_nueva)).ravel().tolist(),
                        sim.handle_world)


def main():
    from core import Coppelia

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--guardar', help='Ruta .ttt (en Windows) donde guardar la escena')
    ap.add_argument('--conservar-suelo', action='store_true',
                    help='No quitar el suelo original de la escena')
    a = ap.parse_args()

    sim = Coppelia().sim
    if sim.getSimulationState() != sim.simulation_stopped:
        raise RuntimeError('Detén la simulación antes de construir la escena')

    borrar_si_existe(sim, '/escenario_casa')
    if not a.conservar_suelo:
        for ruta in ('/Floor', '/ResizableFloor_5_25'):
            if borrar_si_existe(sim, ruta):
                print(f'Suelo original eliminado ({ruta})')

    padre = sim.createDummy(0.05)
    sim.setObjectAlias(padre, 'escenario_casa')
    xmin, ymin, xmax, ymax = plano_casa.LIMITES
    cuboide(sim, padre, 'suelo', xmin - 1, ymin - 1, xmax + 1, ymax + 1, 0.1, -0.1, SUELO)

    g = plano_casa.GROSOR / 2
    for i, (x0, y0, x1, y1) in enumerate(plano_casa.paredes()):
        cuboide(sim, padre, f'pared_{i:02d}', min(x0, x1) - g, min(y0, y1) - g,
                max(x0, x1) + g, max(y0, y1) + g, plano_casa.ALTO_PARED, 0.0, GRIS_PARED)
    for i, (x0, y0, x1, y1, alto) in enumerate(plano_casa.muebles()):
        color = PILAR if alto >= plano_casa.ALTO_PARED else MADERA
        cuboide(sim, padre, f'mueble_{i:02d}', x0, y0, x1, y1, alto, 0.0, color)

    colocar_robot(sim, *plano_casa.INICIO_ROBOT)
    print(f'Casa creada: {len(plano_casa.paredes())} tramos de pared, '
          f'{len(plano_casa.muebles())} muebles/pilares. Robot en {plano_casa.INICIO_ROBOT}.')
    if a.guardar:
        sim.saveScene(a.guardar)
        print(f'Escena guardada en {a.guardar}')
    else:
        print('Guárdala con File > Save scene as... como scenes/escenario_casa.ttt')


if __name__ == '__main__':
    main()

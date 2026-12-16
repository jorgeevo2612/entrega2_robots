"""GIF del mapa descubriéndose en tiempo real + fotogramas para la memoria.

Usa ``fotogramas.npz/json`` que guarda ``explorar_lidar.py``. Dibuja el mapa
(blanco libre, negro ocupado, gris desconocido), las fronteras (azul), el
camino planificado (naranja), el objetivo elegido (rojo), la trayectoria
estimada (verde) y el robot.

    python -m scripts.hacer_gif resultados/lidar/casa_sm_300s [--escala 3]
Genera ``mapa_tiempo_real.gif`` y ``secuencia_mapa.png`` (4 instantes).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

AZUL, NARANJA, ROJO, VERDE = (40, 110, 230), (245, 150, 30), (220, 30, 30), (20, 160, 70)


def recorte(mapas, margen=10):
    """Caja común a todos los fotogramas (lo observado en el último)."""
    obs = mapas[-1] != 128
    filas, cols = np.nonzero(obs)
    if len(filas) == 0:
        return 0, mapas.shape[1], 0, mapas.shape[2]
    return (max(filas.min() - margen, 0), min(filas.max() + margen + 1, mapas.shape[1]),
            max(cols.min() - margen, 0), min(cols.max() + margen + 1, mapas.shape[2]))


def dibujar(mapa, meta, info, caja, escala, trayectoria):
    f0, f1, c0, c1 = caja
    res = info['resolucion']
    ox, oy = info['origen']
    alto = f1 - f0
    img = Image.fromarray(mapa[f0:f1, c0:c1][::-1]).convert('RGB')
    img = img.resize((img.width * escala, img.height * escala), Image.NEAREST)
    d = ImageDraw.Draw(img)

    def px(x, y):
        return ((x - ox) / res - c0) * escala, (alto - ((y - oy) / res - f0)) * escala

    for x, y in meta['fronteras']:
        u, v = px(x, y)
        d.rectangle([u - 1, v - 1, u + 1, v + 1], fill=AZUL)
    if len(trayectoria) > 1:
        d.line([px(x, y) for x, y in trayectoria], fill=VERDE, width=2)
    if meta['camino']:
        d.line([px(x, y) for x, y in meta['camino']], fill=NARANJA, width=2)
    if meta['objetivo']:
        u, v = px(*meta['objetivo'])
        d.ellipse([u - 6, v - 6, u + 6, v + 6], outline=ROJO, width=3)
    x, y, th = meta['pose']
    u, v = px(x, y)
    r = 0.25 / res * escala
    d.ellipse([u - r, v - r, u + r, v + r], outline=ROJO, width=2)
    d.line([u, v, u + r * math.cos(th), v - r * math.sin(th)], fill=ROJO, width=2)
    d.text((6, 4), f"t = {meta['t']:.0f} s", fill=ROJO)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('carpeta', type=Path)
    ap.add_argument('--escala', type=int, default=3, help='Píxeles por celda')
    ap.add_argument('--ms', type=int, default=150, help='Milisegundos por fotograma')
    a = ap.parse_args()
    mapas = np.load(a.carpeta / 'fotogramas.npz')['mapas']
    info = json.loads((a.carpeta / 'fotogramas.json').read_text())
    caja = recorte(mapas)
    tray, imgs = [], []
    for mapa, meta in zip(mapas, info['fotos']):
        tray.append(meta['pose'][:2])
        imgs.append(dibujar(mapa, meta, info, caja, a.escala, tray))
    imgs[0].save(a.carpeta / 'mapa_tiempo_real.gif', save_all=True,
                 append_images=imgs[1:] + [imgs[-1]] * 10, duration=a.ms, loop=0)
    # Secuencia de 4 instantes para la memoria (el PDF no reproduce GIF).
    sel = [imgs[int(round(i))] for i in np.linspace(0, len(imgs) - 1, 4)]
    w, h = sel[0].size
    hoja = Image.new('RGB', (4 * w + 30, h), 'white')
    for i, im in enumerate(sel):
        hoja.paste(im, (i * (w + 10), 0))
    hoja.save(a.carpeta / 'secuencia_mapa.png')
    print(f'{len(imgs)} fotogramas -> {a.carpeta / "mapa_tiempo_real.gif"}')


if __name__ == '__main__':
    main()

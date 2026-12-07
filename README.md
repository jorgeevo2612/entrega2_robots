# A2. Construcción de mapas

Práctica 2 de **Robots Autónomos**, Máster Universitario en Inteligencia Artificial (MUIA), Universidad Politécnica de Madrid, curso 2026–2027.

## Integrantes

- Marco Gómez Hernández
- Roberto Inclan Alfonso
- Jorge Enrique Vega Ortiz

## Objetivos

La práctica amplía el sistema de navegación de la primera entrega para construir un mapa de ocupación del entorno durante el movimiento del Pioneer P3DX y mejorar la exploración de regiones desconocidas. El robot utiliza los 16 sonares y la odometría de sus ruedas, sin recurrir a la posición global del simulador para navegar.

El mapa se construye mediante una rejilla probabilística, las transformaciones reales de los sonares, el algoritmo de Bresenham y la actualización de probabilidades en log-odds. Se exporta en formato NumPy y PNG para poder reutilizarlo en la práctica 3. No se implementa SLAM completo ni planificación global de caminos.

## Estructura del repositorio

```text
entrega2_robots/
├── core/                    # Comunicación con CoppeliaSim y acceso al Pioneer
├── scenes/                  # Escenas de simulación reutilizadas de la P1
├── scripts/
│   ├── controladores.py     # Reglas, odometría y escape de la P1
│   ├── geometria_sonar.py   # Transformaciones de los 16 sonares
│   ├── mapa_ocupacion.py    # Rejilla probabilística y exportación
│   ├── exploracion.py       # Memoria espacial y controlador híbrido
│   ├── experimento_mapa.py  # Ejecución sincronizada y registro de resultados
│   └── replay_mapa.py       # Reconstrucción aproximada desde CSV de la P1
├── tests/                   # Pruebas unitarias de mapeado y exploración
├── resultados/mapas/        # Resultados originales de la P2
├── report_p2/               # Memoria, figuras, tablas y código LaTeX
├── pyproject.toml
└── README.md
```

También se conservan los scripts originales de la primera práctica.

## Instalación

Se necesita CoppeliaSim con su servidor ZMQ Remote API, Python 3.10 o superior (las pruebas finales se realizaron con Python 3.14.4) y acceso a las escenas del repositorio.

Desde la raíz del proyecto, en Linux o WSL:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pip install matplotlib Pillow pytest
```

Si CoppeliaSim y el cliente se ejecutan en el mismo sistema, la conexión por defecto utiliza `localhost:23000`. En el entorno de trabajo de esta práctica (CoppeliaSim en Windows y cliente en WSL con red NAT), fue necesario usar la dirección del host Windows:

```bash
export COPPELIA_HOST=$(ip route show default | awk '{print $3}')
export COPPELIA_PORT=23000
```

La dirección puede variar entre sesiones. En otras configuraciones de red, indicar manualmente la dirección accesible del servidor ZMQ. No es necesario instalar CoppeliaSim dentro de WSL.

## Ejecución

1. Abrir CoppeliaSim y cargar `scenes/pioneer-simple.ttt` o `scenes/laberinto.ttt`.
2. Dejar la simulación detenida. El cliente la inicia, la ejecuta en modo stepping y la detiene al finalizar.
3. Ejecutar el script desde la raíz del repositorio con la configuración deseada. El argumento `--escena` solo identifica el experimento; no carga la escena automáticamente.

Por ejemplo, para reproducir el controlador híbrido en el laberinto:

```bash
python -u -m scripts.experimento_mapa \
    --escena laberinto \
    --modo hibrido \
    --duracion 120 \
    --v-base 2.5 \
    --resolucion 0.05 \
    --salida resultados/reproduccion/laberinto_hibrido_120s
```

Se utiliza `resultados/reproduccion/` para no sobrescribir los experimentos originales. Recargar la escena antes de cada prueba comparativa para mantener la pose inicial.

### Estrategias de exploración

| Modo | Descripción |
| --- | --- |
| `reactivo` | Reglas mejoradas y maniobra de escape originales de la P1. Referencia experimental. |
| `memoria` | Selección local del rumbo en función del espacio libre, las regiones desconocidas y las visitas previas. Incluye un detector de escape con orientación. |
| `hibrido` | Control reactivo mientras hay progreso. Utiliza la memoria espacial cuando detecta estancamiento exploratorio. Es la propuesta seleccionada. |

La memoria utiliza una rejilla de visitas de 25 cm. El estancamiento se detecta cuando el área observada crece menos de 0,20 m² durante una ventana de al menos 12 segundos. En el híbrido, el escape original se mantiene, excepto durante los giros exploratorios deliberados.

### Parámetros principales

| Argumento | Valor por defecto | Configuración principal |
| --- | --- | --- |
| `--modo` | `reactivo` | `hibrido` |
| `--duracion` | 120 s | 120 s |
| `--v-base` | 1,5 rad/s | 2,5 rad/s |
| `--umbral` | 0,35 m | 0,35 m |
| `--resolucion` | 0,05 m | 0,05 m |
| `--ventana-exploracion` | 12 s | 12 s |
| `--ganancia-min` | 0,20 m² | 0,20 m² |
| `--intervalo-decision` | 3 s | 3 s |
| `--ventaja-min` | 0,15 | Solo afecta a `memoria` |

Para reproducir la versión Memoria V1 se utiliza `--modo memoria` con los parámetros por defecto; la V2 añade `--intervalo-decision 5 --ventaja-min 0.30`. Para comparar con la referencia, cambiar a `--modo reactivo`. Las pruebas de resolución emplean 0,05, 0,10 y 0,20 m y las prolongadas, 300 s. En todos los casos, usar carpetas de salida distintas.

```bash
python -m scripts.experimento_mapa --help
```

## Archivos de resultados

Cada ejecución de la versión final genera:

| Archivo | Contenido |
| --- | --- |
| `mapa_ocupacion.npy` | Matriz de probabilidades de ocupación. |
| `mapa_ocupacion.png` | Representación en escala de grises. |
| `observadas.npy` | Máscara de las celdas que han recibido observaciones. |
| `mapa_metadata.json` | Origen, resolución, dimensiones, orientación del array y umbrales. |
| `vista_mapa.png` | Mapa con trayectoria odométrica. |
| `visitas.npy` | Número de entradas en cada celda de visitas. |
| `trayectoria.csv` | Tiempo, pose odométrica, comandos, medidas de sonar y métricas por barrido. |
| `geometria_sonar.json` | Transformaciones de los sensores. |
| `resumen.json` | Parámetros y métricas finales. |

Las pruebas anteriores a la incorporación de memoria no incluyen todas las métricas de visitas. Los dos mapas preliminares reconstruidos desde la P1 tampoco tienen un resumen JSON de experimento en tiempo real.

### Formato del mapa para la P3

La rejilla de ocupación ocupa 30 × 30 m; a 5 cm tiene 600 × 600 celdas. Las probabilidades se interpretan como:

- `p <= 0.35`: libre.
- `p >= 0.65`: ocupada.
- `0.35 < p < 0.65`: incierta; utilizar `observadas.npy` para distinguir las celdas nunca observadas.

El array está indexado como `[fila_y, columna_x]`, con la fila cero en el menor valor de y. El PNG tiene las filas invertidas para mostrar el eje y positivo hacia arriba. El origen del sistema odométrico es la pose inicial del robot, no el marco global de la escena. El origen de la rejilla se guarda en el JSON de metadatos. Para planificar posteriormente deben considerarse la huella del robot, el espacio desconocido y la incertidumbre de la odometría.

## Resultados principales

Comparación del controlador reactivo definitivo y el híbrido con velocidad base de 2,5 rad/s, resolución de 5 cm y escape activado:

| Escenario | Duración | Área reactivo (m²) | Área híbrido (m²) | Variación | Revisitas reactivo → híbrido |
| --- | ---: | ---: | ---: | ---: | ---: |
| Simple | 120 s | 15,8150 | 16,5325 | +4,54 % | 19 → 9 |
| Laberinto | 120 s | 23,2075 | 24,9100 | +7,34 % | 13 → 7 |
| Laberinto | 300 s | 35,7500 | 33,6575 | −5,85 % | 41 → 30 |

El híbrido mejora el área observada a 120 segundos y reduce las revisitas en las tres comparaciones, pero no garantiza una mayor superficie en exploraciones prolongadas. Se registran cero episodios de proximidad crítica (lecturas inferiores a 0,08 m) en estas ejecuciones, lo que no equivale a verificar la ausencia de contactos físicos. Los resultados corresponden a ejecuciones individuales y a superficies estimadas sobre la rejilla odométrica, no a una medición de cobertura real del escenario.

Los mapas de referencia se encuentran en `resultados/mapas/`, especialmente `simple_hibrido_120s/`, `laberinto_hibrido_120s/` y `laberinto_hibrido_300s/`. Se conservan también los ensayos reactivos y las variantes de memoria y resolución.

## Pruebas unitarias

```bash
python -m compileall core scripts tests
python -m pytest -v
```

La versión final supera 23 pruebas que verifican Bresenham, conversiones de coordenadas, actualización probabilística, proyección de rayos, registro de visitas, selección de direcciones, estancamiento y comportamiento del controlador híbrido. No requieren ejecutar el simulador.

Para comprobar la geometría con CoppeliaSim abierto y la escena cargada:

```bash
python -m scripts.geometria_sonar
```

## Memoria

La memoria de la práctica se encuentra en [`report_p2/memoria.pdf`](report_p2/memoria.pdf). Incluye el análisis de las estrategias, velocidad, resolución, exploración prolongada y limitaciones.

Las tablas y gráficas pueden regenerarse a partir de los datos originales:

```bash
cd report_p2
python generar_resultados.py ../resultados/mapas
latexmk -pdf memoria.tex
```

Para compilar se necesita una instalación LaTeX con los paquetes utilizados por `memoria.tex`. Las figuras y tablas ya están incluidas en el proyecto, por lo que también se puede compilar directamente con pdfLaTeX (dos pasadas) u Overleaf.

## Licencia y referencias

Se conserva la licencia GPL-3.0-or-later del código base de Javier de Lope Asiaín y los avisos originales del repositorio. La implementación de mapeado y exploración toma como referencia los apuntes de *Spatial Representations for Robot Navigation Systems* (Nik Swoboda), *The Cartographer*, *SLAM* y *Filtro de Kalman* (Javier de Lope Asiaín), además de la memoria de la P1.

Se ha utilizado ChatGPT como herramienta de asistencia en el desarrollo, la preparación de pruebas y la documentación. Los experimentos se han realizado en CoppeliaSim en el entorno de trabajo del proyecto.

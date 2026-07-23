"""
config.py — Única fuente de verdad: constantes, rutas y semilla
===============================================================

FASE: Semana 1 · Día 1 (JUNTOS) · CORE · raíz de todo.
RESPONSABILIDAD: definir TODAS las constantes del proyecto en un solo lugar
(formas de tensores, hiperparámetros de preprocesamiento, rutas y SEED única).
Ningún otro módulo debe "hardcodear" estos números: todos importan de aquí.
NO contiene lógica (ni I/O, ni transformaciones): solo declaraciones.

POR QUÉ IMPORTA: el plan exige "congelar el contrato de datos c/y/meta + la
interfaz predict(c,K) el día 1". Este archivo materializa ese contrato.

------------------------------------------------------------------------------
CONSTANTES A DEFINIR (spec — materializar como asignaciones al implementar)
------------------------------------------------------------------------------
Ventaneo y formas (contrato de datos)
  OBS            = 10      # pasos de observación (2 s @ 5 Hz)
  PRED           = 20      # pasos a predecir   (4 s @ 5 Hz)
  D_C            = 26      # dimensión del contexto c  (assert: suma de bloques == 26)
  D_Y            = 40      # dimensión de la salida y  (= PRED * 2)
  D_Z            = 8       # dimensión del latente z   (ablación: {2, 8, 32})
  K              = 20      # nº de muestras por predicción (minADE_K, intent)

Frecuencias y submuestreo
  RAW_FREQ_HZ    = 25      # frecuencia nativa de rounD
  FREQ_HZ        = 5       # frecuencia de trabajo
  STRIDE         = 5       # 25→5 Hz (submuestreo) y stride de ventaneo (~134k ventanas)

Filtros de tracks (ANTES de ventanear)
  CLASSES_KEEP        = {"car", "truck", "van"}   # 13.199 tracks (96 %)
  MIN_FRAMES          = 150     # ≥6 s a 25 Hz (obs10+pred20 mínimo) → 11.944 usables
  MOTION_MIN_NET_DISP = 5.0     # m de desplazamiento neto mínimo (descarta estacionarios)
  MAX_DURATION_S      = 40.0    # cap de duración (descarta outliers ~17 min)

Geometría de la rotonda / exit_id
  RING_R_MIN     = 5.0     # m  ┐ anillo para el centroide ITERATIVO del centro
  RING_R_MAX     = 35.0    # m  ┘ (~5 iteraciones)
  RING_N_ITER    = 5
  EXIT_R_OUT     = 25.0    # m  radio mínimo de salida para asignar exit_id (anti-truncamiento)

Entrenamiento
  SEED           = 42      # ÚNICA (numpy + torch + split). ≥3 semillas al reportar.
  N_SEEDS        = 3
  BATCH          = 256
  LR             = 1e-3
  HIDDEN         = 128
  SIGMA_Y        = 0.2     # desvío fijo del decoder (peso recon/KL)
  BETA           = 1.0     # coef. KL (CVAE-base); barrido β en STRETCH

Locations (rounD) — el mapeo recId→locId se DERIVA de recordingMeta, NO se hardcodea
  LOC_NAMES      = {0: "neuweiler", 1: "kackertstrasse", 2: "thiergarten"}
  # recordatorio medido (NO usar como verdad; verificar con build_rec2loc):
  #   rec00→loc1, rec01→loc2, rec02..23→loc0   (desbalance 22/1/1)

------------------------------------------------------------------------------
RUTAS A DEFINIR (con pathlib; relativas a la raíz del sub-proyecto)
------------------------------------------------------------------------------
  ROOT           = Path(__file__).resolve().parents[1]   # .../PF_Trayectorias
  RAW_DIR        = ROOT / "data" / "raw"        # dataset rounD migrado (subset; NO versionar)
  TRACKS_DIR     = RAW_DIR / "data"             # *_tracks.csv / *_tracksMeta.csv / *_recordingMeta.csv / *_background.png
  MAPS_DIR       = RAW_DIR / "maps"             # lanelets/*.osm + opendrive/*.xodr (sin mallas .fbx/.osgb)
  PROCESSED_DIR  = ROOT / "data" / "processed"  # .npz + results_*.json (regenerables)
  CKPT_DIR       = ROOT / "checkpoints"         # modelos serializados + stats de normalización

INVARIANTES (asserts sugeridos): D_Y == PRED * 2 ; suma de bloques de c == D_C.
DEPENDENCIAS: solo stdlib (pathlib). Sin numpy/torch.
"""

from pathlib import Path

# TODO: materializar las constantes y rutas anteriores como asignaciones Python.

# Ventaneo y formas (contrato de datos)
OBS = 10  # pasos de observación (2 s @ 5 Hz)
PRED = 20  # pasos a predecir   (4 s @ 5 Hz)
D_C = 26  # dimensión del contexto c  (assert: suma de bloques == 26)
D_Y = 40  # dimensión de la salida y  (= PRED * 2)
D_Z = 8  # dimensión del latente z   (ablación: {2, 8, 32})
K = 20  # nº de muestras por predicción (minADE_K, intent)


#Frecuencias y submuestreo
RAW_FREQ_HZ = 25  # frecuencia nativa de rounD
FREQ_HZ = 5  # frecuencia de trabajo
STRIDE = 5 # 25→5 Hz (submuestreo) y stride de ventaneo (~134k ventanas)


#Filtros de tracks (ANTES de ventanear)
CLASSES_KEEP = {"car", "truck", "van"}   # 13.199 tracks (96 %)
CLASS_ORDER = ("car", "truck", "van")    # orden FIJO del one-hot de tipo en c (Opción A); un set no sirve
MIN_FRAMES = 150 # ≥6 s a 25 Hz (obs10+pred20 mínimo) → 11.944 usables
MOTION_MIN_NET_DISP = 5.0 # m de desplazamiento neto mínimo (descarta estacionarios)
MAX_DURATION_S = 40.0 # cap de duración (descarta outliers ~17 min)


#Geometría de la rotonda / exit_id
RING_R_MIN = 5.0  # m  ┐ anillo para el centroide ITERATIVO del centro
RING_R_MAX = 35.0  # m  ┘ (~5 iteraciones)
RING_N_ITER = 5
EXIT_R_OUT = 25.0  # m  fallback FIJO (legacy); el umbral REAL se escala por rotonda (ver EXIT_R_FACTOR)
EXIT_R_FACTOR = 1.5  # umbral para DETECTAR BRAZOS = EXIT_R_FACTOR × mediana del radio de TODO el mapa.
                     # Grande a propósito: despeja el anillo para que los brazos se vean como clusters
                     # angulares (un fijo chico caía DENTRO del anillo grande de loc0 y colapsaba a 1 brazo).
                     # NO sirve para detectar si un track salió: queda demasiado afuera (loc0 ~47 m).
EXIT_DETECT_FACTOR = 1.2  # umbral para DETECTAR SALIDA = EXIT_DETECT_FACTOR × radio del ANILLO (mediana de
                          # la banda [RING_R_MIN, RING_R_MAX], robusta a los brazos largos). Apenas afuera
                          # del anillo: un track "salió" si su último punto lo supera. Desacoplado de los brazos.
CENTER_BIAS_TOL = 8.0     # m  el centro de la rotonda sale del MAPA por defecto; si el mapa está MUY sesgado
                          # (brazos largos asimétricos → |centro_tráfico − centro_mapa| > CENTER_BIAS_TOL, caso
                          # loc0 ~12.5 m) se usa el centro del TRÁFICO. loc1/loc2 (~5 m, simétricos) → mapa.
  

#Entrenamiento - acordarse de hacer barrido de hiperparams
SEED = 18042303 # ÚNICA (numpy + torch + split). ≥3 semillas al reportar.
N_SEEDS = 3
BATCH = 256
LR = 1e-3
HIDDEN = 128
SIGMA_Y = 0.2  # desvío fijo del decoder (peso recon/KL)
BETA = 1.0  # coef. KL (CVAE-base); barrido β en STRETCH

#Locations (rounD) — el mapeo recId→locId se DERIVA de recordingMeta, NO se hardcodea
LOC_NAMES = {0: "neuweiler", 1: "kackertstrasse", 2: "thiergarten"} # Verificar


#RUTAS A DEFINIR (con pathlib; relativas a la raíz del sub-proyecto)
ROOT = Path(__file__).resolve().parents[1]   # .../PF_Trayectorias
RAW_DIR = ROOT / "data" / "raw"        # dataset rounD migrado (subset; NO versionar)
TRACKS_DIR = RAW_DIR / "data"             # *_tracks.csv / *_tracksMeta.csv / *_recordingMeta.csv / *_background.png
MAPS_DIR = RAW_DIR / "maps"             # lanelets/*.osm + opendrive/*.xodr (sin mallas .fbx/.osgb)
PROCESSED_DIR = ROOT / "data" / "processed"  # .npz + results_*.json (regenerables)
CKPT_DIR = ROOT / "checkpoints"         # modelos serializados + stats de normalización
"""
data.py — Parser de rounD → ventanas + contexto + exit_id + splits + caché
==========================================================================

FASE: Semana 1 · Paso 3 · "cuello de botella real" (arrancar de a dos) · CORE.
RESPONSABILIDAD: convertir los CSV crudos de rounD en arrays listos para el
modelo, SIN leakage, con el split por grabación. Toda la geometría se delega en
`geometry.py`; las constantes salen de `config.py`.

------------------------------------------------------------------------------
ACÁ SÍ "ENTRA" LA DATA (a diferencia de geometry.py)
------------------------------------------------------------------------------
data.py es el ÚNICO módulo que lee archivos (los CSV de rounD con pandas), saca
columnas como arrays numpy y LLAMA a geometry.* para transformarlas. Flujo:

    CSV crudos (pandas)
      -> build_rec2loc / load_tracks / load_tracks_meta      (cargar)
      -> filter_class -> filter_motion -> require_min_length  (quedarse con lo útil)
      -> subsample_25_to_5hz -> make_windows                  (trocear en ventanas)
      -> normalize_agent  (llama a geometry.to_agent)         (marco-agente)
      -> build_context -> c[26]                               (contexto causal)
      -> derive_exit_ids (geometry.ring_center/polar_exit)    (ETIQUETA)
      -> group_kfold_by_recording -> assert_no_leakage        (partir sin trampa)
      -> cache_npz                                            (.npz regenerable)

SALIDAS (contrato congelado en config.py):
  obs   (N, 10, 2)  pasado en marco-agente (m)
  fut   (N, 20, 2)  futuro en marco-agente (m)
  c     (N, 26)     contexto CAUSAL (solo los 10 pasos de observación)
  y     (N, 40)     = fut aplanado
  meta  (N, k)      (recordingId, trackId, locationId, exit_id, frame0, split, ...)
  frames            por ventana: (origin (2,), theta) para des-normalizar (geometry.to_world)

INVARIANTES (anti-leakage):
  - clave global de track = (recordingId, trackId)  [trackId reinicia por grabación].
  - split a nivel GRABACIÓN, jamás por ventana (ventanas solapan 29/30 → leakage).
  - c es CAUSAL: solo frames t=-2s..0s; exit_id sale del futuro → SOLO etiqueta.
  - normalización: stats SOLO de train, congeladas en el checkpoint.
  - reportar SIEMPRE por location (loc0 = 95,7 %); nunca un promedio global.

DEPENDENCIAS: numpy, pandas ; geometry.py ; config.py.
"""

import itertools
import xml.etree.ElementTree as ET
from pathlib import Path
from scipy.stats import circmean
import numpy as np
import pandas as pd
from src import config, geometry
from sklearn.model_selection import KFold


# =============================================================================
# 1) CARGA de los CSV  (Paso 3)
# =============================================================================

def build_rec2loc():
    """Mapa recordingId -> locationId, leído de los 24 *_recordingMeta.csv.

    RECIBE
        nada (lee config.TRACKS_DIR/*_recordingMeta.csv).
    DEVUELVE
        dict[int, int]  — {recordingId: locationId}. Esperado: 22 en loc0, 1 en loc1,
        1 en loc2 (rec00->1, rec01->2, rec02..23->0).

    LÓGICA
        La rotonda se determina por la COLUMNA locationId, NUNCA por el nº de archivo.
        Concatenar los 24 recordingMeta y armar el dict.

    HERRAMIENTAS
        sorted(config.TRACKS_DIR.glob("*_recordingMeta.csv")) ; pd.read_csv ;
        pd.concat ; dict(zip(df.recordingId, df.locationId)).
        (config.TRACKS_DIR es un pathlib.Path → .glob() lista los matches;
         sorted() para orden reproducible. No hace falta 'import glob'.)

    ✔ VERIFICÁ: Counter(build_rec2loc().values()) == {0:22, 1:1, 2:1}.
    """
    
    tracks_dir = [pd.read_csv(p) for p in sorted(config.TRACKS_DIR.glob("*_recordingMeta.csv"))]
    tracks_concat = pd.concat(tracks_dir)
    return dict(zip(tracks_concat.recordingId, tracks_concat.locationId))



def load_tracks_meta(rid):
    """tracksMeta de una grabación: 1 fila por (recordingId, trackId).

    RECIBE
        rid : int  — recordingId (0..23).
    DEVUELVE
        pd.DataFrame con columnas: recordingId, trackId, initialFrame, finalFrame,
        numFrames, width, length, class.

    HERRAMIENTAS
        pd.read_csv(config.TRACKS_DIR / f"{rid:02d}_tracksMeta.csv").
    """
    tracks_meta = pd.read_csv(config.TRACKS_DIR / f"{rid:02d}_tracksMeta.csv")
    return tracks_meta


def load_tracks(rid):
    """tracks de una grabación: 1 fila por (track, frame)  [archivo PESADO].

    RECIBE
        rid : int  — recordingId (0..23).
    DEVUELVE
        pd.DataFrame con las 17 columnas (recordingId, trackId, frame, trackLifetime,
        xCenter, yCenter, heading, width, length, xVelocity, yVelocity, ...).

    HERRAMIENTAS
        pd.read_csv(config.TRACKS_DIR / f"{rid:02d}_tracks.csv").
        (Tip: procesá por grabación; no cargues las 24 a la vez en memoria.)
    """
    
    tracks = pd.read_csv(config.TRACKS_DIR / f"{rid:02d}_tracks.csv")
    return tracks


# =============================================================================
# 2) AUDITORÍA  (T1, inciso 1.6)  +  FILTROS  (inciso 1.1 / 1.4)
# =============================================================================

def audit_recordings(rids=None):
    """Auditoría de limpieza sobre las grabaciones (T1): NaN/inf + contigüidad.

    RECIBE
        rids : lista[int] | None  — grabaciones a auditar (None = las 24).
    DEVUELVE
        pd.DataFrame (1 fila por grabación) con: n_tracks, n_nan, n_inf,
        n_tracks_no_contiguos, ...

    LÓGICA
        "Demostrar, no asumir" la limpieza. Por grabación:
        - NaN/inf en las columnas numéricas de tracks.csv.
        - contigüidad de frames por track: numFrames == finalFrame-initialFrame+1
          (o np.diff(frame)==1 dentro de cada trackId). Un gap rompería el stride.

    HERRAMIENTAS
        df.isna().sum() ; np.isinf ; groupby('trackId') ; np.diff.
    
    ✔ ESPERADO (ya medido): 0 NaN/inf y 0 tracks no-contiguos en las 24.
    
    """
    if rids is None:
        rids = sorted(int(p.name[:2]) for p in config.TRACKS_DIR.glob("*_tracks.csv"))

    filas = []
    for rid in rids:
        tracks = load_tracks(rid)                      # UNA grabación por vez (load_tracks espera 1 rid)
        num = tracks.select_dtypes(include="number")   # solo columnas numéricas (excluye 'class')

        n_nan = int(num.isna().to_numpy().sum())       # NaN totales (contar, no filtrar)
        n_inf = int(np.isinf(num.to_numpy()).sum())    # inf totales (isna NO los detecta → np.isinf)

        # Contigüidad: dentro de cada track, el frame debe avanzar de a 1 (sin gaps).
        no_contiguos = 0
        for _, g in tracks.groupby("trackId"):
            f = np.sort(g["frame"].to_numpy())
            if len(f) > 1 and not np.all(np.diff(f) == 1):
                no_contiguos += 1

        filas.append({
            "recordingId": rid,
            "n_tracks": tracks["trackId"].nunique(),
            "n_nan": n_nan,
            "n_inf": n_inf,
            "n_tracks_no_contiguos": no_contiguos,
        })

    return pd.DataFrame(filas)
    


def filter_class(tracks_meta):
    """Quedarse solo con vehículos de 4 ruedas: class ∈ {car, truck, van}.

    RECIBE
        tracks_meta : pd.DataFrame  (de load_tracks_meta).
    DEVUELVE
        pd.DataFrame  — subconjunto con class ∈ config.CLASSES_KEEP.

    HERRAMIENTAS
        tracks_meta[tracks_meta["class"].isin(config.CLASSES_KEEP)].

    ✔ ESPERADO: 13.199 tracks en total (car+truck+van).
    """
    
    filtered_tracks = tracks_meta[tracks_meta["class"].isin(config.CLASSES_KEEP)]
    return filtered_tracks


def require_min_length(num_frames):
    """¿El track dura lo suficiente para una ventana (obs+pred)?

    RECIBE
        num_frames : int  — nº de frames del track (a 25 Hz; col numFrames).
    DEVUELVE
        bool  — True si num_frames >= config.MIN_FRAMES (150 = 6 s).

    HERRAMIENTAS
        comparación simple.  (≥150 frames a 25 Hz = obs10+pred20 a 5 Hz, con margen.)
    """
    if num_frames < config.MIN_FRAMES: 
        return False
    
    return True


def filter_motion(track_xy):
    """¿El track se MUEVE? (descarta estacionarios) — ANTES de ventanear.

    RECIBE
        track_xy : np.ndarray (T, 2)  — posiciones (x, y) del track (mundo).
    DEVUELVE
        bool  — True si el desplazamiento NETO supera config.MOTION_MIN_NET_DISP (5 m).

    LÓGICA
        Los autos quietos (y el outlier de 17 min) generan ventanas triviales que
        inflan las métricas. Desplazamiento neto = distancia entre el primer y el
        último punto.

    HERRAMIENTAS
        np.hypot(*(track_xy[-1] - track_xy[0]))  >  config.MOTION_MIN_NET_DISP.

    NOTA
        El CAP de duración (≤ config.MAX_DURATION_S) se aplica truncando el track
        ANTES de ventanear (ver build_dataset), no acá.
    """
    track_moves = np.linalg.norm(track_xy[-1] - track_xy[0])
    return track_moves > config.MOTION_MIN_NET_DISP


# =============================================================================
# 3) SUBMUESTREO + VENTANEO  (inciso 1.4)
# =============================================================================

def subsample_25_to_5hz(track_df, stride=config.STRIDE):
    """Submuestrea un track de 25 Hz a 5 Hz (1 de cada `stride` frames).

    RECIBE
        track_df : pd.DataFrame  — filas de UN track (un (recordingId, trackId)).
        stride   : int           — 5 (25/5).
    DEVUELVE
        pd.DataFrame  — el track a 5 Hz.

    LÓGICA
        Ordenar por frame; VERIFICAR contigüidad (si hay gap, el submuestreo no es
        uniforme → assert); tomar 1 de cada `stride`.

    HERRAMIENTAS
        track_df.sort_values("frame") ; assert (np.diff(frame)==1).all() ;
        df.iloc[::stride].
    """
    sorted_tracks = track_df.sort_values("frame")
    assert (np.diff(sorted_tracks["frame"].to_numpy()) == 1).all()
    subsample = sorted_tracks.iloc[::stride] ##En realidad podemos probarlo
    return subsample
    
    


def make_windows(n, obs=config.OBS, pred=config.PRED, stride=config.STRIDE):
    """Índices de inicio de las ventanas deslizantes (obs+pred) sobre un track a 5 Hz.

    RECIBE
        n      : int  — largo del track a 5 Hz (nº de pasos).
        obs, pred, stride : int.
    DEVUELVE
        list[int]  — índices i tales que la ventana [i, i+obs+pred) entra en el track.
        Cada ventana = obs pasos pasados + pred pasos futuros.

    LÓGICA
        range(0, n - (obs+pred) + 1, stride). El que llama usa cada i para cortar
        posiciones y heading: obs = pos[i:i+obs], fut = pos[i+obs:i+obs+pred].

    HERRAMIENTAS
        range / list comprehension.

    ✔ ESPERADO (suma sobre todos los tracks usables): ~134.340 ventanas con stride 5.
    """
    
    return list(range(0, n - (obs + pred) + 1, stride))
        
    
    


# =============================================================================
# 4) MARCO-AGENTE + CONTEXTO  (inciso 1.4)
# =============================================================================

def normalize_agent(obs_world, fut_world, heading_obs_end_deg):
    """Lleva una ventana (obs+fut) del mundo al marco-agente (vía geometry).

    RECIBE
        obs_world : np.ndarray (OBS, 2)   — pasado en coords de mundo.
        fut_world : np.ndarray (PRED, 2)  — futuro en coords de mundo.
        heading_obs_end_deg : float       — heading (grados) en t = obs_end.
    DEVUELVE
        (obs_agent (OBS,2), fut_agent (PRED,2), frame)  donde
        frame = (origin (2,), theta float rad)  para des-normalizar con geometry.to_world.

    LÓGICA
        origin = obs_world[-1] (el "ahora"); theta = deg2rad(heading_obs_end_deg).
        obs_agent = geometry.to_agent(obs_world, origin, theta) ; idem fut.
        Guardar `frame` para poder volver al mundo (métricas, CSV).

    HERRAMIENTAS
        np.deg2rad ; geometry.to_agent.
    """
    origin = obs_world[-1]
    theta = np.deg2rad(heading_obs_end_deg)
    
    obs_agent = geometry.to_agent(obs_world, origin, theta)
    fut_agent = geometry.to_agent(fut_world, origin, theta)
    frame = (origin, theta)
    return (obs_agent, fut_agent, frame)
    
    


def build_context(obs_agent, vel_agent, yaw_rate_t, static3):
    """Arma el vector de contexto CAUSAL c ∈ R²⁶ a partir de UNA ventana (con assert de dimensión).

    LAYOUT CONGELADO — Opción A (ver Preguntas/16 y 17):
        c = [ obs_agent aplanado (OBS*2=20) | vel_agent (vx,vy) (2) | yaw_rate (1) | static3 (3) ] = 26
    El bloque static3 lo decide el llamador (build_dataset): Opción A = one-hot de tipo
    (car,truck,van); la variante B (width,length,speed_ini) entra como ABLACIÓN del mismo tamaño
    (D_C sigue 26) sin tocar esta firma.

    ⚠ NO usar (sin,cos)heading (lo que hacía la v0): en marco-agente el heading queda alineado a +x
       → sería constante (inútil); y con el heading del MUNDO filtraría orientación absoluta → dañaría
       el zero-shot. La velocidad ROTADA al marco-agente lo reemplaza (ver Preguntas/17). [v0 archivada
       en archivo/build_context_v0_sincos_heading.py como idea de ablación.]

    RECIBE
        obs_agent  : np.ndarray (OBS, 2)  — pasado YA en marco-agente (de normalize_agent).
        vel_agent  : np.ndarray (2,)      — velocidad (vx,vy) en t=obs_end, YA rotada al marco-agente
                                            (rot(-theta)·v_mundo). Su módulo = rapidez; la componente y
                                            = deriva/giro. NO pasar la velocidad del mundo (rompe invariancia).
        yaw_rate_t : float                — yaw-rate (escalar) en t=obs_end (grados/s).
        static3    : np.ndarray (3,)      — bloque estático. Opción A: one-hot de tipo (car,truck,van).
    DEVUELVE
        np.ndarray (config.D_C,) == (26,).

    POR QUÉ c es CAUSAL (no mete el futuro — ver §INVARIANTES del módulo y Preguntas/04)
        c usa SOLO los OBS=10 pasos de observación (t=-2s..0s). El futuro (fut) y el exit_id
        derivan del porvenir → son ETIQUETA, NUNCA entran en c (sería trampa). El marco-agente
        hace c invariante a posición/orientación global → habilita el zero-shot cross-rotonda
        (Preguntas/03/17). El paquete social/mapa (vecinos, gap al líder) es la ablation +social/+mapa
        (Preguntas/05-06, STRETCH): si se suma, sube D_C y hay que reajustar el contrato.

    LÓGICA (alto nivel)
        1) Aplanar obs_agent a un vector 1-D (OBS*2 = 20).
        2) Concatenar EN ESTE ORDEN: obs aplanado | vel_agent (2) | yaw_rate (1) | static3 (3).
        3) Verificar que el largo sea D_C (26) y devolver.
        ⚠ Concatenar pasando UNA lista de bloques; envolver el escalar yaw_rate como array de 1 elemento.

    HERRAMIENTAS
        obs_agent.reshape(-1) ; np.ravel ; np.concatenate([...])  ← LISTA de arrays (no args sueltos).

    NOTA
        D_C=26 es invariante (si cambiás el layout, mantené la suma=26 o actualizá config.D_C).
        El orden de los bloques debe ser SIEMPRE el mismo (el modelo lo aprende posicional).
    """
    flat = obs_agent.reshape(-1)                                   # (OBS*2 = 20,)
    vel_agent = np.ravel(np.asarray(vel_agent, dtype=float))       # (2,) — velocidad EN marco-agente
    static3 = np.asarray(static3, dtype=float).reshape(-1)         # (3,)
    # OJO: np.concatenate recibe UNA lista de arrays; el escalar yaw_rate se envuelve en [..]
    c = np.concatenate([flat, vel_agent, [yaw_rate_t], static3])
    assert c.shape[0] == config.D_C
    return c
    


# =============================================================================
# 5) exit_id  (ETIQUETA — inciso 1.2)
# =============================================================================

def load_map_points(location_id):
    """Lane graph del .xodr (OpenDRIVE) como nube de puntos, EN EL MARCO DE LOS TRACKS.

    RECIBE
        location_id : int  — 0/1/2 (rotonda; nombres en config.LOC_NAMES).
    DEVUELVE
        np.ndarray (M, 2)  — puntos (x, y) del trazado de las calles, YA en las mismas
        coordenadas que xCenter/yCenter de los tracks (NO se proyecta lat/lon).

    POR QUÉ XODR (y no el .osm)
        El .xodr de rounD trae <offset x y> == (xUtmOrigin, yUtmOrigin) del recordingMeta,
        así que las (x,y) de cada <geometry> del planView ya vienen con el origen restado →
        están en el marco local de los tracks. (El .osm está en lat/lon: exigiría pyproj.)

    LÓGICA
        Por cada <geometry x y hdg length> del planView: tomar el punto INICIAL (x,y) y el
        FINAL aproximado como recta (x+L·cos hdg, y+L·sin hdg). Esa nube cubre anillo +
        brazos; alcanza para los ÁNGULOS de salida (no hace falta evaluar los arcos).
    """
    name = config.LOC_NAMES[location_id]
    xodrs = sorted((config.MAPS_DIR / "opendrive" / f"{location_id}_{name}").glob("*.xodr"))
    if not xodrs:
        raise FileNotFoundError(f"No hay .xodr para loc{location_id} en {config.MAPS_DIR}")
    root = ET.parse(xodrs[0]).getroot()
    pts = []
    for g in root.iter("geometry"):
        x, y = float(g.get("x")), float(g.get("y"))
        hdg, L = float(g.get("hdg")), float(g.get("length"))
        pts.append((x, y))                                    # inicio del segmento
        pts.append((x + L * np.cos(hdg), y + L * np.sin(hdg)))  # fin aprox (recta)
    return np.array(pts, dtype=float)


def derive_exit_ids(exit_angles, map_points, center=None):
    """Asigna cada salida al BRAZO real más cercano (exit_id), ANCLADO AL MAPA.

    RECIBE
        exit_angles : np.ndarray (M,)   — ángulo de salida [0,360) por track
                       (de geometry.polar_exit; descartá los None ANTES de llamar).
        map_points  : np.ndarray (P, 2) — nube del lane graph en marco-track (de load_map_points).
        center      : np.ndarray (2,) | None — centro de la rotonda. Si None, se computa del MAPA
                       (uso legacy/test). build_dataset le pasa el centro del TRÁFICO (Preguntas/25)
                       para que los brazos y las salidas compartan EL MISMO centro.
    DEVUELVE
        labels     : np.ndarray (M,) int   — exit_id = índice del brazo más cercano.
        arm_angles : np.ndarray (n_arms,)  — ángulo central de cada brazo (derivado del MAPA).

    POR QUÉ ANCLAR AL MAPA (ver Preguntas/08)
        Los brazos son un hecho de la calle, no del tráfico → NO hay que fijar k: el nº de
        brazos y sus ángulos SALEN del mapa. Robusto al desbalance (un brazo poco usado igual
        existe en el mapa y recibe su id).

    LÓGICA (a programar)
        1) center = geometry.ring_center(map_points).
        2) Brazos = direcciones donde la calle SALE del anillo:
           - quedate con los map_points con radio > umbral POR ROTONDA (EXIT_R_FACTOR × mediana del radio);
           - su ángulo = geometry.polar_angle(p, center);
           - agrupalos por GAPS angulares: ordenás los ángulos, mirás las diferencias
             circulares entre consecutivos (incluido el wrap 359→primero); un gap grande
             (p.ej. > 25°) separa dos brazos → cada grupo es un brazo. (AUTO-detecta n_arms.)
           - arm_angles = media CIRCULAR de cada grupo (vía atan2(Σsin, Σcos)).
        3) Asignación: para cada exit_angle, el brazo de MENOR distancia ANGULAR
           d(a,b) = min(|a-b|, 360-|a-b|) → exit_id = argmin sobre arm_angles.

    HERRAMIENTAS
        np.sort, np.diff (+ wrap del gap final), np.arctan2 (media circular),
        broadcasting (M,1) vs (n_arms,) + np.argmin para la asignación.

    NOTA (anti-leakage)
        exit_id se deriva de la trayectoria COMPLETA → es ETIQUETA de evaluación, NUNCA
        entra en c. Validación linda: que arm_angles ≈ los picos del histograma de
        exit_angles reales (mapa vs tráfico).
    """
    GAP = 25.0
    if center is None:                                 # legacy/test: el centro sale del MAPA
        center = geometry.ring_center(map_points)      # con center (del TRÁFICO): brazos y salidas comparten centro
    center = np.asarray(center, float)
    radii = np.linalg.norm(map_points - center, axis=1)
    r_out = config.EXIT_R_FACTOR * np.median(radii)   # umbral POR ROTONDA (no el global EXIT_R_OUT, que colapsaba loc0)
    outer = map_points[radii > r_out]

    angles = np.sort(geometry.polar_angle(outer, center))

    gaps = np.diff(np.r_[angles, angles[0] + 360.0])
    cut = np.where(gaps > GAP)[0] + 1
    groups = np.split(angles, cut)

    if len(groups[-1]) == 0:
        groups.pop()
    elif len(groups) > 1:
        groups[0] = np.concatenate([groups[-1], groups[0]])
        groups.pop()

    arm_angles = np.array([circmean(g, high=360.0) for g in groups])

    diff = np.abs(exit_angles[:, None] - arm_angles[None, :])
    dist = np.minimum(diff, 360.0 - diff)
    labels = np.argmin(dist, axis=1)

    return labels, arm_angles
            


def roundabout_center(map_points, traffic_xy):
    """Centro de la rotonda — lo usan build_dataset Y las figuras del EDA (para que NUNCA diverjan).

    DEVUELVE (center (2,), from_traffic bool).
    Por defecto el centro del MAPA (.xodr). Pero si el mapa está MUY sesgado —brazos largos
    asimétricos → |centro_tráfico − centro_mapa| > config.CENTER_BIAS_TOL (caso loc0, ~12.5 m)—
    se usa el centro del TRÁFICO (los autos circulando trazan el anillo de forma simétrica). loc1/loc2
    (mapas ~simétricos, sesgo ~5 m; el tráfico es muestra chica) se quedan con el del mapa.
    Ver Preguntas/25 + ajuste 29/06.
    """
    c_map = geometry.ring_center(map_points)
    c_traf = geometry.ring_center(np.asarray(traffic_xy, float)[:, :2])
    if np.linalg.norm(c_traf - c_map) > config.CENTER_BIAS_TOL:
        return c_traf, True
    return c_map, False


def track_last_points(meta, loc=0):
    """Último punto (mundo) de la trayectoria COMPLETA (capeada a 40 s) de cada track de `loc` presente en meta.

    Reproduce EXACTAMENTE el `track_last` de build_dataset (mismo cap 40 s, mismo orden por frame), pero
    solo para los (recordingId, trackId) que llegaron al dataset (los de meta). Sirve para RE-derivar el
    exit_id con brazos de train (fix arms_from_train de Preguntas/25 → nb07/nb08) sin re-correr el pipeline.
    Carga los CSV crudos de las grabaciones de `loc` (minutos en loc0) → conviene cachear el dict (pickle);
    NO depende del fold (los folds solo cambian qué tracks cuentan como train al derivar los brazos).

    DEVUELVE dict {(recordingId, trackId): np.ndarray (2,)} — la última posición del track (candidata a salida).
    """
    cap = int(config.MAX_DURATION_S * config.RAW_FREQ_HZ)
    out = {}
    mloc = meta[meta[:, 2] == loc]
    for recid in np.unique(mloc[:, 0]):
        tracks = load_tracks(int(recid))
        for tid in np.unique(mloc[mloc[:, 0] == recid][:, 1]):
            tr = tracks[tracks["trackId"] == tid].sort_values("frame").iloc[:cap]
            out[(int(recid), int(tid))] = tr[["xCenter", "yCenter"]].to_numpy()[-1]
    return out


def exit_ids_arms_from_train(meta, frames, train_recs, last_points, loc=0):
    """exit_id SIN FUGA del target (fix arms_from_train, Preguntas/25): el CENTRO y el RADIO de detección
    se derivan SOLO de las grabaciones de TRAIN del fold, y los BRAZOS salen del MAPA (.xodr) anclados a
    ese centro (derive_exit_ids clusteriza los puntos exteriores del mapa; los ángulos de salida de los
    tracks NO influyen en la posición de los brazos). Después cada track (train o val) se asigna al brazo
    más cercano por distancia circular con wrap 0/360. Como el mapa es una fuente externa fija y el centro
    usa solo train, la función de etiquetado no ve val/test. Es el exit_id que exigen el nb07 (colorear el
    latente + ground-truth del clustering) y el nb08 (intent): el horneado en meta[:,3] derivó el centro
    con TODO loc0 (train+val+test juntos → fuga leve del target, ~<1 %).

    RECIBE
        meta, frames : arrays del npz (meta[:,0]=rec, [:,1]=track, [:,2]=loc; frames[:,:2] = "ahora" en mundo).
        train_recs   : ids de grabación del TRAIN del fold (fold["train"] del group_kfold_by_recording).
        last_points  : dict de track_last_points(meta, loc)  (cachearlo: no depende del fold).
    DEVUELVE
        (exit_id (N,) int alineado con meta [-1 = sin salida o fuera de `loc`],
         arm_angles (B,) — los brazos derivados del train,
         center (2,) — el centro derivado del train)
    """
    wmask = meta[:, 2] == loc
    trw = wmask & np.isin(meta[:, 0], train_recs)
    mp = load_map_points(loc)
    center, from_traffic = roundabout_center(mp, frames[trw, :2])         # centro SOLO con la nube del train
    r_cloud = frames[trw, :2] if from_traffic else mp                     # radio de la MISMA fuente que el centro
    r_exit = config.EXIT_DETECT_FACTOR * geometry.ring_radius(r_cloud, center)

    ang = {}                                                              # ángulo de salida por track (nan = no salió)
    for k, p in last_points.items():
        a = geometry.polar_exit(np.asarray(p, float).reshape(1, 2), center, r_out=r_exit)
        ang[k] = np.nan if a is None else float(a)

    # los brazos salen del MAPA anclado al centro-de-train (derive_exit_ids ignora exit_angles
    # para posicionarlos; solo devuelve labels, que acá no se usan)
    _, arm_angles = derive_exit_ids(np.array([]), mp, center=center)

    exit_id = np.full(meta.shape[0], -1, dtype=int)                       # asignación al brazo más cercano (circular)
    widx = np.where(wmask)[0]
    a_win = np.array([ang.get((int(meta[i, 0]), int(meta[i, 1])), np.nan) for i in widx])
    ok = ~np.isnan(a_win)
    d = np.abs(a_win[ok, None] - arm_angles[None, :])
    exit_id[widx[ok]] = np.minimum(d, 360.0 - d).argmin(axis=1)
    return exit_id, arm_angles, center


# =============================================================================
# 6) SPLIT por grabación + anti-leakage  (inciso 1.5)
# =============================================================================

def group_kfold_by_recording(rec2loc, k=5, seed=config.SEED):
    """K folds por GRABACIÓN sobre loc0 (group K-fold, K=5) + loc1/loc2 zero-shot.

    (Antes `split_leave_one_recording_out`; renombrada: hacemos K-fold por grabación (K=5),
     NO leave-one-recording-out (K=22) ni holdout fijo. Ver Preguntas/11 y 12.)

    RECIBE
        rec2loc : dict[int,int]  — {recId: locId} de build_rec2loc.
        k       : int            — nº de folds (5; cada test ≈ 4-5 grabaciones de loc0).
        seed    : int            — shuffle reproducible.
    DEVUELVE
        dict con:
          'folds' : list[dict]  — k folds; cada uno {'train':[recIds], 'val':[recId], 'test':[recIds]}
                                  (val = 1 grabación apartada del train para early-stopping del CVAE;
                                   ROTA por fold con la seed, no es siempre la misma grabación).
          'zeroshot_loc1' : [recId de loc1]   # 1 grabación, fija en todos los folds
          'zeroshot_loc2' : [recId de loc2]   # 1 grabación

    POR QUÉ K-fold y NO holdout (decisión clave — ver Preguntas/12)
        N=22 grabaciones es chico → un holdout (test=4) es muy ruidoso. Con K=5 las 22 pasan por test
        (en folds) → métrica con MEDIA±DESVÍO. El cómputo NO es barrera (CVAE ~1 min/100 ép). K=22 (LORO)
        = overkill (cada fold testearía n=1). loc1/loc2 → zero-shot, NUNCA en train (Preguntas/10). El
        modelo FINAL del CSV se reentrena en TODO loc0; esto es solo para ESTIMAR la métrica.

    LÓGICA (alto nivel)
        1) Separar los recIds por location desde rec2loc → lista de loc0 (22), loc1 (1), loc2 (1).
           ⚠ rec2loc es {recId: locId}: filtrá por el VALOR (locId), las keys son los recIds.
        2) loc1 y loc2 → directo a zero-shot (cada uno su bucket; nunca train/val/test).
        3) Sobre loc0: partir las grabaciones en k folds por grabación (cada recId es atómico).
           Por fold: ese grupo es el test; del resto, apartar 1 grabación (rotada por fold con la
           seed) como inner-val y el sobrante es train.
        4) Devolver los k folds (cada uno {train, val, test}) + los dos buckets zero-shot.
        ℹ Ordenar loc0 antes de barajar es DEFENSIVO (recomendado, no imprescindible): hoy el dict
          ya sale ordenado de build_rec2loc, así que coincide igual; sorted() fija un orden canónico
          y blinda la reproducibilidad si esa construcción cambiara. Ver Preguntas/10.

    HERRAMIENTAS
        from sklearn.model_selection import KFold
        KFold(n_splits=k, shuffle=True, random_state=seed).split(loc0)  — cada recId es atómico, así que
          KFold sobre la LISTA de recIds alcanza (NO hace falta GroupKFold).
        (GroupKFold se usaría si splitearas VENTANAS con groups=recId; acá splitéas recIds → KFold.)
        Alternativa sin sklearn: np.array_split(rng.permutation(loc0), k) → k folds de test.

    NOTA (anti-leakage + reporte)
        Split por GRABACIÓN → ninguna (recordingId,trackId) cae en dos buckets del MISMO fold (no-fuga
        por construcción; assert_no_leakage lo verifica POR fold). Reportá minADE20/intent POR location
        y como MEDIA±DESVÍO sobre los k folds (no un número suelto). loc1/loc2 = caso cualitativo (n=1).
    """
    # 1) separar recIds por location (filtrar por el VALOR locId; loc0 ordenado = orden canónico)
    loc0 = sorted(rec for rec, loc in rec2loc.items() if loc == 0)   # 22 recIds
    loc1 = [rec for rec, loc in rec2loc.items() if loc == 1]          # 1 grabación → zero-shot
    loc2 = [rec for rec, loc in rec2loc.items() if loc == 2]          # 1 grabación → zero-shot

    # 2) k folds por grabación sobre loc0 (KFold devuelve ÍNDICES → hay que mapear a recIds)
    folds = []
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    rng = np.random.default_rng(seed)            # para ROTAR la grabación de inner-val por fold
    for train_idx, test_idx in kf.split(loc0):
        test = [loc0[i] for i in test_idx]       # ~4-5 grabaciones
        pool = [loc0[i] for i in train_idx]      # ~17-18 grabaciones
        v = int(rng.integers(len(pool)))         # val ROTA por fold (con la seed → reproducible);
        val = [pool[v]]                          # antes era pool[:1] = siempre la misma grabación
        train = [r for j, r in enumerate(pool) if j != v]
        folds.append({"train": train, "val": val, "test": test})

    # 3) folds + zero-shot (loc1/loc2 fijos en todos los folds)
    return {"folds": folds, "zeroshot_loc1": loc1, "zeroshot_loc2": loc2}
   


def assert_no_leakage(meta, split_of):
    """Cinturón de seguridad: verifica que NINGUNA (recordingId, trackId) caiga en dos particiones.

    RECIBE
        meta     : np.ndarray (N, k)  — una fila por ventana; columnas con (recordingId, trackId)
                                        (las 2 primeras del contrato meta — ver §SALIDAS del módulo).
        split_of : np.ndarray (N,)    — el split de cada ventana ('train'/'val'/'test', por fold).
    DEVUELVE
        None.  Levanta AssertionError si dos splits comparten alguna (recordingId, trackId).
        En verde: reportar "N=0 trayectorias compartidas entre train/val/test".

    POR QUÉ existe si el split ya es por grabación (ver Preguntas/10)
        La no-fuga está garantizada POR CONSTRUCCIÓN (grabaciones enteras a un solo bucket).
        Esto es el CHEQUEO POSTERIOR independiente: confirma que el tagging de ventanas no rompió
        esa garantía. Importa porque las ventanas solapan 29/30 → si una misma track quedara
        repartida, train vería casi-las-mismas ventanas que test (leakage directo, métrica inflada).

    LÓGICA (alto nivel)
        1) Por cada split, juntar el CONJUNTO de claves (recordingId, trackId) de sus ventanas.
        2) Por cada PAR de splits, chequear que sus conjuntos no compartan ninguna clave.
        3) Si comparten → AssertionError (informando cuántas/cuáles); si no, OK silencioso.

    HERRAMIENTAS
        set de tuplas (recordingId, trackId) por split ; set.isdisjoint / & ;
        itertools.combinations ; np.unique.

    NOTA
        Correr POR fold (cada fold del GroupKFold tiene su propio train/val/test). loc1/loc2
        zero-shot quedan FUERA de los folds (nunca en train) → no participan de este assert.
    """
    meta = np.asarray(meta)
    split_of = np.asarray(split_of)

    # 1) conjunto de claves (recordingId, trackId) por split  (columnas 0 y 1 del contrato meta)
    keys = {}
    for s in np.unique(split_of):
        m = (split_of == s)
        keys[s] = set(zip(meta[m, 0], meta[m, 1]))

    # 2) ningún par de splits puede compartir una clave (si comparte → leakage)
    for a, b in itertools.combinations(keys, 2):
        shared = keys[a] & keys[b]
        assert not shared, (
            f"leakage entre '{a}' y '{b}': {len(shared)} (recordingId,trackId) compartidas "
            f"{sorted(shared)[:10]}"
        )


# =============================================================================
# 7) ORQUESTADOR + CACHÉ  (Paso 11 — sub-gate de datos)
# =============================================================================

def build_dataset(locations=(0,), stride=config.STRIDE, with_exit_id=True):
    """Orquesta TODO el pipeline (pasos 1→6) y devuelve los arrays del contrato congelado.

    RECIBE
        locations : tupla[int]  — qué rotondas procesar (0 = loc0; 1,2 = zero-shot).
        stride    : int         — SOLO el submuestreo 25→5 Hz (make_windows usa config.STRIDE fijo;
                                  usar stride≠config.STRIDE rompería el escalado del yaw_rate y la semántica 2s/4s).
        with_exit_id : bool     — derivar exit_id desde el mapa (False = modo sub-gate rápido, sin .xodr).
    DEVUELVE
        dict de np.ndarray: {obs (N,10,2), fut (N,20,2), c (N,26), y (N,40),
        meta (N,5), frames (N,3)}.   (N ≈ 134k con loc0 + stride 5.)
        meta   = [recordingId, trackId, locationId, exit_id, frame0]  (exit_id=-1 si with_exit_id=False).
        frames = [origin_x, origin_y, theta]  (para des-normalizar con geometry.to_world).
        El SPLIT no se hornea acá: con GroupKFold se aplica DESPUÉS, por-fold, sobre meta[:,0]
        (recordingId) vía group_kfold_by_recording (+ assert_no_leakage). loc1/loc2 = zero-shot
        (su locationId queda en meta[:,2]).

    POR QUÉ una sola función orquestadora
        Es el ÚNICO punto que junta carga→filtros→ventaneo→marco-agente→contexto→etiqueta→split.
        Mantener el orden EXACTO del contrato (filtros ANTES de ventanear, normalizar ANTES de c)
        evita fugas y descuadres de shape. El resultado va directo a cache_npz (regenerable).

    LÓGICA (alto nivel — junta los pasos 1→6, EN ESTE ORDEN)
        1) Obtener rec2loc y recorrer las grabaciones cuyo loc esté en `locations`.
        2) Por grabación: cargar tracks + meta y quedarse con las clases útiles (filter_class).
        3) Por track: descartar las cortas (require_min_length) y casi-quietas (filter_motion),
           capear a 40 s, submuestrear 25→5 Hz y trocear en ventanas (make_windows).
        4) Por ventana: pasar a marco-agente (normalize_agent) y armar el contexto (build_context);
           ir acumulando obs / fut / c / y / meta / frame.
        5) Recién con TODAS las ventanas: computar el centro de cada rotonda DESDE EL TRÁFICO (las
           posiciones del "ahora", NO el mapa → Preguntas/25) y derivar exit_id (si with_exit_id),
           asignando cada ángulo de salida al brazo del mapa más cercano (derive_exit_ids).
        6) Apilar cada lista en un array y devolver el dict del contrato. (El split GroupKFold +
           assert_no_leakage NO van acá: se aplican luego, por-fold, sobre meta[:,0]=recordingId.)
        ⚠ Orden clave: filtrar ANTES de ventanear, y normalizar ANTES de armar el contexto.

    DE DÓNDE SALE CADA FEATURE (Opción A — ver Preguntas/16-17; columnas REALES de rounD)
        · posición (obs/fut)   → columnas xCenter, yCenter.
        · θ (para el marco)    → columna heading en el "ahora": define la rotación de normalize_agent.
                                 (OJO: el heading NO entra en c — sería constante/orientación absoluta.)
        · vel_agent (vx,vy)    → velocidad del "ahora" (xVelocity, yVelocity) ROTADA al marco-agente
                                 con rot(-θ) (misma θ que las posiciones → invariante). NO la del mundo.
        · yaw_rate_t           → variación de heading entre el "ahora" y el paso anterior, escalada a
                                 la frecuencia (×FREQ_HZ). Cuidá el wrap circular: envolvé la resta a ±180°.
        · static3 (one-hot)    → tipo del track (class ∈ car/truck/van) en el orden config.CLASS_ORDER.
                                 [variante B como ablación: width, length, speed_ini — mismo tamaño 3.]
        · exit_id              → UNA vez por track (geometry.polar_exit sobre la trayectoria COMPLETA,
                                 puede dar None si no salió). Se ASIGNA recién DESPUÉS del loop con
                                 derive_exit_ids; en cada ventana poné -1 como placeholder.
        Índices de una ventana que arranca en i:  obs = [i, i+OBS) ; fut = [i+OBS, i+OBS+PRED) ;
        el "ahora" (obs_end) es j = i+OBS-1.
        Cap de duración: truncá el track a MAX_DURATION_S × RAW_FREQ_HZ frames ANTES de submuestrear.
        Borde: si NO salió ninguna ventana, devolvé arrays VACÍOS con las shapes del contrato
        (no llames np.stack([]), que revienta).

    HERRAMIENTAS
        groupby('trackId') (o tracks[tracks.trackId==tid]) ; np.stack / np.asarray ;
        tqdm(...) para barra de progreso (opcional) ; el dict-merge `a | b` (py≥3.9).

    NOTA
        - loc1/loc2 se procesan IGUAL (si están en `locations`) pero NO entran al split de loc0:
          quedan marcadas como zero-shot (test cualitativo). Reportar SIEMPRE por location.
        - Las stats de normalización se calculan SOLO sobre train y se congelan en el checkpoint
          (no acá): build_dataset entrega coords en marco-agente, el escalado va en el trainer.

    ✔ SUB-GATE (17 jun): con locations=(0,), with_exit_id=False, que salga el .npz
       con obs(N,10,2), c(N,26), y(N,40).
    """
    rec2loc = build_rec2loc()
    cap = int(config.MAX_DURATION_S * config.RAW_FREQ_HZ)         # 1000 frames (40 s @ 25 Hz)

    # exit_id ANCLADO AL CENTRO DEL TRÁFICO (ver Preguntas/25): el centro real lo definen los autos
    # circulando (simétricos), no el .xodr (cuyos brazos largos asimétricos sesgan ~12 m en loc0). Por eso
    # se DIFIERE: primero TODAS las ventanas (acumulando el "ahora") → centro del tráfico → salidas + brazos.
    obs_l, fut_l, c_l, y_l, meta_l, frame_l = [], [], [], [], [], []
    track_last = {}     # (locid, recid, tid) -> última posición de la trayectoria COMPLETA (candidata a salida)

    for recid, locid in rec2loc.items():                          # .items() → (recId, locId)
        if locid not in locations:
            continue
        tracks = load_tracks(recid)
        keep = filter_class(load_tracks_meta(recid))              # 1 fila por track útil

        for _, mrow in keep.iterrows():
            tid = int(mrow["trackId"])
            if not require_min_length(int(mrow["numFrames"])):    # track muy corto
                continue
            tr = tracks[tracks["trackId"] == tid].sort_values("frame").iloc[:cap]   # cap 40 s
            xy_full = tr[["xCenter", "yCenter"]].to_numpy()
            if not filter_motion(xy_full):                        # casi-quieto
                continue
            if with_exit_id:                                      # punto final del track: se evalúa DESPUÉS,
                track_last[(locid, recid, tid)] = xy_full[-1]     # con el centro del tráfico (no el del mapa)

            tr5 = subsample_25_to_5hz(tr, stride)                 # 25 → 5 Hz
            pos = tr5[["xCenter", "yCenter"]].to_numpy()
            head = tr5["heading"].to_numpy()
            vx, vy = tr5["xVelocity"].to_numpy(), tr5["yVelocity"].to_numpy()
            frame_id = tr5["frame"].to_numpy()
            onehot_type = np.array([float(mrow["class"] == c) for c in config.CLASS_ORDER])  # static3 (Opción A)

            for i in make_windows(len(tr5)):                      # índices de inicio (5 Hz)
                j = i + config.OBS - 1                            # "ahora" (obs_end)
                obs_w = pos[i:i + config.OBS]
                fut_w = pos[i + config.OBS:i + config.OBS + config.PRED]
                heading_end = float(head[j])
                obs_a, fut_a, (origin, theta) = normalize_agent(obs_w, fut_w, heading_end)

                # velocidad del "ahora" ROTADA al marco-agente (misma θ que las posiciones → invariante)
                vel_agent = geometry.rot(-theta) @ np.array([vx[j], vy[j]])
                yaw_rate_t = ((float(head[j]) - float(head[j - 1]) + 180.0) % 360.0 - 180.0) * config.FREQ_HZ
                c_vec = build_context(obs_a, vel_agent, yaw_rate_t, onehot_type)

                obs_l.append(obs_a)
                fut_l.append(fut_a)
                c_l.append(c_vec)
                y_l.append(fut_a.reshape(-1))
                meta_l.append([recid, tid, locid, -1, int(frame_id[i])])   # exit_id=-1 (placeholder; se asigna abajo)
                frame_l.append([float(origin[0]), float(origin[1]), float(theta)])

    # sin ventanas → arrays vacíos con shapes del contrato (evita np.stack([]))
    if not obs_l:
        return {"obs": np.empty((0, config.OBS, 2)), "fut": np.empty((0, config.PRED, 2)),
                "c": np.empty((0, config.D_C)), "y": np.empty((0, config.D_Y)),
                "meta": np.empty((0, 5), dtype=int), "frames": np.empty((0, 3))}

    obs, fut = np.stack(obs_l), np.stack(fut_l)
    c, y = np.stack(c_l), np.stack(y_l)
    meta = np.array(meta_l, dtype=int)
    frames = np.array(frame_l, dtype=float)
    # exit_id por location, ANCLADO AL CENTRO DEL TRÁFICO (no al del mapa; ver Preguntas/25).
    if with_exit_id:
        for loc in locations:
            wmask = meta[:, 2] == loc
            if not wmask.any():
                continue
            pos_loc = frames[wmask, :2]                                  # "ahora" de cada ventana = nube del tráfico
            mp = load_map_points(loc)                                    # estructura del mapa (brazos)
            center, from_traffic = roundabout_center(mp, pos_loc)        # tráfico si el mapa está sesgado (loc0), si no mapa
            r_cloud = pos_loc if from_traffic else mp                    # ring_radius de la MISMA fuente que el centro
            r_exit = config.EXIT_DETECT_FACTOR * geometry.ring_radius(r_cloud, center)

            # ángulo de salida por track (desde su último punto) con el centro ELEGIDO → nan si no salió
            ang_track = {}
            for k, p in track_last.items():
                if k[0] != loc:
                    continue
                a = geometry.polar_exit(p.reshape(1, 2), center, r_out=r_exit)
                ang_track[k] = np.nan if a is None else float(a)
            widx = np.where(wmask)[0]
            ang_win = np.array([ang_track.get((loc, int(meta[i, 0]), int(meta[i, 1])), np.nan) for i in widx])
            valid = ~np.isnan(ang_win)
            if valid.any():
                # brazos ANCLADOS al MISMO centro elegido → salidas y brazos comparten centro
                labels, _ = derive_exit_ids(ang_win[valid], mp, center=center)
                meta[widx[valid], 3] = labels

    return {"obs": obs, "fut": fut, "c": c, "y": y, "meta": meta, "frames": frames}



def cache_npz(arrays, path):
    """Guarda el dict de arrays en un .npz comprimido (regenerable, NO se versiona — va a .gitignore).

    RECIBE
        arrays : dict[str, np.ndarray]  — la salida de build_dataset ({obs, fut, c, y, meta, ...}).
        path   : str | Path             — típicamente config.PROCESSED_DIR / "loc0.npz".
    DEVUELVE
        None (efecto de I/O: escribe el archivo).

    LÓGICA (alto nivel)
        1) Asegurar que exista la carpeta destino.
        2) Guardar el dict como .npz comprimido, DESEMPAQUETÁNDOLO en kwargs (con **) para que
           cada array quede bajo su propia key — no todo el dict bajo una sola key.
        3) (Opcional) escribir un manifest con SEED/STRIDE/D_C para detectar .npz incompatibles.

    HERRAMIENTAS
        np.savez_compressed(path, **arrays) ; Path.mkdir(parents=True, exist_ok=True).

    NOTA
        El .npz es CACHÉ regenerable (sale de build_dataset) → nunca al repo (pesa y viola la licencia
        de rounD si trae datos). Sincronizar por OneDrive, no por GitHub (ver §0 del contexto maestro).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)          # ** → cada array bajo su propia key


def load_npz(path):
    """Carga un .npz de caché -> dict de arrays (inversa de cache_npz).

    RECIBE
        path : str | Path  — el .npz guardado por cache_npz.
    DEVUELVE
        dict[str, np.ndarray]  — {obs, fut, c, y, meta, frames, split}.

    LÓGICA (alto nivel)
        1) Abrir el .npz (carga perezosa) y materializar un dict {key: array} indexando por key
           (el NpzFile NO expone .shape; hay que entrar a cada array).
        2) Validar el contrato sobre los ARRAYS (c con D_C columnas, y con D_Y) para cazar un .npz viejo.
        3) Devolver el dict.

    HERRAMIENTAS
        np.load(path) → NpzFile ; d.files (lista de keys) ; d[key] / dict(d) para materializar.

    NOTA
        Indexá por key (d["c"]) — el NpzFile en sí NO tiene .shape ni .dtype. Cargá perezoso y validá
        el shape de cada array contra config (D_C/D_Y) para detectar un .npz viejo/incompatible.
    """
    with np.load(path) as d:
        arrays = {k: d[k] for k in d.files}      # materializar indexando por key (NpzFile es perezoso)
    if "c" in arrays:
        assert arrays["c"].shape[1] == config.D_C    # 26
    if "y" in arrays:
        assert arrays["y"].shape[1] == config.D_Y    # 40
    return arrays

"""
geometry.py — Transformaciones geométricas puras (marco-agente, exit_id)
========================================================================

FASE: Semana 1 · Paso 2 (implementar PRIMERO, antes que data.py) · CORE.
RESPONSABILIDAD: toda la matemática de coordenadas, en NumPy puro. SIN I/O,
sin pandas, sin estado global.

------------------------------------------------------------------------------
¿CÓMO "ENTRA" LA DATA acá?  (la duda típica)
------------------------------------------------------------------------------
NO entra leyendo archivos. Estas funciones son PURAS: reciben números o arrays
de numpy como ARGUMENTOS y devuelven el resultado transformado. La data se
carga en `data.py` (con pandas) y desde ahí se LLAMA a estas funciones.

Flujo real:
    data.py  ──lee CSV con pandas──>  saca columnas como arrays numpy
             (xCenter, yCenter, heading, ...)
             ──LLAMA──>  geometry.wrap360(heading_arr)
                         geometry.heading_to_sincos(heading_arr)
                         geometry.to_agent(traj, origin, theta)  ...
             <──devuelve arrays transformados──  los guarda en el .npz

Tipos que se manejan:
  • un "heading"      = float en grados, o array (N,) de grados.
  • una "trayectoria" = array (T, 2):  T pasos, cada uno (x, y) en metros.
  • un "punto"/"centro/origin" = array (2,):  (x, y).
  • un "frame" del marco-agente = (origin (2,), theta float en rad), que data.py
    calcula del presente de cada ventana:  origin = traj[OBS-1],
    theta = heading (rad) en t=OBS-1.  to_agent/to_world los reciben explícitos.

Por eso wrap360 "recibe un número y devuelve un número": sí, pero VECTORIZADO
(si le pasás un array, devuelve un array de la misma forma). La data entra
cuando data.py se lo pasa como argumento.

------------------------------------------------------------------------------
API (lo que vas a implementar) y TEST crítico
------------------------------------------------------------------------------
Ángulos:        wrap360 · unwrap_deg · heading_to_sincos
Marco-agente:   rot · to_agent · to_world      (⭐ to_world ≡ inversa EXACTA de to_agent)
Rotonda:        ring_center · polar_angle · polar_exit

⭐ Antes de seguir al Paso 3, tiene que pasar `tests/test_geometry.py`
   (round-trip `to_world(to_agent(x)) == x`).

DEPENDENCIAS: numpy ; constantes de config.py.
"""

import numpy as np

from src import config


# =============================================================================
# Ángulos
# =============================================================================

def wrap360(deg):
    """Normaliza un ángulo (o array de ángulos) al rango [0, 360).

    RECIBE
        deg : float | np.ndarray   — ángulo(s) en GRADOS, de cualquier forma.
    DEVUELVE
        lo mismo (misma forma) llevado a [0, 360).

    LÓGICA
        Un ángulo y "ángulo ± 360·k" son el mismo. Normalizamos con módulo 360.
        Útil para limpiar `heading` o resultados de sumas/restas de ángulos.

    HERRAMIENTAS
        np.mod(deg, 360.0) (np.mod(-5,360)==355) + np.where para corregir el borde
        360.0 -> 0.0 (np.mod puede devolver 360.0 con negativos diminutos por redondeo).

    EJEMPLO
        wrap360(370) -> 10.0 ;  wrap360(-5) -> 355.0 ;  wrap360(-1e-16) -> 0.0 ;
        wrap360(np.array([359.9, 0.1])) -> array([359.9, 0.1])
    """
    r = np.mod(deg, 360.0)
    # Borde: con negativos diminutos, np.mod da matemáticamente 360 - eps, pero en
    # float redondea a 360.0 (fuera de [0,360)); lo mandamos a 0.0. Sirve escalar y array.
    return np.where(r >= 360.0, 0.0, r)


def unwrap_deg(deg_seq):
    """Desenrolla una SECUENCIA temporal de headings (grados) -> radianes continuos.

    RECIBE
        deg_seq : np.ndarray (T,)  — headings en grados a lo largo del tiempo.
    DEVUELVE
        np.ndarray (T,)  — en RADIANES, "desenrollados" (sin el salto 359°->0°).

    LÓGICA
        Para derivar el yaw-rate (giro por segundo) necesitás diferencias de
        heading; pero el heading salta de 359 a 0 y `np.diff` daría un pico falso.
        `np.unwrap` detecta saltos > π y los corrige (suma/resta 2π) dando una
        curva continua y derivable.

    HERRAMIENTAS
        np.deg2rad (primero a radianes) -> np.unwrap.

    NOTA
        Después, en data.py:  yaw_rate = np.diff(unwrap_deg(h)) * config.FREQ_HZ
        (NUNCA np.diff sobre los grados crudos).
    """
    grad_seq = np.deg2rad(deg_seq)
    return np.unwrap(grad_seq)


def heading_to_sincos(heading_deg):
    """Codifica un heading como (sin, cos): representación continua, sin saltos.

    RECIBE
        heading_deg : float | np.ndarray (N,)  — heading(s) en GRADOS.
    DEVUELVE
        (sin, cos)  — dos floats, o un array (N, 2) si la entrada es un array.

    LÓGICA
        El heading es CIRCULAR (359° ≈ 1°). Pasarlo crudo a un modelo rompe en el
        salto 359->0. (sin θ, cos θ) es continuo y unívoco -> es lo que va en `c`.

    HERRAMIENTAS
        np.deg2rad -> np.sin / np.cos  (opc. np.stack para armar el (N,2)).


    EJEMPLO
        heading 0°  -> (0.0, 1.0)      (mira al eje +x)
        heading 90° -> (1.0, 0.0)
    """

    arr1 = np.array(np.sin(np.deg2rad(heading_deg)))
    arr2 = np.array(np.cos(np.deg2rad(heading_deg)))

    return np.stack((arr1, arr2)).T   


# =============================================================================
# Rotación / marco-agente   (recentrar + rotar; el corazón del preproc)
# =============================================================================

def rot(theta):
    """Matriz de rotación 2x2 para un ángulo theta (en RADIANES).

    RECIBE
        theta : float  — ángulo en radianes.
    DEVUELVE
        np.ndarray (2, 2)  — la matriz que rota un punto (x, y) un ángulo theta
        en sentido antihorario.

    LÓGICA / FÓRMULA
        R(theta) = [[cos θ, -sin θ],
                    [sin θ,  cos θ]]
        La usamos con -theta para ir al marco-agente y con +theta para volver.

    HERRAMIENTAS
        np.cos, np.sin, np.array.
    """
    return np.array([[np.cos(theta), -np.sin(theta)],
                     [np.sin(theta),  np.cos(theta)]])


def to_agent(points, origin, theta):
    """Mundo -> marco-agente: recentra al presente y rota al heading.

    RECIBE
        points : np.ndarray (T, 2)  — posiciones (x, y) en METROS, coords de mundo.
        origin : np.ndarray (2,)    — el punto que pasa a ser (0, 0)  (= traj[OBS-1]).
        theta  : float              — heading en RADIANES en t=OBS-1.
    DEVUELVE
        np.ndarray (T, 2)  — las mismas posiciones en MARCO-AGENTE (recentradas y
        rotadas para que el auto "mire hacia +x").

    LÓGICA  (dos pasos, en orden)
        1) trasladar:  restar `origin`  -> el presente queda en (0, 0).
        2) rotar por -theta  (con rot(-theta))  -> la dirección del heading queda
           alineada al eje +x.  Resultado: toda maniobra en un marco canónico,
           comparable entre rotondas (esto es lo que permite generalizar).

    HERRAMIENTAS
        resta con broadcasting (points - origin) ; rot(-theta) ; producto `@`.
        PISTA de formas: con puntos en filas (T,2), conviene  (points - origin) @ rot(-theta).T
        (o (rot(-theta) @ (points-origin).T).T). Verificá las dimensiones.
    """

    traslate = points - origin
    rotation = traslate @ rot(-theta).T;

    return rotation


def to_world(points, origin, theta):
    """Marco-agente -> mundo: INVERSA EXACTA de to_agent.

    RECIBE
        points : np.ndarray (T, 2)  — posiciones en MARCO-AGENTE (p.ej. una predicción).
        origin : np.ndarray (2,)    — el mismo `origin` que se usó en to_agent.
        theta  : float              — el mismo `theta` que se usó en to_agent.
    DEVUELVE
        np.ndarray (T, 2)  — las posiciones de vuelta en coords de MUNDO (metros).

    LÓGICA  (deshacer en orden inverso)
        1) rotar por +theta  (rot(theta)).
        2) sumar `origin`.

    HERRAMIENTAS
        rot(theta) ; producto `@` ; suma con broadcasting.

    ⭐ INVARIANTE (el test crítico):
        to_world(to_agent(p, o, th), o, th) == p   (hasta tolerancia float).
        Se usa para des-normalizar las predicciones del modelo al mundo real
        (métricas, CSV de la cátedra). Si esto falla, todo lo de arriba miente.
    """
    rotation_original = points @ rot(theta).T
    traslate_original = rotation_original + origin

    return traslate_original


# =============================================================================
# Rotonda / salidas  (centro del anillo + ángulo de salida = exit_id)
# =============================================================================

def ring_center(points, r_min=config.RING_R_MIN, r_max=config.RING_R_MAX,
                n_iter=config.RING_N_ITER):
    """Centro de la rotonda = centroide ITERATIVO del anillo (NO la mediana).

    RECIBE
        points : np.ndarray (M, 2)  — MUCHAS posiciones (x, y) de UNA rotonda (mundo).
        r_min, r_max : float        — banda radial que define el "anillo" (m).
        n_iter : int                — nº de iteraciones.
    DEVUELVE
        np.ndarray (2,)  — (cx, cy), el centro estimado.

    LÓGICA  (por qué iterativo)
        El promedio de TODAS las posiciones está sesgado hacia los carriles de
        aproximación. Iteramos:
          c <- promedio de todos los puntos
          repetir n_iter veces:
              quedarse SOLO con los puntos a distancia del centro en [r_min, r_max]
              (los que están sobre el anillo)  y  c <- promedio de ESOS.
        Converge al centro geométrico del anillo.

    HERRAMIENTAS
        points.mean(axis=0) ; distancia np.hypot(dx, dy) o
        np.linalg.norm(points - c, axis=1) ; máscara booleana para filtrar.
    """
    c = points.mean(axis=0)
    for _ in range(n_iter):
        dists = np.linalg.norm(points - c, axis=1)
        new_points = points[(dists > r_min) & (dists < r_max)]
        c = new_points.mean(axis=0)
        
    return c


def exit_radius(map_points, center=None, factor=config.EXIT_R_FACTOR):
    """Umbral radial de SALIDA por rotonda = factor × mediana del radio de la nube del mapa.

    RECIBE
        map_points : np.ndarray (M, 2)  — nube del lane graph (de data.load_map_points).
        center     : np.ndarray (2,) | None  — centro; si None se calcula con ring_center.
        factor     : float              — config.EXIT_R_FACTOR (1.5).
    DEVUELVE
        float  — radio que separa el ANILLO de los BRAZOS, ADAPTADO al tamaño de la rotonda.

    POR QUÉ (y no un umbral FIJO como EXIT_R_OUT)
        El anillo de cada rotonda está a un radio distinto (neuweiler ~31 m, las otras ~16 m). Un umbral
        fijo que sirve para las chicas cae DENTRO del anillo grande → la nube "exterior" pasa a ser el
        círculo completo (continuo en ángulo) → la detección de brazos colapsa a 1. Escalando con la
        mediana del radio, el umbral queda SIEMPRE por fuera del anillo (verificado: 4/4/4 brazos).
    """
    if center is None:
        center = ring_center(map_points)
    radii = np.linalg.norm(map_points - center, axis=1)
    return float(factor * np.median(radii))


def ring_radius(points, center=None, r_min=config.RING_R_MIN, r_max=config.RING_R_MAX):
    """Radio del ANILLO (robusto): mediana de los radios que caen en la banda [r_min, r_max].

    A diferencia de exit_radius (mediana de TODOS los puntos, que se infla con los brazos largos:
    loc0 da ~31 m), esto estima el radio de la calzada circular (loc0 ~24 m). Se usa para el umbral
    de SALIDA (apenas afuera del anillo), NO para detectar brazos.
    RECIBE points (M,2); center (2,) o None (se calcula con ring_center).
    DEVUELVE float.
    """
    if center is None:
        center = ring_center(points)
    radii = np.linalg.norm(points - center, axis=1)
    band = radii[(radii >= r_min) & (radii <= r_max)]
    return float(np.median(band))


def polar_angle(point, center):
    """Ángulo polar (grados, [0,360)) de un punto respecto al centro de la rotonda.

    RECIBE
        point  : np.ndarray (2,) o (P, 2)  — un punto (x, y) o MUCHOS puntos (vectorizado).
        center : np.ndarray (2,)           — (cx, cy).
    DEVUELVE
        float, o np.ndarray (P,)  — ángulo(s) en grados [0, 360) del vector (point - center).

    LÓGICA
        Vector desde el centro al punto -> su ángulo con atan2.

    HERRAMIENTAS
        np.arctan2(dy, dx)  (¡ojo: PRIMERO dy, después dx!) -> np.degrees -> wrap360.
        Reutilizá wrap360() para el rango [0, 360).
    """
    translation = point - center
    # [..., 1] / [..., 0] -> sirve para un punto (2,) Y para un array de puntos (P, 2)
    deg = np.degrees(np.arctan2(translation[..., 1], translation[..., 0]))

    return wrap360(deg)
    


def polar_exit(traj, center, r_out=config.EXIT_R_OUT):
    """Ángulo de SALIDA de una trayectoria (base del exit_id), o None si truncada.

    RECIBE
        traj   : np.ndarray (T, 2)  — trayectoria COMPLETA del auto (mundo).
        center : np.ndarray (2,)    — centro de la rotonda (de ring_center).
        r_out  : float              — radio mínimo para considerar que "ya salió".
    DEVUELVE
        float  — ángulo de salida en grados [0, 360),  o
        None   — si el ÚLTIMO punto está DENTRO del anillo (el auto no salió, o el
                 track se cortó adentro) -> se descarta, no se le asigna exit_id.

    LÓGICA
        En un track de rounD, una vez que el auto sale se aleja y NO vuelve:
        => el ÚLTIMO punto está fuera del anillo  <=>  el auto salió.
        1) last = traj[-1].
        2) si dist(last, center) > r_out  -> devolver polar_angle(last, center)
           (ese es el brazo de salida).
        3) si no -> None.
        Después, data.py DISCRETIZA ese ángulo en sectores -> exit_id (la ETIQUETA).

        OJO: NO tomes "el último punto que ESTÉ fuera de r_out": los puntos de
        ENTRADA también están fuera, y si el track terminara dentro agarrarías el
        brazo de ENTRADA como si fuera la salida (bug silencioso). Mirá SOLO el
        punto final. (Asume un track que cruza la rotonda; el filtro de "cruce" de
        data.py ya descarta los que pasan tangencialmente sin entrar.)

    HERRAMIENTAS
        traj[-1] ; distancia con np.hypot(dx, dy) o np.linalg.norm(last - center) ;
        polar_angle().

    NOTA (anti-leakage)
        exit_id se deriva de la trayectoria COMPLETA (mira el futuro) -> es una
        ETIQUETA de evaluación, NUNCA entra en el contexto `c`.
    """
    last = traj[-1]
    if np.linalg.norm(last - center) < r_out:
        return None
    return polar_angle(last, center)  

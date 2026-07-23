"""
metrics.py — Métricas de evaluación (desplazamiento + intención)
================================================================

RESPONSABILIDAD: las métricas del proyecto, en numpy y sobre coordenadas de MUNDO (quien
evalúa des-normaliza antes con geometry.to_world). Desplazamiento: ade/fde y sus versiones
best-of-K (min_ade_k / min_fde_k, las métricas headline con K=20). Intención: assign_exits
(endpoint → brazo por ángulo, con compuerta de radio), intent_accuracy (cobertura any-of-K),
intent_plurality (la apuesta top-1) e intent_brier (calibración de la distribución de salida).

CONVENCIÓN: los deterministas devuelven K copias idénticas → su minADE_K es su ADE; los
generativos muestrean K futuros distintos y aprovechan el best-of-K. Mismas fórmulas para
todos: la diferencia es del modelo, no de la métrica.

DEPENDENCIAS: numpy ; config.py (y data.derive_exit_ids como fuente de los brazos).
"""

import numpy as np


# =============================================================================
# Error de desplazamiento (Punto 2)   —  SIEMPRE en mundo (post des-normalización)
# =============================================================================

def ade(pred, gt):
    """Average Displacement Error: error medio de posición a lo largo del futuro.

    ⚠️ POST DES-NORMALIZACIÓN: `pred` y `gt` vienen YA en MUNDO (metros), es
       decir tras aplicar geometry.to_world a la salida del modelo y al target.
       Computar esto en marco-agente normalizado es un bug silencioso.

    RECIBE
        pred : np.ndarray (N, 20, 2)  — UNA trayectoria futura predicha por ventana,
               en METROS / coords de mundo. PRED=config.PRED=20 pasos, cada uno (x, y).
        gt   : np.ndarray (N, 20, 2)  — el futuro REAL (ground truth), misma forma.
    DEVUELVE
        float  — el ADE promediado sobre las N ventanas y los 20 pasos.

    LÓGICA  (de la distancia por paso al escalar)
        El ADE mide, en promedio, "cuántos metros nos equivocamos por paso".
        1) Restar punto a punto:  d = pred - gt   -> (N, 20, 2)  (error vectorial (dx, dy)).
        2) Distancia euclídea por paso:  dist = sqrt(dx^2 + dy^2)  -> (N, 20)
           (norma L2 sobre el último eje, el de las coords).
        3) Promediar sobre los 20 pasos  -> (N,)  (un ADE por ventana).
        4) Promediar sobre las N ventanas  -> escalar.  Devolvemos ese float.

    HERRAMIENTAS
        np.linalg.norm(pred - gt, axis=-1)  -> (N, 20) ;  luego .mean()
        (o .mean(axis=-1) y después .mean()).  Sin loops.
    """
    return float(np.linalg.norm(pred - gt, axis=-1).mean())


def fde(pred, gt):
    """Final Displacement Error: error de posición SOLO en el último paso del futuro.

    ⚠️ POST DES-NORMALIZACIÓN: `pred` y `gt` en MUNDO (metros), tras geometry.to_world.

    RECIBE
        pred : np.ndarray (N, 20, 2)  — trayectoria futura predicha, en METROS / mundo.
        gt   : np.ndarray (N, 20, 2)  — futuro real, misma forma.
    DEVUELVE
        float  — el FDE promediado sobre las N ventanas.

    LÓGICA  (idéntico al ADE pero quedándonos con UN paso, el último)
        El FDE mide "cuántos metros erramos al final del horizonte" (t = PRED-1):
        es más exigente que el ADE porque el error se acumula hacia el final.
        1) Quedarnos con el último paso de cada trayectoria:
           pred_fin = pred[:, -1, :]   y   gt_fin = gt[:, -1, :]   -> ambos (N, 2).
        2) Distancia euclídea por ventana:  dist = sqrt(dx^2 + dy^2)  -> (N,).
        3) Promediar sobre las N ventanas  -> escalar.  Devolvemos ese float.

    HERRAMIENTAS
        np.linalg.norm(pred[:, -1, :] - gt[:, -1, :], axis=-1)  -> (N,) ;  luego .mean()
    """
    return float(np.linalg.norm(pred[:, -1, :] - gt[:, -1, :], axis=-1).mean())


def min_ade_k(preds, gt):
    """minADE_K: el ADE de la MEJOR de las K muestras predichas (best-of-K).

    Es la métrica clave de la predicción MULTIMODAL: premiamos cubrir el futuro
    real con AL MENOS una de las K hipótesis, sin castigar las otras K-1. Por eso
    los deterministas (que devuelven K copias idénticas) NO se benefician: su
    minADE_K coincide con su ADE.

    ⚠️ POST DES-NORMALIZACIÓN: `preds` y `gt` en MUNDO (metros), tras geometry.to_world.

    RECIBE
        preds : np.ndarray (N, K, 20, 2)  — K=config.K=20 trayectorias futuras por
                ventana (la salida cruda del contrato predict), en METROS / mundo.
        gt    : np.ndarray (N, 20, 2)     — futuro real, UNA trayectoria por ventana.
    DEVUELVE
        float  — el minADE_K promediado sobre las N ventanas.

    LÓGICA  (ADE por muestra, mínimo sobre K, media sobre N)
        1) Alinear formas para restar gt a CADA una de las K muestras: insertar un
           eje K en gt  ->  gt[:, None, :, :]  con forma (N, 1, 20, 2)  (broadcast a K).
        2) Distancia euclídea por paso:  dist = norm(preds - gt[:, None], axis=-1)
           -> (N, K, 20).
        3) ADE de cada muestra: promediar sobre los 20 pasos  -> ade_k (N, K).
        4) Mejor muestra por ventana: mínimo sobre el eje K  -> (N,).
        5) Promediar sobre las N ventanas  -> escalar.  Devolvemos ese float.

    HERRAMIENTAS
        np.linalg.norm(..., axis=-1) ;  .mean(axis=-1) sobre los pasos ;
        .min(axis=1) sobre K ;  .mean() final.  Cuidar el orden de los ejes.
    """
    d = np.linalg.norm(preds - gt[:, None], axis=-1)   # (N, K, T)
    return float(d.mean(axis=-1).min(axis=1).mean())   # mean sobre pasos, min sobre K, mean sobre N


def min_fde_k(preds, gt):
    """minFDE_K: el FDE de la MEJOR de las K muestras predichas (best-of-K).

    Mismo espíritu que min_ade_k pero mirando solo el último paso: ¿alguna de las
    K hipótesis llega cerca del destino real? Mide cobertura del punto final.

    ⚠️ POST DES-NORMALIZACIÓN: `preds` y `gt` en MUNDO (metros), tras geometry.to_world.

    RECIBE
        preds : np.ndarray (N, K, 20, 2)  — K=config.K=20 trayectorias por ventana,
                en METROS / mundo.
        gt    : np.ndarray (N, 20, 2)     — futuro real, una trayectoria por ventana.
    DEVUELVE
        float  — el minFDE_K promediado sobre las N ventanas.

    LÓGICA  (FDE por muestra, mínimo sobre K, media sobre N)
        1) Quedarnos con el último paso de todo:
           preds_fin = preds[:, :, -1, :]  -> (N, K, 2) ;  gt_fin = gt[:, -1, :] -> (N, 2).
        2) Alinear para restar gt a cada muestra: gt_fin[:, None, :] -> (N, 1, 2) (broadcast a K).
        3) Distancia euclídea por muestra:  dist = norm(preds_fin - gt_fin[:, None], axis=-1)
           -> (N, K).
        4) Mejor muestra por ventana: mínimo sobre el eje K  -> (N,).
        5) Promediar sobre las N ventanas  -> escalar.  Devolvemos ese float.

    HERRAMIENTAS
        np.linalg.norm(..., axis=-1) ;  .min(axis=1) sobre K ;  .mean() final.
    """
    d = np.linalg.norm(preds[:, :, -1, :] - gt[:, None, -1, :], axis=-1)   # (N, K)
    return float(d.min(axis=1).mean())                 # min sobre K, mean sobre N


# =============================================================================
# Intención / cobertura de salidas (Punto 3 · ¿le pega al brazo de salida?)
# =============================================================================

def assign_exits(endpoints, center, arm_angles, r_min):
    """Asigna cada endpoint (en MUNDO) al brazo de salida más cercano por ÁNGULO; -1 si sigue
    dentro del anillo (no se comprometió a salir). Misma lógica que data.derive_exit_ids, sobre
    puntos predichos en vez de la trayectoria real.

    RECIBE
        endpoints : np.ndarray (..., 2)  — punto final (x,y) en mundo (vale (N,2), (N,K,2), etc.).
        center    : (2,)                 — centro del anillo (geometry.ring_center del mapa).
        arm_angles: (n_arms,)            — ángulo central de cada brazo (de data.derive_exit_ids).
        r_min     : float                — radio mínimo para contar como "saliendo" (p.ej. el radio del anillo).
    DEVUELVE
        np.ndarray (...) int  — exit_id del brazo más cercano por endpoint, o -1 si radio < r_min.

    LÓGICA
        radio y ángulo polar del endpoint respecto al centro; el brazo de menor distancia angular
        circular d(a,b)=min(|a-b|, 360-|a-b|); -1 si el endpoint quedó dentro del anillo.
    """
    e = np.asarray(endpoints, dtype=float)
    flat = e.reshape(-1, 2) - np.asarray(center, dtype=float)
    r = np.hypot(flat[:, 0], flat[:, 1])
    ang = np.degrees(np.arctan2(flat[:, 1], flat[:, 0])) % 360.0          # ángulo polar [0,360)
    diff = np.abs(ang[:, None] - np.asarray(arm_angles)[None, :])
    nearest = np.argmin(np.minimum(diff, 360.0 - diff), axis=1)
    ids = np.where(r >= r_min, nearest, -1)
    return ids.reshape(e.shape[:-1]).astype(int)


def intent_accuracy(pred_exits, gt_exits):
    """Intent accuracy: fracción de ventanas (con salida real conocida) donde ALGUNA de las K
    muestras predice el brazo de salida CORRECTO. La métrica "de fondo" en la rotonda: no mide
    distancia sino si el modelo CUBRE la intención (a qué brazo va el auto).

    RECIBE
        pred_exits : np.ndarray (N, K) int  — exit_id predicho por cada una de las K muestras
                     (de assign_exits; -1 = la muestra no sale / sigue circulando).
        gt_exits   : np.ndarray (N,)   int  — exit_id real por ventana (>=0 un brazo; -1 = no sale
                     dentro del horizonte → se EXCLUYE, no hay brazo correcto que cubrir).
    DEVUELVE
        float ∈ [0,1]  — sobre las ventanas con gt>=0, fracción donde ∃k: pred[n,k]==gt[n].

    INTUICIÓN del contraste
        Un determinista devuelve K copias → una sola apuesta → intent ≈ 1/n_brazos (azar dirigido).
        El CVAE muestrea K futuros distintos → puede cubrir varios brazos → intent alta.
    """
    gt = np.asarray(gt_exits); pred = np.asarray(pred_exits)
    mask = gt >= 0
    if mask.sum() == 0:
        return float("nan")
    hit = (pred[mask] == gt[mask, None]).any(axis=1)
    return float(hit.mean())


def intent_plurality(pred_exits, gt_exits, n_arms):
    """Intent por PLURALIDAD (top-1): fracción de ventanas donde el brazo MÁS VOTADO por las K
    muestras es el correcto. A diferencia de intent_accuracy (any-of-K, que mide cobertura y premia
    rociar), esta mide la CALIDAD de la apuesta: cuán concentrada está la masa en el brazo correcto.

    RECIBE
        pred_exits : (N, K) int — exit_id de cada muestra (de assign_exits; -1 = no sale).
        gt_exits   : (N,)   int — exit_id real (>=0 un brazo; -1 se EXCLUYE).
        n_arms     : int        — número de brazos de la rotonda.
    DEVUELVE
        float ∈ [0,1] — sobre gt>=0, fracción donde argmax_a #{k: pred[n,k]==a} == gt[n].

    INTUICIÓN del contraste
        Un sampler que ROCÍA (GMM marginal) tiene su voto mayoritario en el brazo más común GLOBAL,
        no en el de ESA ventana → cae. El CVAE, condicionado en c, concentra el voto en el brazo
        correcto → gana. Es la precisión de la intención, no solo la cobertura.
    """
    gt = np.asarray(gt_exits); pred = np.asarray(pred_exits)
    mask = gt >= 0
    if mask.sum() == 0:
        return float("nan")
    pe, g = pred[mask], gt[mask]
    counts = np.stack([(pe == a).sum(axis=1) for a in range(n_arms)], axis=1)   # (Nm, n_arms) votos por brazo
    plur = np.where(counts.sum(axis=1) > 0, counts.argmax(axis=1), -1)          # -1 si ninguna muestra sale
    return float((plur == g).mean())


def intent_brier(pred_exits, gt_exits, n_arms):
    """Brier score de la distribución de salida (calibración; MENOR es mejor). Trata las K muestras
    como una distribución empírica sobre los n_arms brazos y mide el error cuadrático contra el
    one-hot del brazo real: sum_a (p_a - 1[a==gt])^2, promediado sobre ventanas con gt>=0. Un sampler
    difuso (GMM) reparte masa sobre brazos equivocados → Brier alto; el CVAE concentra → Brier bajo.
    Es una regla de puntuación PROPIA: premia calibrar, no cubrir.
    """
    gt = np.asarray(gt_exits); pred = np.asarray(pred_exits)
    mask = gt >= 0
    if mask.sum() == 0:
        return float("nan")
    pe, g = pred[mask], gt[mask]
    K = pe.shape[1]
    p = np.stack([(pe == a).sum(axis=1) for a in range(n_arms)], axis=1) / K     # (Nm, n_arms) prob. empírica
    onehot = (np.arange(n_arms)[None, :] == g[:, None]).astype(float)
    return float(((p - onehot) ** 2).sum(axis=1).mean())

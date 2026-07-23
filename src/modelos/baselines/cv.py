"""
cv.py — Constant Velocity (CV): baseline físico, cota inferior / sanity floor
=============================================================================

INCISO 2.1 de la consigna (Punto 2 · "Baselines Determinísticos").

Modelo físico SIN entrenamiento: extrapola en línea recta a velocidad constante.
Es la cota INFERIOR de la escala — el "sanity floor": cualquier modelo con
pretensiones debe superarlo. Como todo determinista, devuelve un único futuro
(K copias idénticas) y por construcción NO escapa al mode-averaging (no puede
representar la bifurcación "sigo en la rotonda vs. salgo por el brazo").

FÓRMULA (en marco-agente):
    x̂_{t+k} = x_t + k · (x_t - x_{t-1})        para k = 1..PRED
En marco-agente el presente x_t = obs[-1] = (0,0) y el paso anterior es
x_{t-1} = obs[-2], así que la velocidad-por-paso es  v = x_t - x_{t-1} = -obs[-2].
La trayectoria predicha colapsa a  x̂_k = k · v  (recta que arranca en (0,0)).

CONTRATO (heredado de TrajectoryModel, congelado el día 1):
    predict(c, K) -> np.ndarray (N, K, PRED, 2)   en MARCO-AGENTE.
    fit(c, y)     -> self   (NO-OP: los físicos no entrenan; se hereda de la base).
La des-normalización a mundo (geometry.to_world) la hace QUIEN evalúa, no el modelo.

DEPENDENCIAS: numpy ; src.config ; src.modelos.base (TrajectoryModel, tile_to_k, obs_from_c).
"""

import numpy as np

from src import config
from src.modelos.base import TrajectoryModel, tile_to_k, obs_from_c


class ConstantVelocity(TrajectoryModel):
    """Velocidad constante: recta a partir del último paso observado (inciso 2.1).

    Modelo FÍSICO, sin parámetros y sin entrenamiento. Hereda el `fit` no-op de
    TrajectoryModel (no lo redefinimos). Toda la "inteligencia" vive en `predict`.

    Es DETERMINISTA: produce un único futuro y lo replica K veces con `tile_to_k`,
    de modo que cumple la forma (N, K, PRED, 2) sin agregar variabilidad real.
    """

    def predict(self, c, K=config.K):
        """Extrapola en línea recta a velocidad constante, en marco-agente.

        RECIBE
            c : np.ndarray (N, 26)  — contexto de N ventanas (layout Opción A).
                Solo usamos el bloque de posiciones observadas c[:, :20]; ignoramos
                vel/yaw_rate/tipo (este modelo se basta con las dos últimas posiciones).
            K : int                 — nº de copias a devolver (default config.K = 20).
                Como el modelo es determinista, las K copias son IDÉNTICAS.
        DEVUELVE
            np.ndarray (N, K, PRED, 2)  — PRED=config.PRED=20 pasos por muestra, en
            MARCO-AGENTE (mismo marco que `y`/`fut`; NO se des-normaliza acá).

        LÓGICA  (pseudocódigo paso a paso)
            1) Reconstruir las observaciones:  obs = obs_from_c(c)  -> (N, OBS, 2),
               con OBS=config.OBS=10.  obs[:, -1] es el "ahora" x_t (≈(0,0) en marco
               -agente); obs[:, -2] es el paso anterior x_{t-1}.
            2) Velocidad-por-paso (vector, una por ventana):
                   v = obs[:, -1] - obs[:, -2]          -> (N, 2)
               (equivale a v = -obs[:, -2] porque obs[:, -1] = (0,0); dejarlo como
               resta explícita es más robusto si el presente no fuese exactamente 0.)
            3) Armar el vector de pasos  k = [1, 2, ..., PRED]  -> (PRED,)
               con np.arange(1, config.PRED + 1).  (Arranca en 1: el primer punto
               predicho es x_t + 1·v, NO x_t.)
            4) Trayectoria determinista por ventana, multiplicando cada paso k por v:
                   traj_det = k[None, :, None] * v[:, None, :]     -> (N, PRED, 2)
               (broadcasting: eje 0 = ventana N, eje 1 = paso k, eje 2 = (x,y).
               Equivale a  x̂_k = k · v  con el presente (0,0) como ancla.)
            5) Replicar a K copias idénticas para cumplir el contrato:
                   return tile_to_k(traj_det, K)        -> (N, K, PRED, 2)
               (tile_to_k inserta el eje K y repite; NO agrega ruido — es determinista.)

        HERRAMIENTAS
            obs_from_c(c) (reconstruye obs desde c[:, :20]) ; resta con broadcasting ;
            np.arange ; indexado con None/np.newaxis para alinear ejes ; tile_to_k.

        NOTA
            No usamos config.FREQ_HZ ni vel_agente (c[:, 20:22]): la "velocidad" ya
            está implícita en la separación obs[-1]-obs[-2], que está en metros-por-paso
            (el mismo paso temporal del futuro). Usar vel_agente·dt daría lo mismo salvo
            redondeo; nos quedamos con la versión puramente geométrica (sanity floor).
        """
        obs = obs_from_c(c)
        v = obs[:, -1] - obs[:, -2]
        k = np.arange(1, config.PRED + 1)
        traj_det = k[None, :, None] * v[:, None, :]
        return tile_to_k(traj_det, K)
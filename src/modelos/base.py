"""
base.py — Contrato común de los modelos + helpers de forma (marco-agente)
========================================================================

QUÉ ES: la clase base abstracta de la que heredan TODOS los modelos del
proyecto (Punto 2 "Baselines Determinísticos" y Punto 3 CVAE). Congela la
interfaz `predict(c, K) -> (N, K, PRED, 2)` y el `fit` no-op de los físicos,
más tres utilitarios de forma que se repiten en cada modelo. Acá SÍ hay código
de verdad en los helpers (son triviales); lo único abstracto es `predict`.

------------------------------------------------------------------------------
EL CONTRATO (congelado el día 1) — lo que cumple cada subclase
------------------------------------------------------------------------------
  fit(self, c, y) -> self
      · c : np.ndarray (N, D_C=26)   — contexto causal (Opción A; ver layout abajo).
      · y : np.ndarray (N, D_Y=40)   — futuro aplanado = fut(N,PRED,2).reshape(N,40).
      · Entrena en sitio y DEVUELVE self (para encadenar `m.fit(c,y).predict(c)`).
      · Los modelos FÍSICOS (CV, CYRA) NO entrenan: heredan este no-op tal cual.

  predict(self, c, K=config.K) -> np.ndarray (N, K, PRED=20, 2)
      · Salida en MARCO-AGENTE (igual que `y`/`fut`). La des-normalización al
        mundo (geometry.to_world) la hace QUIEN EVALÚA, nunca el modelo.
      · Los modelos DETERMINISTAS calculan UN único futuro (N,PRED,2) y devuelven
        K copias idénticas con `tile_to_k` (no escapan al mode-averaging: ése es
        justo el punto pedagógico del Punto 2).

------------------------------------------------------------------------------
LAYOUT de c[26] (Opción A, congelado) — cómo leer el contexto en cada modelo
------------------------------------------------------------------------------
  c = [ pos_agente_aplanado (OBS*2=20) | vel (vx,vy) (2) | yaw_rate (1) | one-hot tipo (3) ]
    · pos_agente : las OBS=10 posiciones observadas en marco-agente, aplanadas.
      Reconstruir con `obs_from_c(c)` -> (N, OBS, 2). La ÚLTIMA posición (el
      "ahora", t=obs_end) es (0,0); la anterior es obs[:, -2].
    · vel      = c[:, 20:22]  (vx, vy en m/s; vx>0 = hacia adelante).
    · yaw_rate = c[:, 22]     (grados/s).
    · one-hot  = c[:, 23:26]  (car, truck, van).

DEPENDENCIAS: numpy ; constantes de config.py. (Sin torch ni sklearn acá.)
"""

import abc

import numpy as np

from src import config


# =============================================================================
# Clase base abstracta
# =============================================================================

class TrajectoryModel(abc.ABC):
    """Interfaz común de todos los modelos de predicción de trayectorias.

    Define el contrato `fit`/`predict` y nada más (sin estado propio): cada
    subclase agrega sus parámetros. Hereda de `abc.ABC` para que no se pueda
    instanciar directamente y para forzar a implementar `predict`.

    SUBCLASES (Punto 2): ConstantVelocity, ConstantYawRateAccel,
    MLPRegressorMSE, MLPRegressorLaplace, RFMultiOutput.
    """

    def fit(self, c, y, c_val=None, y_val=None):
        """Entrena el modelo. Por defecto NO hace nada (modelos físicos).

        RECIBE
            c     : np.ndarray (N, config.D_C)   — contexto causal de TRAIN (layout Opción A).
            y     : np.ndarray (N, config.D_Y)   — futuro aplanado de TRAIN (target de regresión).
            c_val : np.ndarray (M, config.D_C) | None — contexto de VALIDACIÓN (early stopping).
            y_val : np.ndarray (M, config.D_Y) | None — futuro de validación.
                    El val es la GRABACIÓN apartada del fold (held-out POR GRABACIÓN → sin
                    fuga: no comparte ningún (recordingId, trackId) con el train). Lo pasa el
                    harness de evaluación; los modelos que NO hacen early stopping lo ignoran.
        DEVUELVE
            self  — siempre, entrene o no (permite `m.fit(c, y).predict(c)`).

        LÓGICA
            Implementación por defecto = no-op: los modelos FÍSICOS (CV, CYRA) no aprenden
            parámetros (su predicción sale de la cinemática de `c`), así que heredan este
            método tal cual e ignoran c_val/y_val. Los modelos ENTRENABLES SOBREESCRIBEN
            este método: el MLP y el CVAE usan (c_val, y_val) para el early stopping; el
            Random Forest los acepta por uniformidad de la interfaz pero los ignora.
        """
        return self

    @abc.abstractmethod
    def predict(self, c, K=config.K):
        """Predice K futuros por muestra, en MARCO-AGENTE.  (ABSTRACTO)

        RECIBE
            c : np.ndarray (N, config.D_C=26)  — contexto causal (layout Opción A).
            K : int                            — nº de futuros por muestra (def. config.K=20).
        DEVUELVE
            np.ndarray (N, K, config.PRED=20, 2)  — K trayectorias futuras por muestra,
            en MARCO-AGENTE (mismas coords que `y`/`fut`; la vuelta al mundo la hace
            quien evalúa, con geometry.to_world).

        CONTRATO
            · La forma de salida SIEMPRE es (N, K, PRED, 2); validala con
              `assert_pred_shape(out, N, K)` antes de retornar.
            · Los modelos DETERMINISTAS arman su único futuro (N, PRED, 2) y lo
              replican K veces con `tile_to_k(traj, K)`.
            · Los modelos PROBABILÍSTICOS (CVAE, Punto 3) muestrean K futuros
              distintos del latente; ahí K copias NO aplica.

        Método ABSTRACTO: cada subclase DEBE implementarlo (su cuerpo es lo único
        que cambia entre modelos).
        """
        raise NotImplementedError


# =============================================================================
# Helpers de forma (implementados de verdad: utilitarios triviales)
# =============================================================================

def tile_to_k(traj, K):
    """Replica un único futuro K veces -> (N, K, PRED, 2).  (modelos deterministas)

    RECIBE
        traj : np.ndarray (N, config.PRED, 2)  — el ÚNICO futuro predicho por muestra.
        K    : int                             — nº de copias (= K del contrato).
    DEVUELVE
        np.ndarray (N, K, config.PRED, 2)  — el mismo futuro repetido K veces en el eje 1.

    LÓGICA
        Insertamos un eje nuevo en la posición 1 y lo repetimos K veces. Así un
        modelo determinista cumple el contrato (N, K, PRED, 2) entregando K copias
        idénticas de su predicción (mode-averaging: todas las "muestras" coinciden).
    """
    return np.repeat(traj[:, None, :, :], K, axis=1)


def obs_from_c(c):
    """Reconstruye las posiciones observadas desde el contexto: (N, 26) -> (N, OBS, 2).

    RECIBE
        c : np.ndarray (N, config.D_C=26)  — contexto causal (layout Opción A).
    DEVUELVE
        np.ndarray (N, config.OBS=10, 2)  — las OBS posiciones observadas en marco-agente.

    LÓGICA
        El primer bloque de `c` (las OBS*2=20 primeras columnas) es `pos_agente`
        aplanado. Lo des-aplanamos a (N, OBS, 2). Recordatorio del layout: la
        ÚLTIMA posición obs[:, -1] es el "ahora" = (0,0) y obs[:, -2] es el paso
        anterior (de ahí sale, p.ej., el desplazamiento del último paso en CV).

    HERRAMIENTAS
        c[:, :config.OBS * 2].reshape(-1, config.OBS, 2).
    """
    return c[:, :config.OBS * 2].reshape(-1, config.OBS, 2)


def assert_pred_shape(out, N, K):
    """Valida que una predicción cumpla la forma del contrato. (chequeo de sanidad)

    RECIBE
        out : np.ndarray  — la salida de un predict, a validar.
        N   : int         — nº de muestras esperado.
        K   : int         — nº de futuros por muestra esperado.
    DEVUELVE
        nada (None); lanza AssertionError si la forma no es (N, K, config.PRED, 2).

    LÓGICA
        Cada predict debe llamar a esto justo antes de retornar, para que un error
        de forma falle acá (con mensaje claro) y no más adelante en la evaluación.
    """
    esperada = (N, K, config.PRED, 2)
    assert out.shape == esperada, f"forma de predict {out.shape}, se esperaba {esperada}"

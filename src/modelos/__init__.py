"""
PF_Trayectorias · paquete `src.modelos`
=======================================

Los modelos de predicción de trayectorias, todos detrás de la MISMA interfaz
(heredan de `TrajectoryModel` en `base.py`) y organizados en dos subpaquetes por
familia:

    base.py                  — contrato común `predict(c,K)->(N,K,PRED,2)` + helpers de forma
                               (COMPARTIDO por ambas familias; vive en la raíz del paquete).
    baselines/   (Punto 2)   — 5 determinísticos que NO escapan al mode-averaging:
                               ConstantVelocity, ConstantYawRateAccel, MLPRegressorMSE,
                               MLPRegressorLaplace, RFMultiOutput.
    generativos/ (Punto 3)   — escala generativa progresiva hasta el CVAE:
                               GMMTrajectory, MixtureDensityNetwork, NoisyConditionalAE, CVAE.

CONTRATO COMÚN (congelado el día 1)
    fit(self, c, y, c_val=None, y_val=None) -> self
        · c:(N,26) contexto causal ; y:(N,40) futuro aplanado ; (c_val,y_val)=val del fold (sin fuga).
    predict(self, c, K=config.K) -> np.ndarray (N, K, PRED=20, 2)   EN MARCO-AGENTE
        · Deterministas: K copias idénticas (tile_to_k). Generativos: K muestras DISTINTAS.
        · La des-normalización al mundo (geometry.to_world) la hace QUIEN EVALÚA.

USO (la API se mantiene PLANA pese a los subpaquetes):
    from src.modelos import ConstantVelocity, MLPRegressorMSE, CVAE        # o
    from src import modelos ;  modelos.CVAE(...)

Estado: TODOS implementados y evaluados (baselines en nb03, generativos en nb04-06).
"""

from src.modelos.base import TrajectoryModel, tile_to_k, obs_from_c, assert_pred_shape
from src.modelos.baselines import (
    ConstantVelocity,
    ConstantYawRateAccel,
    MLPRegressorMSE,
    MLPRegressorLaplace,
    RFMultiOutput,
)
from src.modelos.generativos import (
    GMMTrajectory,
    MixtureDensityNetwork,
    NoisyConditionalAE,
    CVAE,
    CVAE_GRU,
    EndpointCVAE,
    CVAE_TCN,
)

__all__ = [
    "TrajectoryModel", "tile_to_k", "obs_from_c", "assert_pred_shape", "ConstantVelocity", "ConstantYawRateAccel", "MLPRegressorMSE", "MLPRegressorLaplace", "RFMultiOutput", "GMMTrajectory", "MixtureDensityNetwork", "NoisyConditionalAE", "CVAE", "CVAE_GRU", "EndpointCVAE", "CVAE_TCN",
]

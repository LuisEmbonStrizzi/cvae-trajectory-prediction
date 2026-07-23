"""
src.modelos.baselines — Punto 2: baselines determinísticos (5 modelos)
======================================================================

Los cinco modelos que fundan el piso del proyecto y muestran que NINGÚN
predictor determinístico escapa al *mode-averaging* (la motivación del CVAE).
Todos cumplen el contrato congelado `predict(c, K) -> (N, K, PRED=20, 2)` en
marco-agente (heredan de `TrajectoryModel` en `src/modelos/base.py`, que vive un
nivel arriba y es COMPARTIDO con los generativos).

MODELOS (escala de complejidad creciente)
    ConstantVelocity      (cv.py)            — extrapola la velocidad del último paso (física pura).
    ConstantYawRateAccel  (cyra.py)          — cinemática yaw-rate + aceleración constantes (física pura).
    MLPRegressorMSE       (mlp_mse.py)       — MLP c->y con MSE (la BISAGRA: predice la media -> mode-averaging).
    MLPRegressorLaplace   (mlp_laplace.py)   — mismo MLP con NLL Laplace (predice la mediana).
    RFMultiOutput         (rf_trajectory.py) — Random Forest multi-salida (reuso TP2).

Se re-exportan acá para que `src.modelos` los exponga planos
(`from src.modelos import ConstantVelocity`, etc.).
"""

from src.modelos.baselines.cv import ConstantVelocity
from src.modelos.baselines.cyra import ConstantYawRateAccel
from src.modelos.baselines.mlp_mse import MLPRegressorMSE
from src.modelos.baselines.mlp_laplace import MLPRegressorLaplace
from src.modelos.baselines.rf_trajectory import RFMultiOutput

__all__ = [
    "ConstantVelocity",
    "ConstantYawRateAccel",
    "MLPRegressorMSE",
    "MLPRegressorLaplace",
    "RFMultiOutput",
]

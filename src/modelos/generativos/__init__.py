"""
src.modelos.generativos — Punto 3: modelos generativos (aproximaciones progresivas)
===================================================================================

La escala generativa que culmina en el CVAE, en orden de complejidad creciente.
Cada modelo agrega lo que le faltaba al anterior; juntos arman el argumento de por
qué el CVAE es el modelo correcto para `p(y|c)` multimodal en rotondas. Todos
cumplen el MISMO contrato `predict(c, K) -> (N, K, PRED=20, 2)` que los baselines
(heredan de `TrajectoryModel` en `src/modelos/base.py`), pero acá las K muestras son
DISTINTAS (se muestrean), no copias.

LA PROGRESIÓN (y qué limitación arregla cada paso)
    1. GMMTrajectory        (gmm.py)      — multimodal pero MARGINAL (ignora c).
    2. MixtureDensityNetwork(mdn.py)      — + condicional, pero modos DISCRETOS y entrenamiento inestable.
    3. NoisyConditionalAE   (noise_ae.py) — + latente CONTINUO, pero SIN prior muestreable (no regulariza z).
    4. CVAE                 (cvae.py)     — + objetivo PRINCIPIADO (ELBO con KL al prior): resuelve las 3.
    5. CVAE_GRU             (cvae_gru.py)  — el ganador con el pasado leído en SECUENCIA (GRU) en vez de aplanado (Punto 5.1, SOTA).
    6. EndpointCVAE         (pecnet.py)    — decide primero el ENDPOINT (la salida) y después la trayectoria (Punto 5.2, estilo PECNet).
    7. CVAE_TCN             (cvae_tcn.py)  — el pasado leído con conv1d CAUSALES dilatadas (Punto 5.4) — EL MODELO FINAL del proyecto.

Estado: TODOS implementados y evaluados (nb04-nb06); el CVAE-TCN es el modelo final del proyecto.
"""

from src.modelos.generativos.gmm import GMMTrajectory
from src.modelos.generativos.mdn import MixtureDensityNetwork
from src.modelos.generativos.noise_ae import NoisyConditionalAE
from src.modelos.generativos.cvae import CVAE
from src.modelos.generativos.cvae_gru import CVAE_GRU
from src.modelos.generativos.pecnet import EndpointCVAE
from src.modelos.generativos.cvae_tcn import CVAE_TCN

__all__ = [
    "GMMTrajectory",
    "MixtureDensityNetwork",
    "NoisyConditionalAE",
    "CVAE",
    "CVAE_GRU",
    "EndpointCVAE",
    "CVAE_TCN",
]

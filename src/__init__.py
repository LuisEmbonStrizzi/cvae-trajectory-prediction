"""
PF_Trayectorias · paquete `src`
===============================

El código del proyecto, separado de los notebooks: config (constantes y semilla), geometry
(marco-agente y geometría de la rotonda), data (rounD → ventanas + splits + exit_id),
metrics, losses, trainer, plots (figuras con el estilo unificado) y el paquete modelos/
(baselines + generativos, todos bajo el mismo contrato predict(c, K) → (N, K, 20, 2)).

Uso típico en un notebook:  from src import config, data, geometry, metrics, plots, modelos
"""

__version__ = "0.0.0"  # 0.0.0 = esqueleto; se versiona al implementar.

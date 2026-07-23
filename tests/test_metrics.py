"""
test_metrics.py — Tests de metrics.py
=====================================

FASE: Semana 1–2 · CORE. Marco: pytest.

------------------------------------------------------------------------------
TESTS A IMPLEMENTAR (contrato)
------------------------------------------------------------------------------
  test_min_ade_k_caso_juguete()
        si una de las K predicciones es exactamente la GT → min_ade_k == 0.
        si todas son iguales (modelo unimodal) → min_ade_k == ade de esa única.
  test_ade_fde_relacion()
        sobre trayectorias conocidas, ade y fde dan los valores calculados a mano.
  test_intent_accuracy()
        cubre la salida real si alguna de las K cae en su sector; si ninguna, 0.
  test_ece_en_rango()
        ece ∈ [0, 1] ; ece de un modelo perfectamente calibrado ≈ 0.
  test_metricas_en_mundo_no_en_marco_agente()
        las métricas se computan tras to_world; verificar invariancia esperada.
  test_bootstrap_ci_cubre_la_media()
        el IC95 % por bootstrap contiene la media puntual.

DEPENDENCIAS: pytest, numpy ; src.metrics, src.geometry, src.config.
"""

# TODO: implementar los tests de métricas (pytest).

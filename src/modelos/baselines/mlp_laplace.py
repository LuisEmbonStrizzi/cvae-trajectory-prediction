"""
mlp_laplace.py — Baseline determinista 2.4: MLP con pérdida L1 (Laplace) → mediana
==================================================================================

QUÉ ES: el cuarto baseline determinístico del Punto 2 de la consigna (inciso 2.4).
Es EXACTAMENTE el mismo MLP que MLPRegressorMSE (misma arquitectura, mismo c→y,
mismo predict, misma forma de salida) pero ENTRENADO con otra pérdida: en vez de
MSE (L2) usamos L1 (error absoluto). Por eso heredamos de MLPRegressorMSE y
sobreescribimos SOLO lo necesario: la función de pérdida. Nada más cambia.

POR QUÉ IMPORTA (el punto pedagógico del inciso):
  · MSE ≡ −log-verosimilitud de una GAUSSIANA de varianza fija → su óptimo es la
    MEDIA condicional E[y|c].
  · L1  ≡ −log-verosimilitud de una LAPLACE de escala fija → su óptimo es la
    MEDIANA condicional med[y|c].
  Cambiar MSE→L1 es, entonces, cambiar el estimador puntual que el modelo
  aprende: de la media a la mediana. La mediana es más robusta a outliers, pero
  —y esto es lo que el informe tiene que dejar clarísimo— SIGUE SIENDO UN ÚNICO
  punto por instante: el modelo es igual de UNIMODAL que el de MSE.

¿CAMBIA ALGO EN LAS BIFURCACIONES?  (la pregunta del enunciado)
  NO escapa al mode-averaging. En una rotonda, ante un mismo contexto c hay
  varios futuros plausibles (seguir en el anillo / tomar la salida). El target
  condicional p(y|c) es MULTIMODAL. La media (MSE) cae ENTRE las dos ramas
  (promedia trayectorias → un futuro "fantasma" que recorre el medio de la
  bifurcación, físicamente imposible). La mediana (L1) NO promedia: en cada
  coordenada elige el valor central de la distribución condicional, así que
  tiende a "pegarse" a la rama MÁS PROBABLE (la moda mayoritaria) en lugar de
  quedar en el aire entre ambas. Es un fallo distinto, a veces visualmente menos
  catastrófico, pero IGUAL DE DETERMINISTA: una sola predicción, no captura las
  K modas. Sirve como contraste directo de MSE para motivar por qué hace falta
  un modelo GENERATIVO (el CVAE) que muestree de p(y|c) en vez de colapsarla a
  un estadístico puntual.

CONTRATO (heredado, NO se toca):
  fit(c, y) -> self            entrena el MLP (idéntico a MSE salvo la loss).
  predict(c, K=config.K) -> np.ndarray (N, K, PRED, 2)  EN MARCO-AGENTE.
     · determinista ⇒ devuelve K copias idénticas de su único futuro
       (vía el helper base.tile_to_k, heredado de MLPRegressorMSE).

DEPENDENCIAS: numpy (módulo). torch SOLO dentro de los métodos (import perezoso).
"""

import torch


import numpy as np  # noqa: F401  (presente por convención; la lógica real usa torch perezoso)

from src import config
from src.modelos.baselines.mlp_mse import MLPRegressorMSE


class MLPRegressorLaplace(MLPRegressorMSE):
    """MLP determinista entrenado con L1 (Laplace) → predice la MEDIANA condicional.

    Misma arquitectura, mismo flujo c→y, mismo `predict` (K copias idénticas) que
    MLPRegressorMSE. La ÚNICA diferencia es la pérdida de entrenamiento:
    MSE (L2, media) → L1 (error absoluto, mediana). Por eso heredamos de
    MLPRegressorMSE y reescribimos SOLO el método que define la loss; todo lo
    demás (__init__, construcción de la red, _forward, fit, predict, tile_to_k)
    se REUTILIZA tal cual del padre.

    Sigue siendo UNIMODAL: una única trayectoria por contexto. No resuelve la
    bifurcación de la rotonda (ver el encabezado del módulo).
    """


    def _loss(self, y_hat, y_true):
        """Pérdida L1 (error absoluto medio) — reemplaza al MSE del padre.

        RECIBE
            y_hat  : torch.Tensor (B, D_Y=40)  — salida de la red para el batch
                     (futuro aplanado predicho, en marco-agente).
            y_true : torch.Tensor (B, D_Y=40)  — target del batch (= y del contrato).
        DEVUELVE
            torch.Tensor escalar  — la pérdida del batch, lista para `.backward()`.
            DEBE ser exactamente la misma firma/forma que la `_loss` de MSE del
            padre (mismo contrato), para que el `fit` heredado funcione sin tocar.

        LÓGICA  (lo ÚNICO que cambia respecto de MLPRegressorMSE)
            El MSE del padre hace  mean( (y_hat − y_true)**2 ).
            Acá, en cambio:
              1) import perezoso:  `import torch`  (DENTRO del método; torch no
                 está a nivel de módulo).
              2) residuo:  r = y_hat − y_true                (tensor (B, 40)).
              3) error absoluto elemento a elemento:  |r|     (torch.abs).
              4) reducir a un escalar con `mean()` sobre TODO el tensor
                 (promedia sobre el batch y sobre las 40 coords), MISMA reducción
                 que usa el MSE del padre — no cambiar la reducción, solo el
                 cuadrado por el valor absoluto.
              5) devolver ese escalar.
            Equivalente a `torch.nn.functional.l1_loss(y_hat, y_true)` (o
            `torch.nn.L1Loss()(y_hat, y_true)`); cualquiera de las dos formas
            sirve y es lo más limpio. Lo importante conceptual: |·| en vez de (·)².

        POR QUÉ L1 = mediana (para el informe, no hace falta codearlo)
            Minimizar E|y − ŷ| en ŷ da la MEDIANA de y; minimizar E(y − ŷ)² da la
            MEDIA. Por eso este modelo aprende la mediana condicional y el de MSE
            la media condicional. Ambos son un ÚNICO punto ⇒ ambos unimodales.

        HERRAMIENTAS
            import torch (perezoso) ; torch.abs / .mean  o
            torch.nn.functional.l1_loss / torch.nn.L1Loss.
        """
        return torch.abs(y_hat - y_true).mean()
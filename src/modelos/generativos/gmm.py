"""
gmm.py — GMM marginal sobre el futuro (Punto 3 · aproximación progresiva 1/4)
=============================================================================

PRIMER paso de la escala generativa. Un Gaussian Mixture Model ajustado sobre
los futuros `y[40]` del train, que **ignora el contexto `c`**. Su único trabajo
es demostrar el primer ladrillo que le falta a los baselines: que **la
multimodalidad SÍ se puede representar** con una densidad de varios modos (un
auto puede seguir o salir → dos "bultos" de probabilidad), algo imposible para
un regresor que devuelve un punto.

QUÉ APORTA Y QUÉ LE FALTA (el eje de la progresión)
    (+) Es multimodal: muestrear K futuros del GMM da trayectorias DISTINTAS que
        cubren varios modos → su minADE_K SÍ puede bajar con K (a diferencia de
        los deterministas, donde las K muestras son copias).
    (−) Es MARGINAL, no condicional: `p(y)`, no `p(y|c)`. Como no mira `c`, da los
        mismos futuros globalmente plausibles en cualquier ventana, sin adaptarse
        a la velocidad/posición/tipo del auto. Esa es la limitación que arregla el
        paso siguiente (la MDN, que condiciona en `c`).

CONTRATO (heredado de TrajectoryModel en ../base.py):
    fit(self, c, y, c_val=None, y_val=None) -> self   — ajusta el GMM sobre `y` (IGNORA `c`).
    predict(self, c, K) -> np.ndarray (N, K, PRED=20, 2)  en MARCO-AGENTE
      · A diferencia de los deterministas, acá las K muestras son DISTINTAS
        (se muestrean del GMM), pero IGUALES para toda fila (no dependen de `c`).

DEPENDENCIAS: numpy ; scikit-learn (sklearn.mixture.GaussianMixture) ; config.py ;
base.py (TrajectoryModel). sklearn se importa PEREZOSO dentro de los métodos.
"""

import numpy as np

from src import config
from src.modelos.base import TrajectoryModel, assert_pred_shape


class GMMTrajectory(TrajectoryModel):
    """GMM de `n_components` gaussianas sobre el futuro aplanado `y[40]` (no condicional).

    Ajusta una mezcla de gaussianas sobre TODOS los futuros del train (en marco-agente,
    dimensión 40) y, al predecir, muestrea K trayectorias de esa misma mezcla. Es la
    primera evidencia de que una densidad multimodal captura las bifurcaciones; su techo
    es que, al no condicionar en `c`, no puede ser preciso por ventana.

    ATRIBUTOS (se setean en fit; antes None)
        self.gmm          : sklearn.mixture.GaussianMixture — la mezcla ajustada sobre y[40].
        self.n_components : int — nº de modos de la mezcla (hiperparámetro; ablación).
    """

    def __init__(self, n_components=12, covariance_type="diag", seed=config.SEED):
        """Guarda hiperparámetros; deja el GMM sin ajustar (se ajusta en fit).

        RECIBE
            n_components   : int  — nº de gaussianas de la mezcla (cuántos "modos" globales;
                                    arrancar en ~12 y barrer como ablación: pocos = subajuste, muchos = ruido).
            covariance_type: str  — "diag" (recomendado en 40-D: barato y estable) o "full".
            seed           : int  — semilla del GMM (random_state) para reproducibilidad.
        DEVUELVE
            None.
        LÓGICA
            1) super().__init__().
            2) Guardar self.n_components, self.covariance_type, self.seed.
            3) self.gmm = None (se crea/ajusta en fit).
        """
        super().__init__()
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.seed = seed
        self.gmm = None

    def fit(self, c, y, c_val=None, y_val=None):
        """Ajusta el GMM sobre los futuros `y` del train. IGNORA `c` (es marginal).

        RECIBE
            c : np.ndarray (N, 26)  — contexto; NO se usa (el GMM es marginal). Está por contrato.
            y : np.ndarray (N, 40)  — futuros aplanados del train = el dato sobre el que se ajusta la mezcla.
            c_val, y_val            — se ignoran (no hay early stopping; EM ajusta hasta converger).
        DEVUELVE
            self.

        LÓGICA (numerado)
            1) `from sklearn.mixture import GaussianMixture` (perezoso).
            2) Crear el GMM: GaussianMixture(n_components=self.n_components,
               covariance_type=self.covariance_type, random_state=self.seed).
            3) Ajustarlo SOLO con `y` (N,40): self.gmm.fit(y). (NO se concatena `c`: es marginal.)
            4) return self.

        NOTA
            Es la única "fuente" de futuros: por ser marginal, en predict da lo mismo para toda
            fila. Si en el barrido el GMM no converge, subir max_iter o bajar n_components.

        HERRAMIENTAS
            sklearn.mixture.GaussianMixture(.fit).
        """
        from sklearn.mixture import GaussianMixture
        self.gmm = GaussianMixture(n_components=self.n_components, covariance_type=self.covariance_type, random_state=self.seed)
        self.gmm.fit(y)
        return self

    def predict(self, c, K=config.K):
        """Muestrea K futuros del GMM para cada una de las N filas (mismos para toda fila).

        RECIBE
            c : np.ndarray (N, 26)  — solo se usa para saber N (cuántas filas devolver); el contenido NO importa.
            K : int                 — nº de muestras por fila.
        DEVUELVE
            np.ndarray (N, K, PRED=20, 2)  — K futuros muestreados, en MARCO-AGENTE.

        LÓGICA (numerado)
            1) N = c.shape[0]. assert self.gmm is not None (avisar "llamá a fit antes de predict").
            2) Muestrear N*K vectores y[40] del GMM:  samples, _ = self.gmm.sample(N * K)
               (sklearn devuelve (n_samples, 40); descartá el segundo valor = etiqueta de componente).
               OJO: GaussianMixture.sample devuelve las muestras ORDENADAS por componente → barajalas
               (rng.permutation) antes de repartirlas, si no cada fila quedaría sesgada a un modo.
            3) Reshape a (N, K, PRED, 2): samples.reshape(N, K, config.PRED, 2).
            4) `assert_pred_shape(out, N, K)` y return.
            ⚠ Como el GMM es marginal, las K muestras de cada fila salen de la MISMA densidad global;
              no dependen de `c`. Eso es lo que la MDN viene a arreglar.

        HERRAMIENTAS
            self.gmm.sample(n) ; np.random.default_rng(seed).permutation ; reshape ;
            base.assert_pred_shape.
        """
        assert self.gmm is not None, "llamá a fit(...) antes de predict(...)"
        N = c.shape[0]
        samples, _ = self.gmm.sample(N * K)        # (N*K, 40); sklearn las devuelve ORDENADAS por componente
        # barajar antes de repartir: si no, cada fila quedaría sesgada a un único modo
        samples = samples[np.random.default_rng(self.seed).permutation(N * K)]
        out = samples.reshape(N, K, config.PRED, 2)   # (N, K, 20, 2)  — reshape DEVUELVE, hay que asignar
        assert_pred_shape(out, N, K)
        return out
        

"""
rf_trajectory.py — Random Forest multi-salida sobre FEATURES agregadas (Baseline 2.5)
=====================================================================================

QUÉ ES: el quinto y último baseline determinístico de la consigna (inciso 2.5),
el "ensemble que reúsa el TP2". Un Random Forest de regresión multi-salida
(scikit-learn) que NO ve el contexto crudo `c[26]` paso-a-paso, sino un puñado de
FEATURES AGREGADAS del pasado (rapidez, curvatura, heading-rate, tipo...) y predice
de un saque los 40 números del futuro (PRED*2). Cierra la "escala de complejidad":
es el modelo MÁS flexible de los cinco (árboles no-lineales, sin supuesto físico ni
de linealidad), y sin embargo —y ése es el punto pedagógico— SIGUE colapsando los
modos: su predicción es un PROMEDIO sobre las hojas, así que en una bifurcación de
la rotonda dispara por el medio (mode-averaging), igual que el MLP-MSE. La pregunta
de la sección ("¿bate al MLP-MSE?") se contesta acá: suele empatar o ganar por poco
en minADE/FDE gracias a su no-linealidad, pero NO escapa al colapso → motiva el CVAE.

POR QUÉ FEATURES AGREGADAS (y no `c` crudo): un RF parte el espacio con umbrales
sobre features individuales; darle las 20 posiciones aplanadas lo haría depender de
coordenadas casi colineales (la trayectoria observada) y armaría árboles enormes y
ruidosos. Resumir el pasado en pocas magnitudes físicas e interpretables (cuán rápido
va, cuánto está girando, qué tan curva venía la traza, qué tipo de vehículo es) le da
al árbol cortes con sentido y reúsa el know-how del TP2 (Random Forest + feature
engineering). Es una decisión de diseño, no del contrato: `c` sigue siendo (N,26).

CONTRATO (heredado de TrajectoryModel, base.py):
    predict(c, K) -> np.ndarray (N, K, PRED, 2)   en MARCO-AGENTE
    fit(c, y) -> self        (acá SÍ entrena; los físicos CV/CYRA no)
Al ser DETERMINISTA, devuelve K copias idénticas de su único futuro (helper tile_to_k).
La des-normalización al mundo (geometry.to_world) la hace quien evalúa, NO el modelo.

DEPENDENCIAS: numpy (nivel módulo) ; scikit-learn (import PEREZOSO, dentro de los
métodos) ; config.py ; base.py (TrajectoryModel, tile_to_k).
"""

import numpy as np

from src import config
from src.modelos.base import TrajectoryModel, tile_to_k
from sklearn.ensemble import RandomForestRegressor


class RFMultiOutput(TrajectoryModel):
    """Random Forest multi-salida sobre features agregadas del pasado (inciso 2.5).

    El más flexible de los baselines deterministas y, aun así, colapsa los modos:
    su salida es el promedio de las hojas → en una bifurcación apunta al medio.
    Se compara de frente contra MLPRegressorMSE (¿la no-linealidad de los árboles
    le gana al MLP, o empatan?). Ambos comparten el destino: unimodales.

    ATRIBUTOS (se materializan en __init__ / fit)
        self.rf       : sklearn.ensemble.RandomForestRegressor | None
                        — el modelo entrenado (None hasta fit). Multi-output nativo:
                        un RandomForestRegressor de sklearn acepta y de forma (N, 40)
                        y predice (N, 40) sin envolverlo en MultiOutputRegressor.
        self.n_estimators, self.max_depth, ... : hiperparámetros (guardados para
                        reconstruir el RF en fit y para el reporte/ablación).
        self._n_features : int | None — F, nº de features que produce _features
                        (se fija en el primer fit; sirve de assert en predict).
    """

    def __init__(self, n_estimators=300, max_depth=None, min_samples_leaf=5,
                 random_state=config.SEED, n_jobs=-1):
        """Guarda los hiperparámetros del bosque (NO crea el RF todavía — eso va en fit).

        RECIBE
            n_estimators     : int   — nº de árboles del bosque (300 razonable; ↑ = más
                                        estable y lento; más allá de ~500 rinde poco).
            max_depth        : int | None — profundidad máxima (None = crecer hasta hojas
                                        puras; conviene acotar para no sobreajustar el ruido).
            min_samples_leaf : int   — mínimo de muestras por hoja (5 suaviza el promedio
                                        de cada hoja → menos overfitting, futuros menos ruidosos).
            random_state     : int   — semilla del bosque (config.SEED → reproducible).
            n_jobs           : int   — núcleos para entrenar en paralelo (-1 = todos).
        DEVUELVE
            None (constructor).

        LÓGICA (pseudocódigo paso a paso)
            1) Llamar al __init__ del padre (super().__init__()) por si TrajectoryModel
               inicializa estado común.
            2) Guardar CADA argumento como atributo (self.n_estimators = n_estimators, ...).
               NO instanciar sklearn acá: el import es perezoso y vive en fit (así el
               paquete se importa sin sklearn instalado).
            3) Inicializar self.rf = None y self._n_features = None (aún sin entrenar).

        HERRAMIENTAS
            super().__init__() ; asignaciones simples. (Sin imports de sklearn acá.)
        """
        super().__init__()
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.rf = None
        self._n_features = None

    # -------------------------------------------------------------------------
    # FEATURE ENGINEERING (el corazón del baseline — reúsa el TP2)
    # -------------------------------------------------------------------------
    def _features(self, c):
        """Resume el contexto crudo `c[26]` en F features AGREGADAS e interpretables.

        Es el helper que distingue a este baseline: el RF NO recibe las 20 posiciones
        aplanadas, sino magnitudes físicas del pasado. Mismo `c` del contrato (Opción A),
        leído según el LAYOUT congelado en data.build_context:
            c = [ obs_agente aplanado (20) | vel_agente vx,vy (2) | yaw_rate (1) | one-hot tipo (3) ]
        Recordatorios del marco-agente: obs = c[:, :20].reshape(N, 10, 2); la ÚLTIMA
        posición observada (el "ahora", t=obs_end) es (0,0); la anterior es obs[:, -2].
        vel_agente = c[:, 20:22] (m/s, vx>0 = hacia adelante); yaw_rate = c[:, 22] (grados/s);
        one-hot tipo = c[:, 23:26] (car, truck, van, en config.CLASS_ORDER).

        RECIBE
            c : np.ndarray (N, 26)  — contexto causal por ventana (marco-agente).
        DEVUELVE
            X : np.ndarray (N, F)   — matriz de features para el RF. F queda fijado por
                las features que se listan abajo (cuéntalas al implementar y guárdalo en
                self._n_features). Sin NaN ni inf (ojo con divisiones por ~0).

        LÓGICA (pseudocódigo paso a paso — armar cada bloque y concatenar al final)
            1) Desempaquetar c con el layout congelado:
                 obs   = c[:, :20].reshape(-1, config.OBS, 2)   # (N, 10, 2)
                 vel   = c[:, 20:22]                            # (N, 2)
                 yawr  = c[:, 22]                               # (N,)
                 tipo  = c[:, 23:26]                            # (N, 3) one-hot
            2) RAPIDEZ FINAL (escalar, m/s): módulo de vel → speed = np.linalg.norm(vel, axis=1).
               Es la magnitud de la velocidad del "ahora"; el RF la usa para escalar cuánto avanza.
            3) HEADING-RATE: ya viene casi servido en yawr (grados/s en t=obs_end). Pasarlo tal cual
               como feature (renombrar a heading_rate). Capta cuánto está girando AHORA (signo = sentido).
            4) CURVATURA MEDIA de la traza observada (escalar): cuán "doblada" venía la trayectoria
               en promedio durante los 10 pasos. Pseudocódigo:
                 a) d1 = np.diff(obs, axis=1)            # (N, 9, 2) vectores de paso (velocidad discreta)
                 b) d2 = np.diff(d1,  axis=1)            # (N, 8, 2) cambios de dirección (aceleración discreta)
                 c) curvatura puntual ≈ |d1 × d2| / (|d1|^3 + eps), usando el producto cruz 2D escalar
                    cross = d1x*d2y - d1y*d2x (alineá d1[:, :-1] con d2 para que las formas casen);
                    sumar un eps chico (p.ej. 1e-6) al denominador para no dividir por cero en tramos quietos.
                 d) curv_mean = media (o mediana, más robusta a outliers) sobre el eje temporal → (N,).
               Recta ⇒ curvatura ≈ 0; giro cerrado ⇒ alta. Es la señal "venía doblando" del pasado.
            5) (OPCIONAL, mismo espíritu) DESPLAZAMIENTO NETO observado: net = np.linalg.norm(obs[:, -1] - obs[:, 0], axis=1)
               y/o LARGO DE ARCO: arc = np.sum(np.linalg.norm(d1, axis=2), axis=1). El cociente net/arc ∈ [0,1]
               distingue "venía derecho" (≈1) de "venía curvando/zigzag" (<1). Útil pero no imprescindible.
            6) TIPO (one-hot): pasar tipo (N,3) tal cual; ya está listo para árboles (cortes binarios por columna).
            7) DIMS si estuvieran: en la Opción A NO viajan width/length en c (van como variante B / ablación).
               Por ahora NO inventarlas; dejar el comentario "# width,length: solo si se activa variante B"
               para que si el contrato las agrega, se sumen acá sin romper nada.
            8) Apilar TODO en columnas con np.column_stack([...]) en un orden FIJO, p.ej.:
                 [ speed (1) | heading_rate (1) | curv_mean (1) | net (1) | arc (1) | net/arc (1) | tipo (3) ]
               El orden debe ser SIEMPRE el mismo entre fit y predict (los árboles indexan por columna).
            9) Defender la salida: reemplazar NaN/inf por 0 (np.nan_to_num) y devolver X (N, F).

        HERRAMIENTAS
            reshape ; slicing por el layout ; np.diff ; np.linalg.norm(..., axis=...) ;
            producto cruz 2D escalar (d1x*d2y - d1y*d2x) ; np.column_stack ; np.nan_to_num ;
            un eps (1e-6) para los denominadores.

        NOTA
            CAUSAL por construcción: todo sale de `c` (solo el pasado) → ninguna feature
            mira el futuro. Estas features son interpretables → buenas para la discusión
            de la importancia de variables del RF (feature_importances_) en el informe.
        """
        obs   = c[:, :20].reshape(-1, config.OBS, 2)
        vel   = c[:, 20:22]
        yawr  = c[:, 22]
        tipo  = c[:, 23:26]
        # width,length: solo si se activa variante B

        speed = np.linalg.norm(vel, axis=1)
        heading_rate = yawr
        d1 = np.diff(obs, axis=1)
        d2 = np.diff(d1,  axis=1)
        v = d1[:, :-1, :]
        cross = (
                    v[:, :, 0] * d2[:, :, 1]
                    - v[:, :, 1] * d2[:, :, 0]
                )
        eps = 1e-6
        norm = np.linalg.norm(v, axis=2)
        curvatura = np.abs(cross) / (norm**3 + eps)
        curv_mean = curvatura.mean(axis=1)

        net = np.linalg.norm(obs[:, -1] - obs[:, 0], axis=1)
        arc = np.sum(np.linalg.norm(d1, axis=2), axis=1)
        ratio = net / (arc + eps)

        X = np.column_stack([speed, heading_rate, curv_mean, net, arc, ratio, tipo])
        X = np.nan_to_num(X)
        return X
    # -------------------------------------------------------------------------
    # ENTRENAMIENTO
    # -------------------------------------------------------------------------
    def fit(self, c, y, c_val=None, y_val=None):
        """Entrena el Random Forest multi-salida sobre las features agregadas.

        RECIBE
            c : np.ndarray (N, 26)  — contexto causal de las ventanas de TRAIN.
            y : np.ndarray (N, 40)  — futuro aplanado (TARGET) en marco-agente,
                                      = fut(N,20,2).reshape(N,40). MISMO marco que predict devuelve.
            c_val, y_val : se ACEPTAN por uniformidad de la interfaz pero se IGNORAN: el RF
                           no hace early stopping (construye todos los árboles de una sola vez).
        DEVUELVE
            self  — para encadenar (modelo.fit(c, y).predict(c_test)).

        LÓGICA (pseudocódigo paso a paso)
            1) Import PEREZOSO: from sklearn.ensemble import RandomForestRegressor
               (dentro del método, NO a nivel de módulo — sklearn puede no estar instalado al importar).
            2) X = self._features(c)                 # (N, F) — las features agregadas.
            3) Guardar self._n_features = X.shape[1] (para el assert de forma en predict).
            4) Instanciar el bosque con los hiperparámetros guardados en __init__:
                 self.rf = RandomForestRegressor(
                     n_estimators=self.n_estimators, max_depth=self.max_depth,
                     min_samples_leaf=self.min_samples_leaf,
                     random_state=self.random_state, n_jobs=self.n_jobs)
               (RandomForestRegressor es MULTI-OUTPUT nativo: acepta y de (N,40) y predice (N,40);
                NO hace falta envolverlo en MultiOutputRegressor ni entrenar 40 modelos sueltos.)
            5) self.rf.fit(X, y)                      # un solo .fit con la y de (N, 40).
            6) return self.

        HERRAMIENTAS
            import perezoso de sklearn.ensemble.RandomForestRegressor ; self._features ; .fit.

        NOTA
            Reproducibilidad: random_state=config.SEED. El RF NO necesita escalar las
            features (es invariante a escalas monótonas), a diferencia del MLP → otra
            ventaja de reúso del TP2. y va en marco-agente igual que las predicciones.
        """
        X = self._features(c)
        self._n_features = X.shape[1]
        self.rf = RandomForestRegressor(
                     n_estimators=self.n_estimators, max_depth=self.max_depth,
                     min_samples_leaf=self.min_samples_leaf,
                     random_state=self.random_state, n_jobs=self.n_jobs)
        self.rf.fit(X, y)
        return self

    # -------------------------------------------------------------------------
    # PREDICCIÓN  (contrato congelado: (N, K, PRED, 2) en marco-agente)
    # -------------------------------------------------------------------------
    def predict(self, c, K=config.K):
        """Predice el futuro y lo devuelve como K copias idénticas (determinista).

        RECIBE
            c : np.ndarray (N, 26)  — contexto causal de las ventanas a predecir.
            K : int                 — nº de muestras por predicción (config.K=20). Como el RF
                                      es DETERMINISTA, las K salen idénticas (un único futuro).
        DEVUELVE
            np.ndarray (N, K, PRED, 2)  — futuros en MARCO-AGENTE. PRED=config.PRED=20.

        LÓGICA (pseudocódigo paso a paso)
            1) assert self.rf is not None, "llamar fit(c, y) antes de predict"  (modelo entrenado).
            2) X = self._features(c)                 # (N, F) — mismas features que en fit.
               (opcional) assert X.shape[1] == self._n_features  → caza un cambio de _features entre fit/predict.
            3) y_hat = self.rf.predict(X)            # (N, 40) — el futuro aplanado, el promedio del bosque.
            4) Reconstruir la forma de trayectoria:
                 traj = y_hat.reshape(-1, config.PRED, 2)   # (N, 20, 2) — el ÚNICO futuro por ventana.
            5) Replicar a K modos idénticos con el helper de base:
                 return tile_to_k(traj, K)            # (N, K, 20, 2) — K copias de traj.
               (tile_to_k inserta el eje K y repite; es el mismo helper que usan CV/CYRA/MLP. NO armar
                el broadcast a mano para mantener una sola fuente de verdad de la forma del contrato.)

        HERRAMIENTAS
            self._features ; self.rf.predict ; reshape(-1, config.PRED, 2) ; tile_to_k.

        NOTA (la moraleja de la escala)
            Las K copias son IDÉNTICAS: minADE_K = ADE (la dispersión entre modos es 0) y la
            intent-accuracy ≈ 1/n_salidas → cobertura de modos ≈ 0. Por flexible que sea el RF,
            promedia las hojas y en una bifurcación apunta al medio: NO captura la multimodalidad.
            Ése es justo el límite que el CVAE viene a romper (futuros DISTINTOS por muestra).
        """
        assert self.rf is not None
        X = self._features(c) 
        assert X.shape[1] == self._n_features
        y_hat = self.rf.predict(X)
        traj = y_hat.reshape(-1, config.PRED, 2)
        return tile_to_k(traj, K)
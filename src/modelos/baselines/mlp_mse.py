"""
mlp_mse.py — MLP regresor con pérdida MSE (Baseline Determinístico)
===================================================================

INCISO 2.3 de la consigna (Baselines Determinísticos) — el modelo BISAGRA.

Un perceptrón multicapa (MLP) que toma el contexto c[26] y regresa DIRECTAMENTE
el futuro aplanado y[40] minimizando el error cuadrático medio (MSE). Es el
PRIMER modelo entrenado de la escala y la BISAGRA de toda la narrativa: si
varias maniobras futuras son plausibles (p.ej. en una ventana donde el auto
puede seguir en la rotonda O tomar una salida), el MSE empuja la predicción
hacia el PROMEDIO CONDICIONAL E[y|c] de esos futuros. Ese promedio cae "en el
medio" de las dos ramas y, en una rotonda, suele atravesar la isla central: una
trayectoria que NINGÚN auto real haría. Eso es el mode-averaging, y es
exactamente lo que motiva pasar a un modelo generativo (CVAE). Por eso este
archivo deja previsto, además del contrato, un gancho de inspección cualitativa
para graficar esas predicciones "que apuntan al centro" sobre ventanas con
bifurcación.

CONTRATO (heredado de TrajectoryModel en base.py):
    fit(self, c, y) -> self        — acá SÍ entrena (es un regresor).
    predict(self, c, K) -> np.ndarray (N, K, PRED, 2)   en MARCO-AGENTE.
      · al ser determinista, devuelve K copias IDÉNTICAS de su único futuro
        (vía base.tile_to_k); la "diversidad" de las K muestras es nula a
        propósito: es lo que hace que minADE_K NO mejore con K y delate el
        colapso de modos.

ARQUITECTURA (fija): [D_C=26 -> HIDDEN=128 -> HIDDEN=128 -> D_Y=40], ReLU entre
capas, Dropout(0.1) tras cada ReLU, salida LINEAL (sin activación; y vive en R).

IMPORTS: numpy y torch (+ torch.nn, torch.nn.functional, DataLoader/TensorDataset)
a nivel de módulo, junto con trainer/EarlyStopping. torch ya es dependencia real de
este archivo (estamos en la fase de modelos), así que importar el paquete src.modelos
ahora requiere torch instalado. El loop de entrenamiento se reúsa de trainer.train_torch.

DEPENDENCIAS: numpy, torch ; config.py ; base.py (TrajectoryModel, tile_to_k) ;
trainer.py (train_torch, EarlyStopping).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from src import config, trainer
from src.trainer import EarlyStopping
from src.modelos.base import TrajectoryModel, tile_to_k


class MLPRegressorMSE(TrajectoryModel):
    """MLP que regresa el futuro aplanado y[40] minimizando MSE (mode-averaging).

    EL MODELO BISAGRA de la escala. Un MLP no tiene forma de "elegir" una rama:
    al minimizar MSE aprende el PROMEDIO de los futuros compatibles con cada c.
    En ventanas unimodales (un único futuro plausible) anda bien; en ventanas
    MULTIMODALES (una bifurcación: seguir vs salir) el promedio cae entre las
    dos ramas y dibuja una trayectoria físicamente imposible (cruza la isla
    central de la rotonda). Esa falla SISTEMÁTICA —no es ruido, es el óptimo del
    MSE— es la que justifica todo lo que viene después (Laplace, RF y, sobre
    todo, el CVAE). Guardamos el modelo entrenado en self.net y, opcionalmente,
    las stats de normalización en self.norm_stats si fit las recibiera.

    ATRIBUTOS (se setean en fit; antes valen None)
        self.net         : torch.nn.Module  — el MLP entrenado.
        self.history     : dict             — historial de train/val loss (de train_torch).
        self.norm_stats  : dict | None      — stats de normalización si aplica (passthrough).
        self.device      : str              — "cuda" si hay GPU, si no "cpu".

    INSPECCIÓN CUALITATIVA (la narrativa, no es parte del contrato)
        plot_multimodal_failures(...) deja previsto el gancho para superponer las
        predicciones de este modelo sobre ventanas con bifurcación y MOSTRAR el
        mode-averaging "apuntando al centro". Lo usa un notebook con plots.py.
    """

    def __init__(self, hidden=config.HIDDEN, dropout=0.1, seed=config.SEED):
        """Guarda hiperparámetros y deja los pesos SIN construir (se arman en fit).

        RECIBE
            hidden  : int    — ancho de las dos capas ocultas (config.HIDDEN=128).
            dropout : float  — prob. de Dropout tras cada ReLU (0.1).
            seed    : int    — semilla para reproducibilidad (config.SEED).
        DEVUELVE
            None (constructor).

        LÓGICA (numerado)
            1) Llamar a super().__init__() (inicializa lo que TrajectoryModel necesite).
            2) Guardar self.hidden, self.dropout, self.seed.
            3) Inicializar a None los atributos que se llenan en fit:
               self.net, self.history, self.norm_stats.
            4) Resolver self.device PEREZOSAMENTE NO acá (no importar torch en
               __init__); dejar self.device = None y resolverlo en fit/predict.
            5) NO construir la red todavía: la arquitectura se arma en _build_net
               (necesita torch, que es import perezoso).

        HERRAMIENTAS
            super().__init__() ; asignaciones simples.
        """
        super().__init__()
        self.hidden = hidden
        self.dropout = dropout
        self.seed = seed
        # se completan en fit (antes valen None); el device se resuelve en fit/predict
        self.net = None
        self.history = None
        self.norm_stats = None
        self.device = None


    # -------------------------------------------------------------------------
    # Construcción de la red (helper interno; torch perezoso)
    # -------------------------------------------------------------------------
    def _build_net(self):
        """Construye el MLP [26 -> 128 -> 128 -> 40] con ReLU + Dropout (torch perezoso).

        RECIBE
            self (usa self.hidden, self.dropout).
        DEVUELVE
            torch.nn.Module — el MLP sin entrenar, ya en self.device.

        LÓGICA (numerado)
            1) `import torch` y `import torch.nn as nn` DENTRO del método.
            2) Fijar la semilla de torch para reproducibilidad de la init:
               torch.manual_seed(self.seed).
            3) Armar la red con nn.Sequential, en este orden EXACTO:
                 nn.Linear(config.D_C, self.hidden)       # 26 -> 128
                 nn.ReLU()
                 nn.Dropout(self.dropout)                 # 0.1
                 nn.Linear(self.hidden, self.hidden)      # 128 -> 128
                 nn.ReLU()
                 nn.Dropout(self.dropout)
                 nn.Linear(self.hidden, config.D_Y)       # 128 -> 40  (salida LINEAL)
               OJO: NO poner activación ni Dropout después de la última Linear
               (y vive en R^40; queremos la regresión cruda).
            4) Mover la red a self.device (net.to(self.device)).
            5) Devolver la red.

        HERRAMIENTAS
            torch.nn.Sequential, nn.Linear, nn.ReLU, nn.Dropout, torch.manual_seed,
            Module.to(device).
        """
        torch.manual_seed(self.seed)
        net = nn.Sequential(
            nn.Linear(config.D_C, self.hidden),    # 26 -> 128
            nn.ReLU(),
            nn.Dropout(self.dropout),              # 0.1
            nn.Linear(self.hidden, self.hidden),   # 128 -> 128
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden, config.D_Y),    # 128 -> 40 (salida LINEAL, sin activación)
        )
        return net.to(self.device)


        

    # -------------------------------------------------------------------------
    # Pérdida  (hook sobreescribible: MLPRegressorLaplace cambia SOLO esto)
    # -------------------------------------------------------------------------
    def _loss(self, y_hat, y_true):
        """Pérdida de entrenamiento: MSE (error cuadrático medio).  (HOOK)

        Este método es el ÚNICO lugar donde vive la pérdida, a propósito: las
        subclases (MLPRegressorLaplace, inciso 2.4) cambian SOLO esto y heredan
        fit/predict sin tocar nada. `fit` arma su loss delegando acá, vía
        `loss_fn = lambda y_hat, y: self._loss(y_hat, y)` (polimorfismo).

        RECIBE
            y_hat  : torch.Tensor (B, D_Y=40)  — salida de la red para el batch.
            y_true : torch.Tensor (B, D_Y=40)  — target del batch.
        DEVUELVE
            torch.Tensor escalar  — la pérdida del batch, lista para `.backward()`.

        LÓGICA
            1) `import torch` DENTRO del método (perezoso).
            2) MSE: mean((y_hat - y_true) ** 2) sobre TODO el tensor (batch y las 40
               coords), equivalente a torch.nn.functional.mse_loss(y_hat, y_true).
               (Variante coherente con el ELBO: losses.nll_gaussian con sigma fija,
               que es el MSE escalado por 1/(2σ²). Elegir UNA y conservar la reducción:
               la subclase Laplace debe usar la MISMA reducción cambiando solo (·)² por |·|.)

        HERRAMIENTAS
            import torch (perezoso) ; (y_hat - y_true) ** 2 + .mean()  o
            torch.nn.functional.mse_loss.
        """
        return F.mse_loss(y_hat, y_true)



    # -------------------------------------------------------------------------
    # Entrenamiento  (acá SÍ entrena: es un regresor)
    # -------------------------------------------------------------------------
    def fit(self, c, y, c_val=None, y_val=None):
        """Entrena el MLP por MSE con Adam y early stopping (reúsa trainer.train_torch).

        RECIBE
            c : np.ndarray (N, 26)  — contexto causal de TRAIN en marco-agente (ver layout
                                      Opción A en data.py: pos|vel|yaw_rate|one-hot).
            y : np.ndarray (N, 40)  — futuro aplanado de TRAIN (= fut.reshape(N,40)),
                                      el TARGET de la regresión.
            c_val : np.ndarray (M, 26)  — contexto de VALIDACIÓN para el early stopping.
            y_val : np.ndarray (M, 40)  — futuro de validación.
                    Es la GRABACIÓN apartada del fold (held-out POR GRABACIÓN → SIN FUGA:
                    no comparte ninguna trayectoria con el train). Lo pasa el harness; si
                    llegara None, ver el paso 4.
        DEVUELVE
            self — con self.net entrenado y self.history poblado (estilo sklearn, para
                   encadenar: modelo.fit(c, y, c_val, y_val).predict(c_test)).

        LÓGICA (numerado)
            1) `import torch` y `from torch.utils.data import TensorDataset, DataLoader`
               DENTRO del método.
            2) Resolver el device si está en None:
               if c_val is None:                       # contrato base.py: la val es opcional (uso suelto,
            c_val, y_val = c, y                 # fuera del harness); el harness SIEMPRE pasa el val del fold
        self.device = "cuda" if torch.cuda.is_available() else "cpu".
            3) Construir la red: self.net = self._build_net().
            4) VALIDACIÓN para el early stopping SIN FUGA: usar directamente (c_val, y_val)
               que llegan por argumento. Son la grabación apartada del fold, held-out POR
               GRABACIÓN, así que no comparten ninguna trayectoria con el train → fuga CERO.
               NO armar un hold-out random interno del train (mezclaría ventanas solapadas
               del mismo track → fuga, aunque sea chica). Si c_val fuese None (uso suelto,
               fuera del harness), lo leakage-free es entrenar épocas fijas SIN early
               stopping; nunca inventar un val random a partir del train.
            5) Pasar c, y, c_val, y_val a tensores float32 (torch.as_tensor) y moverlos al device.
            6) Armar TensorDataset(c, y) [TRAIN completo] y TensorDataset(c_val, y_val)
               [VAL del fold], y de ahí DataLoader con batch_size=config.BATCH,
               shuffle=True para el train, shuffle=False para el val.
            7) Definir la loss DELEGANDO en el hook self._loss (así
               MLPRegressorLaplace solo reescribe ese método y reúsa este fit):
                 loss_fn = lambda y_hat, y: self._loss(y_hat, y)
               (self._loss implementa el MSE; ver el método _loss de arriba.)
            8) Entrenar reusando el loop genérico:
                 from src import trainer
                 from src.trainer import EarlyStopping   # si existe
                 self.history = trainer.train_torch(
                     self.net, train_loader, val_loader, loss_fn,
                     epochs=<un nº razonable, p.ej. 100>, lr=config.LR,
                     early_stopping=EarlyStopping(patience=10, min_delta=0.0),
                     seed=self.seed)
               (firma exacta: ver el contrato en trainer.py; ajustar nombres de kwargs).
            9) Poner self.net en modo eval para que predict no use Dropout:
               self.net.eval().
           10) (passthrough) Si en el futuro fit recibiera norm_stats, guardarlas
               en self.norm_stats; por ahora dejar None.
           11) return self.

        NOTA (anti-leakage / reproducibilidad)
            El val es la grabación apartada del fold (separada POR GRABACIÓN por el harness),
            así que train / val / test no comparten ninguna trayectoria: fuga CERO en todo
            el pipeline. Las stats de normalización (si las hubiera) se calculan SOLO con el
            train y se congelan. La semilla self.seed gobierna init de pesos y shuffle del
            DataLoader (vía trainer.set_global_seed).

        HERRAMIENTAS
            torch, TensorDataset, DataLoader, self._loss (hook),
            src.trainer.train_torch + EarlyStopping.
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = self._build_net()

        # 5) tensores float32 en el device: train (c, y) y val LIMPIO del fold (c_val, y_val)
        c_t    = torch.as_tensor(c,     dtype=torch.float32, device=self.device)
        y_t    = torch.as_tensor(y,     dtype=torch.float32, device=self.device)
        cval_t = torch.as_tensor(c_val, dtype=torch.float32, device=self.device)
        yval_t = torch.as_tensor(y_val, dtype=torch.float32, device=self.device)

        # 6) TensorBatcher (GPU, sin overhead de DataLoader): shuffle solo en el train
        from src.trainer import TensorBatcher
        train_loader = TensorBatcher(c_t, y_t,       batch_size=config.BATCH, shuffle=True,  seed=self.seed)
        val_loader   = TensorBatcher(cval_t, yval_t, batch_size=config.BATCH, shuffle=False, seed=self.seed)

        # 7) la loss delega en el hook self._loss (Laplace solo reescribe ese hook -> hereda este fit)
        loss_fn = lambda y_hat, y_true: self._loss(y_hat, y_true)

        # 8) entrenar con el loop genérico compartido (Adam + early stopping sobre el val del fold)
        self.history = trainer.train_torch(
            self.net, train_loader, val_loader, loss_fn,
            epochs=200, lr=config.LR,
            early_stopping=EarlyStopping(patience=10, min_delta=0.0),
            seed=self.seed,
        )

        # 9) modo eval (apaga Dropout para que predict sea determinista)
        self.net.eval()
        # 10) sin stats de normalización por ahora (passthrough; ver NOTA)
        self.norm_stats = None
        # 11) estilo sklearn: devolver self para encadenar fit(...).predict(...)
        return self


    # -------------------------------------------------------------------------
    # Predicción  (forward -> reshape -> K copias idénticas; determinista)
    # -------------------------------------------------------------------------
    def predict(self, c, K=config.K):
        """Forward del MLP y empaquetado al contrato (N, K, PRED, 2), en marco-agente.

        RECIBE
            c : np.ndarray (N, 26)  — contexto causal (mismo layout que en fit).
            K : int                 — nº de muestras por ventana (config.K=20). Al
                                      ser DETERMINISTA, las K salen idénticas.
        DEVUELVE
            np.ndarray (N, K, PRED, 2)  — la predicción en MARCO-AGENTE. La
            des-normalización a mundo (geometry.to_world) la hace QUIEN EVALÚA,
            no el modelo.

        LÓGICA (numerado)
            1) `import torch` DENTRO del método.
            2) Verificar que self.net no sea None (si lo es, error claro: "llamá a
               fit() antes de predict()"). Asegurar self.net.eval() (sin Dropout).
            3) Pasar c a tensor float32 en self.device:
               c_t = torch.as_tensor(c, dtype=torch.float32, device=self.device).
            4) Forward SIN gradientes: con `with torch.no_grad():`
                 y_hat = self.net(c_t)           # (N, 40)
            5) Volver a numpy en CPU: y_hat = y_hat.cpu().numpy()   # (N, 40).
            6) Reshape al futuro 2D: fut = y_hat.reshape(N, config.PRED, 2)  # (N, 20, 2).
               (recordar D_Y == PRED*2; el reshape respeta el orden [t0x,t0y,t1x,...]).
            7) Replicar a K copias IDÉNTICAS con el helper del contrato:
                 out = tile_to_k(fut, K)         # (N, K, PRED, 2)
               (tile_to_k inserta el eje K y repite; no agrega ruido: es lo que
               hace que minADE_K no mejore con K -> evidencia del mode-averaging).
            8) Devolver out, en marco-agente, sin tocar (NO llamar a to_world acá).

        HERRAMIENTAS
            torch.as_tensor, torch.no_grad, Module.eval, Tensor.cpu().numpy(),
            np.ndarray.reshape, base.tile_to_k.
        """
        assert self.net is not None, "llamá a fit(...) antes de predict(...)"
        self.net.eval()
        c_t = torch.as_tensor(c, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            y_hat = self.net(c_t).cpu().numpy()          # (N, 40)
        fut = y_hat.reshape(-1, config.PRED, 2)          # (N, PRED, 2)
        return tile_to_k(fut, K)                         # (N, K, PRED, 2) — K copias idénticas

    # -------------------------------------------------------------------------
    # Inspección cualitativa del mode-averaging  (NARRATIVA, no es contrato)
    # -------------------------------------------------------------------------
    def plot_multimodal_failures(self, c, fut, frames=None, idx=None, ax=None):
        """Grafica las predicciones del MLP sobre ventanas con bifurcación (el "apunta al centro").

        Gancho de la NARRATIVA: ilustra visualmente el mode-averaging que motiva
        el CVAE. NO entra en el contrato ni en las métricas; lo invoca un notebook
        para una figura del informe. Se apoya en src/plots.py para el dibujo.

        RECIBE
            c      : np.ndarray (N, 26)   — contexto de las ventanas a inspeccionar.
            fut    : np.ndarray (N,20,2)  — futuro REAL (ground-truth) en marco-agente,
                                            para superponer la rama que el auto sí tomó.
            frames : lista/array de (origin (2,), theta) | None — si se pasa, se puede
                     des-normalizar con geometry.to_world para graficar en MUNDO (sobre
                     el fondo de la rotonda); si None, se grafica en marco-agente.
            idx    : array de índices | None — qué ventanas mostrar; si None, elegir
                     candidatas MULTIMODALES (ver paso 2).
            ax     : matplotlib Axes | None  — eje donde dibujar; si None, crear uno.
        DEVUELVE
            ax (o lista de ax) de matplotlib, para componer la figura.

        LÓGICA (numerado)
            1) Obtener la predicción del modelo: pred = self.predict(c)[:, 0]  # (N,20,2)
               (con K copias iguales, basta la copia 0).
            2) Si idx is None, SELECCIONAR ventanas candidatas a multimodalidad. Heurística
               barata (sin etiquetas del futuro en c): marcar como "sospechosa" la ventana
               cuya predicción se ACERQUE al centro de la rotonda / se DESVÍE fuerte del
               futuro real (p.ej. error final grande, ||pred[-1]-fut[-1]|| alto), que es la
               firma del promedio entre dos ramas. Quedarse con las top-M.
            3) (opcional) Si frames is not None, des-normalizar pred y fut a MUNDO con
               geometry.to_world(traj, origin, theta) para cada ventana elegida.
            4) Para cada ventana elegida, dibujar con plots.py (o matplotlib):
                 - la observación (las 10 pos de c[:, :20].reshape(-1,2)),
                 - el futuro REAL fut (la rama que el auto tomó),
                 - la PREDICCIÓN del MLP (que debería caer "en el medio", apuntando
                   al centro/cruzando la isla).
               Anotar el título con un identificador de la ventana (de meta, si llega).
            5) Devolver el/los Axes.

        NOTA
            Esta función es OPCIONAL para el contrato; se puede dejar como
            `raise NotImplementedError` hasta la fase de figuras del informe. La
            dejamos firmada para que la dupla sepa dónde va el plot del mode-averaging.

        HERRAMIENTAS
            self.predict, np.linalg.norm (selección de candidatas), geometry.to_world
            (des-normalización opcional), src/plots.py + matplotlib.
        """
        from src import plots
        if idx is not None:                                   # la selección multimodal la hace el caller (k-NN)
            c, fut = c[idx], fut[idx]
        pred = self.predict(c)[:, 0]                          # (M, PRED, 2)  (K copias iguales -> copia 0)
        obs = c[:, :config.OBS * 2].reshape(-1, config.OBS, 2)
        return plots.plot_mlp_mode_averaging(obs, fut, pred, ax=ax)

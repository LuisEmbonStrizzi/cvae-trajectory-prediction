"""
mdn.py — Mixture Density Network (Punto 3 · aproximación progresiva 2/4)
=======================================================================

SEGUNDO paso. Una red que mapea el contexto `c[26]` a los PARÁMETROS de una
mezcla de M gaussianas sobre el futuro `y[40]`: pesos π(c), medias μ(c) y escalas
σ(c). Es decir, aprende `p(y|c)` como mezcla CONDICIONAL.

QUÉ APORTA Y QUÉ LE FALTA (el eje de la progresión)
    (+) Es CONDICIONAL: a diferencia del GMM marginal, la mezcla cambia con `c`
        (en una recta colapsa a 1 modo; en una bifurcación reparte π entre 2). Une
        las dos virtudes que faltaban: multimodalidad + condicionalidad.
    (−) Modos DISCRETOS y fijos (M elegido a mano): si una ventana tiene 3 salidas
        y M=2, no las cubre; y M grande desperdicia componentes. Además su
        entrenamiento es NOTORIAMENTE inestable (colapso de modos, σ→0 que dispara
        la NLL, "mode collapse"). Eso motiva el salto a un LATENTE CONTINUO
        (autoencoder con ruido → CVAE), que no fija un nº de modos.

CONTRATO (heredado de TrajectoryModel en ../base.py):
    fit(self, c, y, c_val=None, y_val=None) -> self   — entrena por NLL de mezcla (early stopping con el val del fold).
    predict(self, c, K) -> np.ndarray (N, K, PRED=20, 2)  — muestrea K futuros de la mezcla p(y|c).

LA PÉRDIDA: NLL de mezcla, en `losses.mdn_nll(y, pi, mu, sigma)` (hay que implementarla;
está listada como STRETCH en losses.py). Usa log-sum-exp para estabilidad numérica.

DEPENDENCIAS: numpy, torch ; config.py ; base.py (TrajectoryModel) ; trainer.py
(train_torch, EarlyStopping) ; losses.py (mdn_nll). torch perezoso dentro de los métodos.
"""

import numpy as np

from src import config
from src.modelos.base import TrajectoryModel, assert_pred_shape


class MixtureDensityNetwork(TrajectoryModel):
    """MLP que predice una mezcla condicional de M gaussianas diagonales sobre y[40].

    La red comparte un tronco c->hidden y abre tres cabezas: logits de π (M), medias
    μ (M·40) y log-σ (M·40). Al predecir, por cada fila se elige un componente según π
    y se muestrea de su gaussiana → K futuros distintos y dependientes de `c`.

    ATRIBUTOS (se setean en fit; antes None)
        self.net     : torch.nn.Module — el tronco + las 3 cabezas (π, μ, log_σ).
        self.history : dict            — train/val loss por época (de trainer.train_torch).
        self.device  : str             — "cuda"/"cpu" (resuelto en fit).
    """

    def __init__(self, n_components=5, hidden=config.HIDDEN, sigma_floor=None, seed=config.SEED):
        """Guarda hiperparámetros; deja la red sin construir (se arma en fit).

        RECIBE
            n_components : int — M, nº de gaussianas de la mezcla (ablación; 3–8 razonable).
            hidden       : int — ancho del tronco MLP (config.HIDDEN=128).
            sigma_floor  : float | None — piso de σ (cota inferior). None -> clamp permisivo [-7,7]
                           (deja σ colapsar ~0.001 -> sobreconfianza). Un piso (p.ej. 0.2) refleja la
                           incertidumbre mínima real, estabiliza y des-infla el best-of-K (más honesto).
            seed         : int — semilla.
        DEVUELVE
            None.
        LÓGICA
            1) super().__init__(); 2) guardar n_components/hidden/sigma_floor/seed;
            3) self.net=self.history=None; self.device=None (torch perezoso → no resolver acá).
        """
        super().__init__()
        self.n_components = n_components
        self.hidden = hidden
        self.sigma_floor = sigma_floor
        self.seed = seed
        self.net = None
        self.history = None
        self.device = None

    def _build_net(self):
        """Construye el tronco MLP + 3 cabezas (π, μ, log_σ). (torch perezoso)

        DEVUELVE
            torch.nn.Module en self.device. El forward(c) devuelve (pi_logits, mu, log_sigma) con
            formas (B, M), (B, M, D_Y), (B, M, D_Y).

        LÓGICA (numerado)
            1) `import torch`, `import torch.nn as nn` dentro; torch.manual_seed(self.seed).
            2) Definir un nn.Module propio (subclase) porque el forward tiene 3 salidas:
               - tronco: Linear(D_C, hidden) -> ReLU -> Linear(hidden, hidden) -> ReLU.
               - cabeza_pi  : Linear(hidden, M)              -> logits de la mezcla.
               - cabeza_mu  : Linear(hidden, M*D_Y)          -> reshape (B, M, D_Y).
               - cabeza_logs: Linear(hidden, M*D_Y)          -> reshape (B, M, D_Y) (log-σ; exp en la loss/predict).
            3) forward(c): h=tronco(c); return pi_logits, mu.view(B,M,D_Y), log_sigma.view(B,M,D_Y).
            4) net.to(self.device); return net.
            ⚠ Predecir log_σ (no σ) y exponenciar después evita σ<0; conviene clampear log_σ
              (p.ej. a [-7, 7]) para que no explote la NLL (estabilidad típica de MDN).

        HERRAMIENTAS
            nn.Module, nn.Linear, nn.ReLU, Tensor.view, Module.to.
        """
        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)
        M, D_C, D_Y, hidden = self.n_components, config.D_C, config.D_Y, self.hidden
        lo = float(np.log(self.sigma_floor)) if self.sigma_floor else -7.0   # piso de σ (o clamp permisivo)

        class _MDNNet(nn.Module):
            """Tronco compartido c->hidden + 3 cabezas (logits π, μ, log_σ). forward -> 3 tensores."""

            def __init__(self):
                super().__init__()
                self.trunk = nn.Sequential(nn.Linear(D_C, hidden), nn.ReLU(),
                                           nn.Linear(hidden, hidden), nn.ReLU())
                self.head_pi = nn.Linear(hidden, M)            # logits de la mezcla
                self.head_mu = nn.Linear(hidden, M * D_Y)      # medias
                self.head_logs = nn.Linear(hidden, M * D_Y)    # log-σ (exp en loss/predict)

            def forward(self, c):
                h = self.trunk(c)
                B = c.shape[0]
                pi_logits = self.head_pi(h)                                  # (B, M)
                mu = self.head_mu(h).view(B, M, D_Y)                         # (B, M, D_Y)
                log_sigma = self.head_logs(h).view(B, M, D_Y).clamp(lo, 7.0)    # acotado (piso de σ) -> estabilidad
                return pi_logits, mu, log_sigma

        return _MDNNet().to(self.device)

    def fit(self, c, y, c_val=None, y_val=None):
        """Entrena la MDN por NLL de mezcla con Adam + early stopping (reúsa trainer.train_torch).

        RECIBE
            c, y         : np.ndarray (N,26)/(N,40) — train.
            c_val, y_val : np.ndarray — val del fold (held-out POR GRABACIÓN, SIN FUGA; lo pasa el harness).
        DEVUELVE
            self (con self.net entrenado, self.history poblado).

        LÓGICA (numerado)
            1) `import torch`, TensorDataset/DataLoader dentro.
            2) self.device = "cuda" if torch.cuda.is_available() else "cpu"; self.net=self._build_net().
            3) Tensores float32 al device (c,y,c_val,y_val). DataLoaders (train shuffle=True, val shuffle=False),
               batch=config.BATCH.
            4) loss_fn que desempaqueta la salida de la red y llama a la NLL de mezcla:
                 loss_fn = lambda out, y_true: losses.mdn_nll(y_true, *out)   # out=(pi_logits, mu, log_sigma)
               (implementar mdn_nll en losses.py con log-sum-exp; ver su contrato.)
            5) self.history = trainer.train_torch(self.net, train_loader, val_loader, loss_fn,
                  epochs≈200, lr=config.LR, early_stopping=EarlyStopping(patience=10),
                  grad_clip=5.0, seed=self.seed)   # grad_clip ayuda con la inestabilidad de MDN.
            6) self.net.eval(); return self.

        NOTA (estabilidad)
            La NLL de mezcla puede divergir si un σ colapsa. Mitigaciones: clamp de log_σ (en _build_net),
            grad_clip, y arrancar con M moderado. Si aún así colapsa, dejarlo documentado: es JUSTO el
            argumento de por qué conviene el latente continuo del CVAE.

        HERRAMIENTAS
            torch, TensorDataset, DataLoader, trainer.train_torch+EarlyStopping, losses.mdn_nll.
        """
        import torch
        from src import trainer, losses
        from src.trainer import EarlyStopping, TensorBatcher

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = self._build_net()
        if c_val is None:                                   # off-harness: sin holdout real
            c_val, y_val = c, y

        def _xy(cc, yy):                                    # tensores YA en GPU; la MDN solo necesita c de entrada
            return (torch.as_tensor(cc, dtype=torch.float32, device=self.device),
                    torch.as_tensor(yy, dtype=torch.float32, device=self.device))

        # TensorBatcher (GPU, sin overhead de DataLoader) -> entrenamiento rápido (igual que CVAE/MLP)
        train_loader = TensorBatcher(*_xy(c, y), batch_size=config.BATCH, shuffle=True, seed=self.seed)
        val_loader = TensorBatcher(*_xy(c_val, y_val), batch_size=config.BATCH, shuffle=False, seed=self.seed)

        # la red devuelve (pi_logits, mu, log_sigma); la NLL de mezcla los desempaqueta
        loss_fn = lambda out, y_true: losses.mdn_nll(y_true, *out)
        self.history = trainer.train_torch(
            self.net, train_loader, val_loader, loss_fn,
            epochs=200, lr=config.LR, early_stopping=EarlyStopping(patience=10, min_delta=0.0),
            grad_clip=5.0, seed=self.seed,                  # grad_clip: mitiga la inestabilidad típica de MDN
        )
        self.net.eval()
        return self

    def predict(self, c, K=config.K):
        """Muestrea K futuros de la mezcla p(y|c) (componente ~ π, luego gaussiana). EN MARCO-AGENTE.

        RECIBE
            c : np.ndarray (N, 26) ; K : int.
        DEVUELVE
            np.ndarray (N, K, PRED=20, 2).

        LÓGICA (numerado)
            1) assert self.net is not None; self.net.eval(); `import torch`.
            2) Forward sin gradiente: pi_logits, mu, log_sigma = self.net(c_t)  # (N,M),(N,M,40),(N,M,40).
            3) pi = softmax(pi_logits); sigma = exp(log_sigma).
            4) Para cada una de las N filas, muestrear K veces:
               a) elegir componente m ~ Categorical(pi[n])        (K índices).
               b) muestrear y = mu[n,m] + sigma[n,m] * eps, eps~N(0,I_40)  (reparam directa).
               → tensor (N, K, 40). (Vectorizable con torch.distributions.Categorical + gather + randn.)
            5) numpy en CPU; reshape (N, K, PRED, 2); assert_pred_shape; return.

        HERRAMIENTAS
            torch.softmax, torch.distributions.Categorical (o multinomial), torch.randn,
            gather/indexado, reshape, base.assert_pred_shape.
        """
        import torch

        assert self.net is not None, "llamá a fit(...) antes de predict(...)"
        self.net.eval()
        torch.manual_seed(self.seed)                        # muestreo reproducible
        c_t = torch.as_tensor(c, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            pi_logits, mu, log_sigma = self.net(c_t)         # (N,M), (N,M,D), (N,M,D)
            pi = torch.softmax(pi_logits, dim=-1)            # (N, M)
            sigma = torch.exp(log_sigma)                     # (N, M, D)
            N, M, Dy = mu.shape
            comp = torch.multinomial(pi, K, replacement=True)            # (N, K) componente ~ π por muestra
            idx = comp.unsqueeze(-1).expand(N, K, Dy)                    # (N, K, D)
            mu_sel = torch.gather(mu, 1, idx)                            # (N, K, D)
            sigma_sel = torch.gather(sigma, 1, idx)                      # (N, K, D)
            samples = mu_sel + sigma_sel * torch.randn(N, K, Dy, device=self.device)   # reparam: y = μ + σ·ε
        out = samples.cpu().numpy().reshape(N, K, config.PRED, 2)        # (N, K, 20, 2) en MARCO-AGENTE
        assert_pred_shape(out, N, K)
        return out

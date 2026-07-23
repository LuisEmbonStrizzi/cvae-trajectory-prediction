"""
cvae.py — Conditional VAE (Punto 3 · destino de la escala generativa, 4/4)
==========================================================================

El MODELO CENTRAL del proyecto. Un VAE condicional que aprende `p(y|c)` con un
latente CONTINUO `z`, resolviendo de una vez las tres limitaciones de los pasos
anteriores:
    · multimodalidad      → la tiene (z continuo + decoder no lineal generan modos);
    · condicionalidad      → explícita (encoder y decoder ven `c`);  vs GMM marginal.
    · objetivo PRINCIPIADO → el ELBO con su término KL ALINEA q(z|y,c) con un prior
                             muestreable N(0,I), que es justo lo que le faltaba al
                             autoencoder con ruido (noise_ae) y lo que permite samplear
                             z en test de forma coherente.

PIEZAS
    encoder  q(z|y,c)  -> (mu_q, logvar_q)        # reconoce el latente del futuro observado
    reparam  z = mu_q + exp(0.5*logvar_q) * eps,  eps~N(0,I)   # gradiente a través del muestreo
    decoder  p(y|z,c)  -> ŷ  (media de una gaussiana de σ fija = config.SIGMA_Y)
    prior    p(z|c)    = N(0,I) fijo  (learned_prior=False)  o  red c->(mu_p,logvar_p) (ablación)

PÉRDIDA (implementada ACÁ en `_elbo_loss`; es la fórmula del informe, autocontenida — se puede
replicar en losses.py para el informe / la MDN):
    -ELBO = recon + beta·KL
      recon = (1/2σ²)·Σ_dims (y - ŷ)²        # NLL gaussiana de σ fija ≡ MSE escalado, media sobre batch
      KL    = 0.5·Σ_dims[ logvar_p - logvar_q + (var_q + (mu_q-mu_p)²)/var_p - 1 ]   # diagonal, media sobre batch
    β: coef. del KL (config.BETA=1 en el CVAE-base); β-ANNEALING (0→β en `warmup` épocas) por época
       vía beta_schedule del trainer, para evitar el POSTERIOR COLLAPSE.

DIAGNÓSTICO (para el GO/NO-GO del 28 jun): se guarda la **KL por dimensión** en
`history["kl_per_dim"]` (vector de d_z): si casi todas las dims dan KL≈0, el latente colapsó
(el decoder ignora z, el CVAE degenera en el MLP) → más β-annealing / free-bits.

CONTRATO (heredado de TrajectoryModel en ../base.py):
    fit(self, c, y, c_val=None, y_val=None) -> self   — maximiza el ELBO (early stopping con val del fold).
    predict(self, c, K) -> np.ndarray (N, K, PRED=20, 2)  — muestrea K z del PRIOR y decodifica
      (acá K muestras SÍ son distintas y dependientes de `c`: es el primer modelo que de verdad
       escapa al mode-averaging).

ABLACIONES previstas (notebook 05): D_Z ∈ {2,8,32}; β ∈ {0.1,1,4}; prior fijo vs aprendido;
+social/+mapa en `c`; CVAE-GRU (encoder recurrente) como mejora del estado del arte.

DEPENDENCIAS: numpy, torch ; config.py ; base.py (TrajectoryModel, assert_pred_shape) ;
trainer.py (train_torch, EarlyStopping, beta_schedule). torch perezoso dentro de los métodos.
ELBO/KL/β-annealing implementados acá (no depende de losses.py).
"""

import numpy as np

from src import config
from src.modelos.base import TrajectoryModel, assert_pred_shape


class CVAE(TrajectoryModel):
    """VAE condicional p(y|c) con latente continuo z; entrena por ELBO, predice muestreando del prior.

    Es el primer modelo que escapa de verdad al mode-averaging: en una bifurcación, distintos
    z decodifican distintas ramas, así que las K muestras cubren los modos en vez de promediarlos.
    El encoder solo se usa en TRAIN (necesita `y`); en PREDICT se muestrea z del prior y se decodifica.

    ATRIBUTOS (se setean en fit; antes None)
        self.net      : torch.nn.Module — encoder+decoder(+prior); forward devuelve la tupla del ELBO.
        self.history  : dict            — train/val loss + 'kl_per_dim' (diagnóstico de collapse).
        self.device   : str.
        self._beta    : float           — β nominal; el trainer setea self.net._beta por época (annealing).
    """

    def __init__(self, d_z=config.D_Z, hidden=config.HIDDEN, sigma_y=config.SIGMA_Y,
                 beta=config.BETA, learned_prior=False, warmup=10, seed=config.SEED):
        """Guarda hiperparámetros; red sin construir (se arma en fit).

        RECIBE
            d_z           : int   — dim del latente z (config.D_Z=8; ablación {2,8,32}).
            hidden        : int   — ancho de encoder/decoder (config.HIDDEN=128).
            sigma_y       : float — σ FIJA del decoder gaussiano (config.SIGMA_Y=0.2; pesa recon vs KL).
            beta          : float — β del KL del CVAE-base (config.BETA=1); el annealing lo maneja el trainer.
            learned_prior : bool  — False = prior N(0,I) fijo; True = red c->(mu_p,logvar_p) (ablación).
            warmup        : int   — N_anneal: épocas de rampa lineal 0->β del β-annealing (default 10; ablación
                                    §4.3 {0,10,20,50}). warmup=0 = sin annealing (β pleno desde la época 0).
            seed          : int.
        """
        super().__init__()
        self.d_z = d_z
        self.hidden = hidden
        self.sigma_y = sigma_y
        self.beta = beta
        self.learned_prior = learned_prior
        self.warmup = warmup
        self.seed = seed
        self.net = None
        self.history = None
        self.device = None
        self._beta = beta

    # -------------------------------------------------------------------------
    # Red: encoder q(z|y,c) + decoder p(y|z,c) (+ prior p(z|c) si learned_prior)
    # -------------------------------------------------------------------------
    def _build_net(self):
        """Construye el nn.Module (encoder, decoder, prior opcional). forward(x=concat(c,y)) ->
        (y_hat, mu_q, logvar_q, mu_p, logvar_p). Devuelve la red en self.device."""
        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)
        d_c, d_y, d_z, hidden, learned_prior = config.D_C, config.D_Y, self.d_z, self.hidden, self.learned_prior

        class _CVAENet(nn.Module):
            def __init__(self):
                super().__init__()
                self.d_c, self.d_z, self.learned_prior = d_c, d_z, learned_prior
                self._beta = 1.0                                  # lo pisa el trainer por época (annealing)
                self.enc = nn.Sequential(nn.Linear(d_y + d_c, hidden), nn.ReLU())   # q(z|y,c)
                self.enc_mu = nn.Linear(hidden, d_z)
                self.enc_logvar = nn.Linear(hidden, d_z)
                self.dec = nn.Sequential(nn.Linear(d_z + d_c, hidden), nn.ReLU(),   # p(y|z,c) (media)
                                         nn.Linear(hidden, d_y))
                if learned_prior:                                 # p(z|c) aprendido (ablación)
                    self.prior = nn.Sequential(nn.Linear(d_c, hidden), nn.ReLU())
                    self.prior_mu = nn.Linear(hidden, d_z)
                    self.prior_logvar = nn.Linear(hidden, d_z)

            def encode(self, y, c):
                # logvar_q CLAMPEADO: sin acotar llegaba a -79 y el base divergía en otros entornos
                # (4.35±3.82 en la máquina de Alan; experimento y decisión en Preguntas/45). El clamp mueve
                # levemente los números del §4 -> el nb05 se re-corrió entero con esta versión (cache regenerado).
                h = self.enc(torch.cat([y, c], dim=1))
                return self.enc_mu(h), self.enc_logvar(h).clamp(-7.0, 7.0)

            def reparametrize(self, mu, logvar):
                std = torch.exp(0.5 * logvar)
                return mu + std * torch.randn_like(std)

            def decode(self, z, c):
                return self.dec(torch.cat([z, c], dim=1))

            def prior_params(self, c):
                if self.learned_prior:
                    h = self.prior(c)
                    return self.prior_mu(h), self.prior_logvar(h).clamp(-7.0, 7.0)   # sin esto el prior aprendido diverge (KL explota)
                zeros = torch.zeros(c.shape[0], self.d_z, device=c.device)   # N(0,I): mu_p=0, logvar_p=0
                return zeros, zeros

            def forward(self, x):
                c, y = x[:, :self.d_c], x[:, self.d_c:]
                mu_q, logvar_q = self.encode(y, c)
                z = self.reparametrize(mu_q, logvar_q)
                y_hat = self.decode(z, c)
                mu_p, logvar_p = self.prior_params(c)
                return y_hat, mu_q, logvar_q, mu_p, logvar_p

        return _CVAENet().to(self.device)

    # -------------------------------------------------------------------------
    # Pérdida: -ELBO = recon + β·KL   (β = self.net._beta, lo setea el trainer)
    # -------------------------------------------------------------------------
    def _elbo_loss(self, out, y_true):
        """-ELBO por batch: recon (NLL gaussiana ≡ MSE/2σ²) + β·KL(q‖p). Devuelve escalar (media sobre batch)."""
        import torch
        y_hat, mu_q, logvar_q, mu_p, logvar_p = out
        # NOTA (post-freeze, no tocar): durante el warmup la val-loss se computa con el β anneleado de la
        # época (vara móvil para el early stopping). EndpointCVAE lo corrige (β pleno en eval); acá se
        # DOCUMENTA en vez de backportear: cambiarlo movería los best_epoch de todos los CVAE ya congelados
        # y auditados (mitigado porque patience > warmup + 20; ver Preguntas/32).
        beta = float(getattr(self.net, "_beta", self.beta))                # β de la época (annealing)
        recon = ((y_hat - y_true) ** 2).sum(dim=1).mean() / (2.0 * self.sigma_y ** 2)
        kl = 0.5 * (logvar_p - logvar_q + (torch.exp(logvar_q) + (mu_q - mu_p) ** 2) / torch.exp(logvar_p) - 1.0)
        return recon + beta * kl.sum(dim=1).mean()

    def _kl_per_dim(self, c_val, y_val):
        """KL(q(z|y,c)‖p(z|c)) PROMEDIO por dimensión latente (vector d_z) — diagnóstico de posterior collapse."""
        import torch
        self.net.eval()
        with torch.no_grad():
            c_t = torch.as_tensor(c_val, dtype=torch.float32, device=self.device)
            y_t = torch.as_tensor(y_val, dtype=torch.float32, device=self.device)
            mu_q, logvar_q = self.net.encode(y_t, c_t)
            mu_p, logvar_p = self.net.prior_params(c_t)
            kl = 0.5 * (logvar_p - logvar_q + (torch.exp(logvar_q) + (mu_q - mu_p) ** 2) / torch.exp(logvar_p) - 1.0)
            return kl.mean(dim=0).cpu().numpy()                            # (d_z,)

    # -------------------------------------------------------------------------
    # Entrenamiento: ELBO + Adam + early stopping + β-annealing
    # -------------------------------------------------------------------------
    def fit(self, c, y, c_val=None, y_val=None):
        """Entrena maximizando el ELBO (reúsa trainer.train_torch); β-annealing 0→β en `warmup` épocas.

        El batch lleva c Y y (el encoder necesita y): x = concat([c, y]); el target del loss es y.
        El val es la grabación apartada del fold (held-out POR GRABACIÓN → SIN FUGA). Si llegara None
        (uso suelto, fuera del harness), se usa el train como val (sin holdout real; el harness siempre lo pasa).
        Guarda history['kl_per_dim'] para el diagnóstico de posterior collapse.
        """
        import torch
        from src import trainer
        from src.trainer import EarlyStopping, TensorBatcher

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = self._build_net()
        if c_val is None:                                  # off-harness: sin holdout real (el harness siempre pasa el val del fold)
            c_val, y_val = c, y

        def _xy(cc, yy):                                    # tensores YA en GPU (el encoder necesita c Y y)
            x = np.concatenate([cc, yy], axis=1)           # (N, D_C+D_Y)
            return (torch.as_tensor(x, dtype=torch.float32, device=self.device),
                    torch.as_tensor(yy, dtype=torch.float32, device=self.device))

        # TensorBatcher (GPU, sin overhead de DataLoader) -> entrena mucho más rápido
        train_loader = TensorBatcher(*_xy(c, y), batch_size=config.BATCH, shuffle=True, seed=self.seed)
        val_loader = TensorBatcher(*_xy(c_val, y_val), batch_size=config.BATCH, shuffle=False, seed=self.seed)

        # OJO: la paciencia del early stopping DEBE superar al warmup. Si no, el val_loss
        # crece mientras β rampa (β·KL sube) y el ES corta DENTRO del warmup, restaurando
        # pesos con β<1 (CVAE sub-regularizado → KL alto → prior hole → mala predicción).
        # Validado en barrido (fold 0): w30/p15 daba minADE 2.12; w10/p30 da 1.17 (< MLP).
        # El TensorBatcher (datos en GPU, sin DataLoader) entrena ~1.5x más rápido POR ÉPOCA (2.0 vs
        # 3.0 s/ep, medido A/B: el DataLoader gastaba ~1 s/ep en overhead de Python sobre 324 batches).
        # La trayectoria de val depende del orden de barajado, así que el minADE de UN fold tiene
        # varianza (~±0.12); el número honesto es la media 5-fold, no un fold suelto (ver el nb).
        epochs, warmup = 200, self.warmup                 # warmup = N_anneal (épocas de rampa 0->β); ablación §4.3
        patience = max(30, warmup + 20)                   # la paciencia DEBE superar al warmup (ver nota de arriba)
        beta_schedule = np.concatenate([np.linspace(0.0, self.beta, warmup),
                                        np.full(max(epochs - warmup, 0), self.beta)])

        self.history = trainer.train_torch(
            self.net, train_loader, val_loader, lambda out, y_true: self._elbo_loss(out, y_true),
            epochs=epochs, lr=config.LR, early_stopping=EarlyStopping(patience=patience, min_delta=0.0),
            beta_schedule=beta_schedule, grad_clip=5.0, seed=self.seed,
        )
        self.history["kl_per_dim"] = self._kl_per_dim(c_val, y_val)        # diagnóstico (mejores pesos)
        self.net.eval()
        return self

    # -------------------------------------------------------------------------
    # Predicción: K muestras del PRIOR p(z|c) -> decoder -> K futuros DISTINTOS
    # -------------------------------------------------------------------------
    def predict(self, c, K=config.K):
        """Muestrea K z del prior p(z|c) y los decodifica → (N, K, PRED, 2) en MARCO-AGENTE.

        Solo usa el DECODER (sin encoder; en test no hay y). Con prior fijo z~N(0,I); con prior
        aprendido z~N(mu_p(c), var_p(c)). Las K muestras son DISTINTAS y dependientes de c.
        """
        import torch
        assert self.net is not None, "llamá a fit(...) antes de predict(...)"
        self.net.eval()
        torch.manual_seed(self.seed)                       # muestreo reproducible
        N = c.shape[0]
        c_t = torch.as_tensor(c, dtype=torch.float32, device=self.device)
        samples = []
        with torch.no_grad():
            mu_p, logvar_p = self.net.prior_params(c_t)    # (N, d_z) c/u; ceros si prior fijo
            std_p = torch.exp(0.5 * logvar_p)
            for _ in range(K):
                z = mu_p + std_p * torch.randn_like(std_p)  # z ~ p(z|c)
                samples.append(self.net.decode(z, c_t).cpu().numpy())   # (N, 40)
        out = np.stack(samples, axis=1).reshape(N, K, config.PRED, 2)   # (N, K, 20, 2)
        assert_pred_shape(out, N, K)
        return out

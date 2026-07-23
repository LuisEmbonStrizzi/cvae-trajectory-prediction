"""
cvae_gru.py — CVAE con encoder GRU (Punto 5.1 · la solución del estado del arte)
================================================================================

El MISMO CVAE ganador del nb05 (prior aprendido, β=1, d_z=2) con UNA sola pieza cambiada:
el pasado del auto entra como SECUENCIA leída paso a paso por una GRU, en vez de como
ventana aplanada que procesa un MLP. Todo lo demás (encoder de reconocimiento, decoder,
prior aprendido, ELBO, β-annealing, early stopping, predict, harness) queda IDÉNTICO,
así que la comparación MLP vs GRU mide una sola cosa: si la temporalidad explícita paga.
La explicación completa, con la GRU por dentro (compuertas, gradiente), en `Preguntas/46`.

DISEÑO (por qué heredamos de CVAE)
    CVAE_GRU(CVAE) sobreescribe SOLO `_build_net`. El padre ya hace todo lo demás:
      · fit()      arma x=concat(c,y), TensorBatcher, train_torch con ELBO+annealing+ES;
      · predict()  muestrea K z del prior y decodifica;
      · _elbo_loss / _kl_per_dim   usan la tupla que devuelve forward().
    Para que eso funcione, la red nueva debe respetar el MISMO CONTRATO que _CVAENet:
      atributos:  d_c, d_z, learned_prior, _beta
      métodos:    encode(y, c) -> (mu_q, logvar_q)
                  reparametrize(mu, logvar) -> z
                  decode(z, c) -> y_hat
                  prior_params(c) -> (mu_p, logvar_p)
                  forward(x) -> (y_hat, mu_q, logvar_q, mu_p, logvar_p)
    con `c` CRUDO (N, 26) en todos: la red embebe el pasado ADENTRO (método embed).

LA IDEA CENTRAL (el único cambio real)
    c (26) = [ obs aplanada (20) | vel (2) | yaw (1) | tipo (3) ]
    MLP :  c entero  ->  Linear(...)                      (el orden temporal se aprende)
    GRU :  obs -> reshape (N, 10, 2) -> GRU -> h_10 (N, H_GRU)   (el orden viene de fábrica)
           c_emb = concat[ h_10 | vel | yaw | tipo ]  (N, H_GRU + 6)
    y TODAS las cabezas (encoder q, decoder, prior) consumen c_emb en lugar de c.
    Las 6 features escalares son del "ahora": NO pasan por la GRU, se concatenan aparte.

GOTCHAS (los tres errores clásicos)
    1. nn.GRU(input_size=2, hidden_size=H_GRU, batch_first=True): SIN batch_first la GRU
       espera (T, N, 2) y el reshape (N, 10, 2) queda transpuesto -> basura silenciosa.
    2. La GRU devuelve (out, h_n): out es (N, T, H) con TODOS los pasos, h_n es
       (num_layers, N, H) con el último. El resumen del pasado es h_n[-1] (N, H)
       (equivalente a out[:, -1] con 1 capa).
    3. Los clamp de logvar a [-7, 7], igual que en cvae.py: el del PRIOR (logvar_p sin
       acotar divergía, KL de 69 millones) Y el del ENCODER (logvar_q sin acotar llegaba
       a -79 y el base divergía entre entornos). El del encoder se agregó al REVERTIR la
       decisión de Preguntas/45 (commit 13e961c del padre): ahora el padre clampea el
       logvar_q, así que el GRU clampea también para seguir idéntico al padre y comparable.

CÓMO PROBARLO (en orden, antes de la celda del nb06)
    1. Humo sin entrenar:  m = modelos.CVAE_GRU(seed=config.SEED); m.device="cpu";
       m.net = m._build_net(); m.predict(c_random_de_(50,26), K=20) -> shape (50,20,20,2).
    2. Fit corto: 800 ventanas de train / 400 de val del fold 0 -> loss baja, sin NaN.
    3. La celda real: config ganadora (learned_prior=True, beta=1, d_z=2, warmup=10),
       evaluate_by_location 5-fold en val, cachear como "gru".

DEPENDENCIAS: hereda de cvae.CVAE; torch perezoso adentro de _build_net; config.py.
"""

from src import config
from src.modelos.generativos.cvae import CVAE


class CVAE_GRU(CVAE):
    """CVAE con el pasado embebido por una GRU en vez de aplanado; el resto, idéntico al padre.

    ATRIBUTOS (además de los heredados de CVAE)
        self.hidden_gru : int — ancho del estado oculto de la GRU (el tamaño del "resumen del pasado").
    """

    def __init__(self, d_z=config.D_Z, hidden=config.HIDDEN, sigma_y=config.SIGMA_Y,
                 beta=config.BETA, learned_prior=False, warmup=10, hidden_gru=64, seed=config.SEED):
        """Guarda hiperparámetros (los del padre + hidden_gru); la red se arma en fit.

        RECIBE (los del padre, más)
            hidden_gru : int — dim del estado oculto de la GRU (64 por defecto: sobra para
                               resumir 10 pasos de cinemática suave; NO hace falta grande).
        """
        super().__init__(d_z=d_z, hidden=hidden, sigma_y=sigma_y, beta=beta,
                         learned_prior=learned_prior, warmup=warmup, seed=seed)
        self.hidden_gru = hidden_gru

    # -------------------------------------------------------------------------
    # LO ÚNICO QUE CAMBIA vs el padre: la red con embed GRU (mismo contrato que _CVAENet)
    # -------------------------------------------------------------------------
    def _build_net(self):
        """Construye el nn.Module con el embed GRU. Mismo contrato que _CVAENet de cvae.py:
        forward(x=concat(c,y)) -> (y_hat, mu_q, logvar_q, mu_p, logvar_p). Devuelve la red en self.device.

        La única diferencia con _CVAENet es `embed`: el pasado (obs) se lee con la GRU y su
        resumen h_10 reemplaza a las 20 coordenadas aplanadas; las cabezas (enc/dec/prior)
        consumen c_emb = [h_10 | vel | yaw | tipo] (d_ctx) en vez de c crudo (d_c). El resto
        (reparametrize, ELBO, clamp de logvar_q y logvar_p a [-7,7]) es idéntico al padre.
        """
        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)
        # dimensiones y hiperparámetros como locales, para cerrarlos en el closure de la clase
        d_z, hidden, hidden_gru, learned_prior = self.d_z, self.hidden, self.hidden_gru, self.learned_prior
        d_c    = config.D_C            # 26
        d_y    = config.D_Y            # 40
        d_obs  = config.OBS * 2        # 20  (posiciones aplanadas dentro de c)
        d_rest = d_c - d_obs           # 6   (vel 2 + yaw 1 + tipo 3)   OJO: definir d_rest ANTES de d_ctx
        d_ctx  = hidden_gru + d_rest   # 70  el "c embebido" que consumen las cabezas (H_GRU + resto)

        class _CVAEGRUNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.d_c, self.d_z, self.learned_prior = d_c, d_z, learned_prior
                self._beta = 1.0                                  # lo pisa el trainer por época (annealing)

                self.gru = nn.GRU(input_size=2, hidden_size=hidden_gru, batch_first=True)   # embed del pasado
                self.enc = nn.Sequential(nn.Linear(d_y + d_ctx, hidden), nn.ReLU())         # q(z | y, c_emb)
                self.enc_mu = nn.Linear(hidden, d_z)
                self.enc_logvar = nn.Linear(hidden, d_z)
                self.dec = nn.Sequential(nn.Linear(d_z + d_ctx, hidden), nn.ReLU(),         # p(y | z, c_emb)
                                         nn.Linear(hidden, d_y))
                if learned_prior:                                 # p(z | c_emb) aprendido (config final)
                    self.prior = nn.Sequential(nn.Linear(d_ctx, hidden), nn.ReLU())
                    self.prior_mu = nn.Linear(hidden, d_z)
                    self.prior_logvar = nn.Linear(hidden, d_z)

            def embed(self, c):                                   # EL CORAZÓN DEL MODELO (lo único nuevo)
                obs = c[:, :d_obs].reshape(-1, config.OBS, 2)     # (N, 10, 2) la SECUENCIA (batch_first)
                rest = c[:, d_obs:]                               # (N, 6) las features del "ahora"
                _out, h_n = self.gru(obs)                         # h_n: (num_layers, N, H_GRU)
                return torch.cat([h_n[-1], rest], dim=1)          # (N, d_ctx) = [resumen | vel | yaw | tipo]

            def encode(self, y, c):
                cemb = self.embed(c)
                h = self.enc(torch.cat([y, cemb], dim=1))
                return self.enc_mu(h), self.enc_logvar(h).clamp(-7.0, 7.0)

            def reparametrize(self, mu, logvar):
                std = torch.exp(0.5 * logvar)
                return mu + std * torch.randn_like(std)

            def decode(self, z, c):
                cemb = self.embed(c)
                return self.dec(torch.cat([z, cemb], dim=1))

            def prior_params(self, c):
                if self.learned_prior:
                    cemb = self.embed(c)
                    h = self.prior(cemb)
                    return self.prior_mu(h), self.prior_logvar(h).clamp(-7.0, 7.0)   # sin esto el prior diverge
                zeros = torch.zeros(c.shape[0], self.d_z, device=c.device)   # N(0,I): mu_p=0, logvar_p=0
                return zeros, zeros

            def forward(self, x):                                 # x = concat(c, y) que arma fit()
                c, y = x[:, :self.d_c], x[:, self.d_c:]
                mu_q, logvar_q = self.encode(y, c)
                z = self.reparametrize(mu_q, logvar_q)
                y_hat = self.decode(z, c)
                mu_p, logvar_p = self.prior_params(c)
                return y_hat, mu_q, logvar_q, mu_p, logvar_p

        return _CVAEGRUNet().to(self.device)

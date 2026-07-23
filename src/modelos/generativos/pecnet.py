"""
pecnet.py — CVAE condicionado por endpoint, estilo PECNet (Punto 5.2)
=====================================================================

La idea de PECNet (Mangalam et al., ECCV 2020) adaptada a nuestras piezas: en vez de
generar la trayectoria entera de una, el modelo decide primero A DÓNDE llega (el
endpoint, que en una rotonda ES la salida elegida) y después CÓMO llegar. Dos etapas:

    Etapa A (generativa)     un mini-CVAE cuyo "y" es SOLO el punto final (2 números):
                             encoder q(z_e | g, c), decoder de endpoint p(g | z_e, c),
                             prior aprendido p(z_e | c). Muestrea K endpoints DIVERSOS.
    Etapa B (determinista)   un decoder de trayectoria [c, g] -> y (40): dado el contexto
                             y UN endpoint, traza el camino completo hasta él.

    Toda la diversidad vive en la etapa A (dónde termino); la etapa B es determinista
    dado el goal -> trayectorias suaves con diversidad concentrada JUSTO donde el
    minFDE la premia. Ataca el 1.23 de la MDN sin perder la suavidad del CVAE.
    La explicación completa, con el porqué y los riesgos, en `Preguntas/49`.

QUÉ NOS AHORRAMOS DEL PECNET REAL (honestidad): sin social pooling (no usamos vecinos),
sin truncation trick, redes MLP chicas en vez de las profundas del paper. Es el
MECANISMO endpoint-conditioning, no el paper completo; por eso "estilo PECNet".

DISEÑO (por qué heredamos de CVAE, y qué toca implementar)
    EndpointCVAE(CVAE) hereda fit() (TensorBatcher + train_torch + β-annealing + early
    stopping + kl_per_dim al final) y el harness. Se sobreescriben TRES métodos:
      · _build_net()   la red de dos etapas (abajo el pseudocódigo);
      · _elbo_loss()   ELBO del endpoint + término de trayectoria (teacher forcing);
      · predict()      muestrear K endpoints del prior y decodificar K trayectorias.
    TRUCO que hace que lo heredado funcione: net.encode(y, c) recibe el y COMPLETO (40)
    y adentro se queda con el endpoint (y[:, -2:]). Así el fit del padre (que arma
    x=concat(c,y)) y su _kl_per_dim(c_val, y_val) andan sin tocarlos.

ENTRENAMIENTO (una sola pérdida conjunta, un solo optimizador)
    L = w_end · [ recon_endpoint/(2σ_y²) + β·KL(q(z_e|g,c) ‖ p(z_e|c)) ]   (etapa A)
        +       recon_trayectoria/(2σ_y²)                                  (etapa B)
    donde recon_endpoint usa el g REAL y recon_trayectoria usa el decoder de
    trayectoria alimentado con el g REAL (teacher forcing: en train la etapa B aprende
    con el goal verdadero; recién en predict recibe los goals muestreados).
    w_end (default 20.0) compensa la escala: el endpoint son 2 números contra los 40
    de la trayectoria; sin el peso, la etapa A recibiría un gradiente 20 veces menor.

GOTCHAS (los cuatro que van a intentar morderte)
    1. El endpoint es y[:, -2:]. El y (40) es el futuro (20, 2) APLANADO row-major,
       así que las DOS últimas posiciones son (x, y) del paso 20. No es y[:, :2].
    2. CLAMP en las DOS log-varianzas (encoder Y prior) desde el día uno:
       .clamp(-7.0, 7.0). Ya vivimos el KL de 69 millones (Preguntas/45); acá no se repite.
    3. β lo pisa el trainer por época (annealing): en la loss leer
       beta = float(getattr(self.net, "_beta", self.beta)), igual que cvae.py.
    4. Teacher forcing: en _elbo_loss la etapa B recibe el g VERDADERO (y_true[:, -2:]),
       NUNCA el g_hat reconstruido; en predict recibe los g MUESTREADOS del prior.
       Mezclarlos rompe la separación de etapas.

CÓMO PROBARLO (en orden, antes de la celda del nb06)
    1. Humo sin entrenar: m = modelos.EndpointCVAE(seed=config.SEED); m.device="cpu";
       m.net = m._build_net(); m.predict(c_random_(50,26), K=20) -> (50, 20, 20, 2).
    2. Fit corto (800/400 ventanas del fold 0): la loss baja, sin NaN, KL finita.
    3. Chequeo del mecanismo: la dispersión de los ENDPOINTS de las K muestras debe ser
       mayor que la dispersión en los primeros pasos (la diversidad vive al final).
    4. La celda real: 5-fold en val con el harness, cachear como "pecnet".

DEPENDENCIAS: hereda de cvae.CVAE; torch perezoso adentro de los métodos; config.py.
"""

import numpy as np

from src import config
from src.modelos.base import assert_pred_shape
from src.modelos.generativos.cvae import CVAE
class EndpointCVAE(CVAE):
    """CVAE de endpoints (etapa A) + decoder de trayectoria goal-conditioned (etapa B).

    ATRIBUTOS (además de los heredados de CVAE)
        self.w_end : float — peso del bloque endpoint (recon + β·KL) en la loss conjunta.
    """

    def __init__(self, d_z=2, hidden=config.HIDDEN, sigma_y=config.SIGMA_Y,
                 beta=config.BETA, learned_prior=True, warmup=10, w_end=20.0, seed=config.SEED):
        """Guarda hiperparámetros; la red se arma en fit.

        RECIBE (los del padre, más)
            d_z           : int   — latente del ENDPOINT (default 2: el endpoint es un punto 2D,
                                    no hace falta más; coherente con el d_z=2 ganador).
            learned_prior : bool  — default True (la config ganadora; el prior fijo queda como ablación).
            w_end         : float — peso del bloque endpoint en la loss (ver docstring del módulo).
        """
        super().__init__(d_z=d_z, hidden=hidden, sigma_y=sigma_y, beta=beta,
                         learned_prior=learned_prior, warmup=warmup, seed=seed)
        self.w_end = w_end

    # -------------------------------------------------------------------------
    # 1/3 — La red de dos etapas
    # -------------------------------------------------------------------------
    def _build_net(self):
        """Construye el nn.Module con las dos etapas. El contrato del padre se respeta
        con el truco de que encode(y, c) recibe el y completo y se queda con el endpoint.

        PSEUDOCÓDIGO
        ------------
        1.  import torch, torch.nn as nn ; torch.manual_seed(self.seed)

        2.  Dimensiones (cerrarlas en el closure antes de definir la clase):
              d_c, d_y = config.D_C, config.D_Y          # 26, 40
              d_g      = 2                               # el endpoint (x, y) del paso final
              d_z, hidden, learned_prior = self.d_z, self.hidden, self.learned_prior

        3.  class _EndpointNet(nn.Module):
              __init__:
                a. self.d_c, self.d_z, self.learned_prior = d_c, d_z, learned_prior
                b. self._beta = 1.0                                # lo pisa el trainer
                c. ETAPA A — mini-CVAE del endpoint:
                   self.enc  = Sequential(Linear(d_g + d_c, hidden), ReLU())     # q(z_e | g, c)
                   self.enc_mu, self.enc_logvar = Linear(hidden, d_z) x2
                   self.dec_e = Sequential(Linear(d_z + d_c, hidden), ReLU(),    # p(g | z_e, c)
                                           Linear(hidden, d_g))
                   si learned_prior: self.prior = Sequential(Linear(d_c, hidden), ReLU())
                                     self.prior_mu, self.prior_logvar = Linear(hidden, d_z) x2
                d. ETAPA B — decoder de trayectoria goal-conditioned:
                   self.dec_traj = Sequential(Linear(d_c + d_g, hidden), ReLU(),
                                              Linear(hidden, hidden), ReLU(),
                                              Linear(hidden, d_y))               # [c, g] -> y (40)

              encode(y, c):                              # y COMPLETO (40); el slice va ADENTRO
                a. g = y[:, -2:]                         # GOTCHA 1: las DOS últimas, no las primeras
                b. h = self.enc(torch.cat([g, c], dim=1))
                c. return self.enc_mu(h), self.enc_logvar(h).clamp(-7.0, 7.0)    # GOTCHA 2

              reparametrize(mu, logvar):                 # igual que cvae.py
              decode_endpoint(z, c):  return self.dec_e(torch.cat([z, c], dim=1))
              decode_traj(c, g):      return self.dec_traj(torch.cat([c, g], dim=1))

              prior_params(c):                           # igual que cvae.py, CON clamp
                si learned_prior: h = self.prior(c); return prior_mu(h), prior_logvar(h).clamp(-7.0, 7.0)
                si no:            zeros(c.shape[0], d_z) x2

              forward(x):                                # x = concat(c, y) que arma el fit heredado
                a. c, y = x[:, :self.d_c], x[:, self.d_c:]
                b. mu_q, logvar_q = self.encode(y, c)
                c. z = self.reparametrize(mu_q, logvar_q)
                d. g_hat = self.decode_endpoint(z, c)
                e. mu_p, logvar_p = self.prior_params(c)
                f. traj_hat = self.decode_traj(c, y[:, -2:])       # GOTCHA 4: teacher forcing (g REAL)
                g. return g_hat, mu_q, logvar_q, mu_p, logvar_p, traj_hat

        4.  return _EndpointNet().to(self.device)
        """
        import torch, torch.nn as nn
        torch.manual_seed(self.seed)

        d_c, d_y = config.D_C, config.D_Y # 26, 40
        d_g = 2 # el endpoint (x, y) del paso final
        d_z, hidden, learned_prior = self.d_z, self.hidden, self.learned_prior

        class _EndpointNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.d_c, self.d_z, self.learned_prior = d_c, d_z, learned_prior
                self._beta = 1.0
                # etapa a: Mini cvae del endpoint
                self.enc  = nn.Sequential(nn.Linear(d_g + d_c, hidden), nn.ReLU())     # q(z_e | g, c)
                self.enc_mu = nn.Linear(hidden, d_z)
                self.enc_logvar = nn.Linear(hidden, d_z)
                self.dec_e = nn.Sequential(nn.Linear(d_z + d_c, hidden), nn.ReLU(),    # p(g | z_e, c)
                                        nn.Linear(hidden, d_g))
                if learned_prior:                                 # p(z|c) aprendido (ablación)
                    self.prior = nn.Sequential(nn.Linear(d_c, hidden), nn.ReLU())
                    self.prior_mu = nn.Linear(hidden, d_z)
                    self.prior_logvar = nn.Linear(hidden, d_z)

                # etapa b: Decoder de la trayectoria
                self.dec_traj = nn.Sequential(nn.Linear(d_c + d_g, hidden), nn.ReLU(),
                                              nn.Linear(hidden, hidden), nn.ReLU(),
                                              nn.Linear(hidden, d_y))
                
            def encode(self, y, c):
                g = y[:, -2:]                         # las dos últimas, no las primeras como el cvae base
                h = self.enc(torch.cat([g, c], dim=1))
                return self.enc_mu(h), self.enc_logvar(h).clamp(-7.0, 7.0)    # GOTCHA 2
            
            def reparametrize(self, mu, logvar):           # igual que cvae.py
                std = torch.exp(0.5*logvar)
                return mu + std * torch.randn_like(std)
            
            def decode_endpoint(self, z, c):
                return self.dec_e(torch.cat([z, c], dim=1))
            
            def decode_traj(self, c, g):
                return self.dec_traj(torch.cat([c, g], dim=1))
            
            def prior_params(self, c):
                if self.learned_prior:
                    h = self.prior(c)
                    return self.prior_mu(h), self.prior_logvar(h).clamp(-7.0, 7.0)   # sin esto el prior aprendido diverge (KL explota)
                zeros = torch.zeros(c.shape[0], self.d_z, device=c.device)   # N(0,I): mu_p=0, logvar_p=0
                return zeros, zeros
            
            def forward(self, x):                          # x = concat(c, y) que arma el fit heredado
                c, y = x[:, :self.d_c], x[:, self.d_c:]
                mu_q, logvar_q = self.encode(y, c)
                z = self.reparametrize(mu_q, logvar_q)
                g_hat = self.decode_endpoint(z, c)
                mu_p, logvar_p = self.prior_params(c)
                traj_hat = self.decode_traj(c, y[:, -2:])       # GOTCHA 4: teacher forcing (g REAL)
                return g_hat, mu_q, logvar_q, mu_p, logvar_p, traj_hat
            

        return _EndpointNet().to(self.device)

    # -------------------------------------------------------------------------
    # 2/3 — La pérdida conjunta (reemplaza al ELBO del padre)
    # -------------------------------------------------------------------------
    def _elbo_loss(self, out, y_true):
        """Loss conjunta de las dos etapas. El fit heredado la llama con out = forward(x)
        y con y_true = el futuro completo (N, 40).

        PSEUDOCÓDIGO
        ------------
        1.  g_hat, mu_q, logvar_q, mu_p, logvar_p, traj_hat = out
        2.  g_true = y_true[:, -2:]
        3.  beta = float(getattr(self.net, "_beta", self.beta))          # GOTCHA 3 (annealing)
        4.  recon_e    = ((g_hat - g_true) ** 2).sum(dim=1).mean() / (2.0 * self.sigma_y ** 2)
        5.  kl         = idéntica a cvae.py (dos gaussianas diagonales), .sum(dim=1).mean()
        6.  recon_traj = ((traj_hat - y_true) ** 2).sum(dim=1).mean() / (2.0 * self.sigma_y ** 2)
        7.  return self.w_end * (recon_e + beta * kl) + recon_traj
        """
        import torch

        g_hat, mu_q, logvar_q, mu_p, logvar_p, traj_hat = out
        g_true = y_true[:, -2:]
        # β anealado SOLO para el gradiente de train; en val (net.eval) SIEMPRE β pleno, para que el
        # early stopping compare épocas con la misma vara. Sin esto, la val loss de la época 0 (β=0, sin
        # KL) queda imbatible cuando w_end amplifica la KL x20 y el ES restaura un latente sin regularizar
        # (best_epoch 0, minADE ~6.6: el mismo bug de Preguntas/32, en versión w_end).
        beta = float(getattr(self.net, "_beta", self.beta)) if self.net.training else self.beta
        recon_e = ((g_hat - g_true) ** 2).sum(dim=1).mean() / (2.0 * self.sigma_y ** 2)
        kl = (0.5 * (logvar_p - logvar_q + (torch.exp(logvar_q) + (mu_q - mu_p) ** 2) / torch.exp(logvar_p) - 1.0)).sum(dim=1).mean()
        recon_traj = ((traj_hat - y_true) ** 2).sum(dim=1).mean() / (2.0 * self.sigma_y ** 2)
        return self.w_end * (recon_e + beta * kl) + recon_traj


    # -------------------------------------------------------------------------
    # 3/3 — Predicción en dos etapas: K endpoints del prior -> K trayectorias
    # -------------------------------------------------------------------------
    def predict(self, c, K=config.K):
        """Muestrea K endpoints del prior y decodifica K trayectorias -> (N, K, PRED, 2) marco-agente.

        PSEUDOCÓDIGO (espejo del predict de cvae.py, con la decodificación en dos pasos)
        ------------
        1.  import torch ; assert self.net is not None ; self.net.eval()
        2.  torch.manual_seed(self.seed)                                  # muestreo reproducible
        3.  c_t = torch.as_tensor(c, float32, device) ; N = c.shape[0]
        4.  with torch.no_grad():
              a. mu_p, logvar_p = self.net.prior_params(c_t) ; std_p = exp(0.5 · logvar_p)
              b. K veces:  z   = mu_p + std_p · randn_like(std_p)         # z_e ~ p(z_e | c)
                           g_k = self.net.decode_endpoint(z, c_t)         # A: dónde termino
                           y_k = self.net.decode_traj(c_t, g_k)           # B: cómo llego (g MUESTREADO)
                           acumular y_k.cpu().numpy()
        5.  out = stack(samples, axis=1).reshape(N, K, config.PRED, 2)
        6.  assert_pred_shape(out, N, K) ; return out
        """
        import torch
        assert self.net is not None
        self.net.eval()
        torch.manual_seed(self.seed)    
        N = c.shape[0]                              
        c_t = torch.as_tensor(c, dtype=torch.float32, device=self.device)
        samples = []
        with torch.no_grad():
            mu_p, logvar_p = self.net.prior_params(c_t)    # (N, d_z) c/u; ceros si prior fijo
            std_p = torch.exp(0.5 * logvar_p)
            for _ in range(K):
                z = mu_p + std_p * torch.randn_like(std_p)  # z_e ~ p(z_e | c)
                g_k = self.net.decode_endpoint(z, c_t) # A: dónde termino
                y_k = self.net.decode_traj(c_t, g_k)  # B: cómo llego (g MUESTREADO)
                samples.append(y_k.cpu().numpy())

        out = np.stack(samples, axis=1).reshape(N, K, config.PRED, 2)   # (N, K, 20, 2)
        assert_pred_shape(out, N, K)
        return out

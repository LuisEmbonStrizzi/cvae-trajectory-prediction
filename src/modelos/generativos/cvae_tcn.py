"""
cvae_tcn.py — CVAE con encoder TCN (conv1D causal/dilatada) (Punto 5.4 · ablación de backbone)
==============================================================================================

El MISMO CVAE ganador del nb05 (prior aprendido, β=1, d_z=2) con UNA sola pieza cambiada:
el pasado del auto se resume con una PILA DE CONVOLUCIONES 1D CAUSALES Y DILATADAS (un TCN)
en vez de con una GRU (5.1) o con un MLP sobre la ventana aplanada (el base). Todo lo demás
(encoder de reconocimiento, decoder, prior aprendido, ELBO, β-annealing, early stopping,
predict, harness) queda IDÉNTICO, así que la fila MLP vs GRU vs TCN es la ablación de backbone
que pide la consigna 5.4: ¿el pasado conviene codificarlo aplanado, recurrente o convolucional?
Ref: Bai, Kolter & Koltun, "An Empirical Evaluation of Generic Convolutional and Recurrent
Networks for Sequence Modeling" (TCN), arXiv 2018. Explicación completa en `Preguntas/47`.

DISEÑO (idéntico a CVAE_GRU salvo `embed`)
    CVAE_TCN(CVAE) sobreescribe SOLO `_build_net`, con el MISMO CONTRATO que _CVAENet:
      atributos:  d_c, d_z, learned_prior, _beta
      métodos:    encode(y, c) -> (mu_q, logvar_q) ; reparametrize(mu, logvar) -> z
                  decode(z, c) -> y_hat ; prior_params(c) -> (mu_p, logvar_p)
                  forward(x=concat(c,y)) -> (y_hat, mu_q, logvar_q, mu_p, logvar_p)
    con `c` CRUDO (N, 26) en todos: la red embebe el pasado ADENTRO (método embed). La única
    diferencia con el GRU es `embed`: en vez de leer la secuencia con una GRU, la pasa por
    conv1d causales dilatadas y toma el último paso como resumen del pasado.

LA IDEA CENTRAL (el único cambio real vs GRU)
    c (26) = [ obs aplanada (20) | vel (2) | yaw (1) | tipo (3) ]
    obs -> reshape (N, 10, 2) -> transpose (N, 2, 10)          # conv1d espera (N, C_in, L)
        -> pila de conv1d CAUSALES DILATADAS (k=2, dil 1,2,4,8) -> (N, H_TCN, 10)
        -> tomar el ÚLTIMO paso [:, :, -1] (N, H_TCN)           # resume TODO el pasado (causal)
    c_emb = concat[ resumen | vel | yaw | tipo ]  (N, H_TCN + 6)
    y TODAS las cabezas (enc q, decoder, prior) consumen c_emb, igual que en el GRU.
    Con H_TCN=64 -> d_ctx=70, el MISMO que el GRU -> cabezas idénticas = mismo presupuesto.

QUÉ ES "CAUSAL" Y "DILATADA" (los dos ingredientes del TCN)
    · CAUSAL: la salida en el paso t depende solo de entradas <= t (nunca del futuro). Se logra
      padeando SOLO a la izquierda (k-1)*d y recortando el excedente de la derecha ("chomp").
      Sin esto, la conv miraría pasos futuros -> fuga temporal.
    · DILATADA: la conv saltea d-1 posiciones entre taps, así el campo receptivo crece
      EXPONENCIAL con la profundidad sin explotar los parámetros. Con k=2 y dilataciones
      1,2,4,8: campo receptivo = 1 + (k-1)*(1+2+4+8) = 16 >= 10 -> el último paso ve la ventana entera.

GOTCHAS (los del backbone convolucional)
    1. conv1d espera (N, C, L): hay que transponer obs (N, 10, 2) -> (N, 2, 10). Sin transponer,
       convolucionaría sobre las 2 coordenadas en vez de sobre el tiempo -> basura.
    2. CAUSALIDAD: padding (k-1)*d a la izquierda y recortar los últimos (k-1)*d de la salida
       (el "chomp"). Si no recortás, la longitud crece y metés futuro -> fuga temporal.
    3. El clamp de logvar a [-7,7] en encoder Y prior, IGUAL que el padre (cvae.py) y el GRU
       (13e961c). El encoder clampea para seguir idéntico al padre y que la comparación sea limpia.

CÓMO PROBARLO (igual que el GRU)
    1. Humo:  m = modelos.CVAE_TCN(seed=config.SEED); m.device="cpu"; m.net = m._build_net();
       m.predict(np.random.randn(50,26).astype("f4"), K=20) -> shape (50,20,20,2).
    2. Fit corto: 800 ventanas de train / 400 de val del fold 0 -> loss baja, sin NaN.
    3. Celda real (nb06 5.4): config ganadora (learned_prior=True, beta=1, d_z=2, warmup=10),
       evaluate_by_location 5-fold en val, cachear como "tcn"; comparar MLP vs GRU vs TCN.

DEPENDENCIAS: hereda de cvae.CVAE; torch perezoso adentro de _build_net; config.py.
"""

from src import config
from src.modelos.generativos.cvae import CVAE


class CVAE_TCN(CVAE):
    """CVAE con el pasado resumido por un TCN (conv1d causal dilatada) en vez de GRU/MLP; el resto, idéntico.

    ATRIBUTOS (además de los heredados de CVAE)
        self.hidden_tcn : int — nº de canales de las conv1d (el ancho del "resumen del pasado").
        self.kernel     : int — tamaño de kernel de cada conv (2 por defecto, estilo WaveNet).
    """

    def __init__(self, d_z=config.D_Z, hidden=config.HIDDEN, sigma_y=config.SIGMA_Y,
                 beta=config.BETA, learned_prior=False, warmup=10, hidden_tcn=64, kernel=2, seed=config.SEED):
        """Guarda hiperparámetros (los del padre + hidden_tcn, kernel); la red se arma en fit.

        RECIBE (los del padre, más)
            hidden_tcn : int — canales de las conv1d (64 -> mismo d_ctx=70 que el GRU = mismo presupuesto).
            kernel     : int — tamaño de kernel (2; con dilataciones 1,2,4,8 da campo receptivo 16 >= 10).
        """
        super().__init__(d_z=d_z, hidden=hidden, sigma_y=sigma_y, beta=beta,
                         learned_prior=learned_prior, warmup=warmup, seed=seed)
        self.hidden_tcn = hidden_tcn
        self.kernel = kernel

    # -------------------------------------------------------------------------
    # LO ÚNICO QUE CAMBIA vs el GRU: `embed` usa conv1d causales en vez de la GRU
    # -------------------------------------------------------------------------
    def _build_net(self):
        """Construye el nn.Module con el embed TCN. Mismo contrato que _CVAENet de cvae.py:
        forward(x=concat(c,y)) -> (y_hat, mu_q, logvar_q, mu_p, logvar_p). Devuelve la red en self.device.

        La única diferencia con _CVAENet/_CVAEGRUNet es `embed`: el pasado (obs) pasa por una pila de
        conv1d CAUSALES y DILATADAS y su último paso resume el pasado; ese resumen (dim hidden_tcn)
        reemplaza a las 20 coordenadas aplanadas. El resto (reparametrize, ELBO, clamp de logvar_q y
        logvar_p a [-7,7]) es idéntico al padre.
        """
        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)
        d_z, hidden, hidden_tcn, kernel, learned_prior = self.d_z, self.hidden, self.hidden_tcn, self.kernel, self.learned_prior
        d_c    = config.D_C            # 26
        d_y    = config.D_Y            # 40
        d_obs  = config.OBS * 2        # 20  (posiciones aplanadas dentro de c)
        d_rest = d_c - d_obs           # 6   (vel 2 + yaw 1 + tipo 3)
        d_ctx  = hidden_tcn + d_rest   # 70  el "c embebido" (mismo que el GRU -> cabezas idénticas)
        dilations = (1, 2, 4, 8)       # campo receptivo = 1 + (kernel-1)*sum(dil) = 16 >= OBS(10)

        class _CausalConv1d(nn.Module):
            """conv1d dilatada + padding izquierdo + recorte derecho (chomp) = convolución CAUSAL."""
            def __init__(self, c_in, c_out, k, d):
                super().__init__()
                self.chomp = (k - 1) * d                        # cuántos pasos padeamos a izq / recortamos a der
                self.conv = nn.Conv1d(c_in, c_out, k, dilation=d, padding=self.chomp)
                self.act = nn.ReLU()

            def forward(self, x):                               # x: (N, C_in, L)
                y = self.conv(x)                                # (N, C_out, L + chomp)
                if self.chomp:
                    y = y[:, :, :-self.chomp]                   # recorta la derecha -> (N, C_out, L), CAUSAL
                return self.act(y)

        class _CVAETCNNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.d_c, self.d_z, self.learned_prior = d_c, d_z, learned_prior
                self._beta = 1.0                                # lo pisa el trainer por época (annealing)

                chans = [2] + [hidden_tcn] * len(dilations)     # 2 (x,y) -> H -> H -> H -> H
                self.tcn = nn.Sequential(*[_CausalConv1d(chans[i], chans[i + 1], kernel, dilations[i])
                                           for i in range(len(dilations))])                 # embed del pasado
                self.enc = nn.Sequential(nn.Linear(d_y + d_ctx, hidden), nn.ReLU())         # q(z | y, c_emb)
                self.enc_mu = nn.Linear(hidden, d_z)
                self.enc_logvar = nn.Linear(hidden, d_z)
                self.dec = nn.Sequential(nn.Linear(d_z + d_ctx, hidden), nn.ReLU(),         # p(y | z, c_emb)
                                         nn.Linear(hidden, d_y))
                if learned_prior:                                # p(z | c_emb) aprendido (config final)
                    self.prior = nn.Sequential(nn.Linear(d_ctx, hidden), nn.ReLU())
                    self.prior_mu = nn.Linear(hidden, d_z)
                    self.prior_logvar = nn.Linear(hidden, d_z)

            def embed(self, c):                                  # EL CORAZÓN DEL MODELO (lo único nuevo vs GRU)
                obs = c[:, :d_obs].reshape(-1, config.OBS, 2)    # (N, 10, 2) la SECUENCIA
                x = obs.transpose(1, 2)                          # (N, 2, 10) conv1d quiere (N, C, L)
                x = self.tcn(x)                                  # (N, hidden_tcn, 10) causal, campo receptivo 16
                summary = x[:, :, -1]                            # (N, hidden_tcn) el último paso resume el pasado
                return torch.cat([summary, c[:, d_obs:]], dim=1) # (N, d_ctx) = [resumen | vel | yaw | tipo]

            def encode(self, y, c):
                cemb = self.embed(c)
                h = self.enc(torch.cat([y, cemb], dim=1))
                return self.enc_mu(h), self.enc_logvar(h).clamp(-7.0, 7.0)   # CLAMP idéntico al padre (13e961c)

            def reparametrize(self, mu, logvar):                 # idéntico al padre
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

            def forward(self, x):                                # x = concat(c, y) que arma fit()
                c, y = x[:, :self.d_c], x[:, self.d_c:]
                mu_q, logvar_q = self.encode(y, c)
                z = self.reparametrize(mu_q, logvar_q)
                y_hat = self.decode(z, c)
                mu_p, logvar_p = self.prior_params(c)
                return y_hat, mu_q, logvar_q, mu_p, logvar_p

        return _CVAETCNNet().to(self.device)

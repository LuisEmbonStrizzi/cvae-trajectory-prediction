"""
noise_ae.py — Autoencoder condicional con ruido (Punto 3 · aproximación progresiva 3/4)
=======================================================================================

TERCER paso, y el más cercano al CVAE: ya tiene su MISMA arquitectura
(encoder-decoder con un latente CONTINUO `z`) pero le falta la parte
probabilística. Un encoder comprime `(y, c) -> z`, un decoder reconstruye
`(z, c) -> ŷ`, y para generar variedad se inyecta RUIDO en `z`. No hay prior ni
término KL: es "el CVAE menos lo variacional".

QUÉ APORTA Y QUÉ LE FALTA (el eje de la progresión)
    (+) Latente CONTINUO y condicional: a diferencia de la MDN no fija un nº de
        modos; la diversidad sale de perturbar `z`. Y reúsa el encoder/decoder que
        después calca el CVAE.
    (−) NO hay prior muestreable ni regularización del latente. El encoder mapea cada
        `(y,c)` a DONDE QUIERE en el espacio de `z` (no a N(0,I)). Al PREDECIR no
        tenemos `y` (es lo que queremos predecir), así que hay que samplear `z` de
        algún lado: si sampleamos `z ~ N(0,I)`, el decoder nunca vio esa región →
        genera trayectorias incoherentes. **Esa es la tercera y última limitación:
        falta un objetivo que ALINEE el latente con un prior muestreable.** El CVAE
        lo resuelve agregando exactamente el término KL(q(z|y,c) ‖ N(0,I)).

CONTRATO (heredado de TrajectoryModel en ../base.py):
    fit(self, c, y, c_val=None, y_val=None) -> self   — entrena por reconstrucción (MSE), SIN KL.
    predict(self, c, K) -> np.ndarray (N, K, PRED=20, 2)  — decodifica K muestras de z (heurístico, ver arriba).

DEPENDENCIAS: numpy, torch ; config.py ; base.py (TrajectoryModel) ; trainer.py
(train_torch, EarlyStopping). torch perezoso dentro de los métodos.
"""

import numpy as np

from src import config
from src.modelos.base import TrajectoryModel, assert_pred_shape


class NoisyConditionalAE(TrajectoryModel):
    """Autoencoder condicional (encoder q:(y,c)->z determinista; decoder p:(z,c)->ŷ) con ruido en z.

    Mismo esqueleto encoder/decoder que el CVAE, pero entrenado SOLO por reconstrucción
    (sin KL). Sirve para mostrar que un latente continuo da el molde correcto, y que sin
    un prior regularizado el muestreo en test no funciona bien → puente directo al CVAE.

    ATRIBUTOS (se setean en fit; antes None)
        self.net     : torch.nn.Module — encoder + decoder (forward devuelve ŷ).
        self.history : dict            — train/val loss (de trainer.train_torch).
        self.device  : str.
    """

    def __init__(self, d_z=config.D_Z, hidden=config.HIDDEN, noise_std=0.5, seed=config.SEED):
        """Guarda hiperparámetros; red sin construir (se arma en fit).

        RECIBE
            d_z       : int   — dimensión del latente z (config.D_Z=8).
            hidden    : int   — ancho de encoder/decoder (config.HIDDEN=128).
            noise_std : float — desvío del ruido gaussiano que se suma a z (genera diversidad).
            seed      : int.
        DEVUELVE None.
        LÓGICA  1) super().__init__(); 2) guardar d_z/hidden/noise_std/seed;
                3) self.net=self.history=None; self.device=None.
        """
        super().__init__()
        self.d_z = d_z
        self.hidden = hidden
        self.noise_std = noise_std
        self.seed = seed
        self.net = None
        self.history = None
        self.device = None

    def _build_net(self):
        """Construye encoder (y,c)->z y decoder (z,c)->ŷ como un nn.Module. (torch perezoso)

        DEVUELVE
            torch.nn.Module en self.device. forward(x) con x=concat(c,y) (B, D_C+D_Y) devuelve ŷ (B, D_Y).

        LÓGICA (numerado)
            1) `import torch`, `import torch.nn as nn`; torch.manual_seed(self.seed).
            2) Subclase nn.Module con:
               - encoder: Linear(D_Y + D_C, hidden) -> ReLU -> Linear(hidden, d_z)        # (y,c) -> z
               - decoder: Linear(d_z + D_C, hidden) -> ReLU -> Linear(hidden, D_Y)        # (z,c) -> ŷ
            3) forward(x):
               a) separar c = x[:, :D_C], y = x[:, D_C:]   (el batch trae ambos; ver fit paso 3).
               b) z = encoder(concat(y, c)).
               c) RUIDO: z = z + self.noise_std * randn_like(z)   (solo en train; en eval se puede dejar igual).
               d) ŷ = decoder(concat(z, c)); return ŷ.
            4) net.to(self.device); return net.
            NOTA: guardá D_C/d_z como atributos del módulo para poder separar en forward y para predict.

        HERRAMIENTAS
            nn.Module, nn.Sequential/nn.Linear, torch.cat, torch.randn_like, Module.to.
        """
        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)
        D_C, D_Y, d_z, hidden, noise_std = config.D_C, config.D_Y, self.d_z, self.hidden, self.noise_std

        class _AENet(nn.Module):
            """encoder (y,c)->z, decoder (z,c)->ŷ. forward(x=[c|y]) reconstruye; decode(z,c) para predecir."""

            def __init__(self):
                super().__init__()
                self.D_C, self.d_z, self.noise_std = D_C, d_z, noise_std
                self.encoder = nn.Sequential(nn.Linear(D_Y + D_C, hidden), nn.ReLU(), nn.Linear(hidden, d_z))
                self.decoder = nn.Sequential(nn.Linear(d_z + D_C, hidden), nn.ReLU(), nn.Linear(hidden, D_Y))

            def decode(self, z, c):
                return self.decoder(torch.cat([z, c], dim=1))

            def forward(self, x):
                c, y = x[:, :self.D_C], x[:, self.D_C:]          # el batch trae [c|y] (el encoder necesita y)
                z = self.encoder(torch.cat([y, c], dim=1))
                if self.training:                                # ruido SOLO en train -> variedad
                    z = z + self.noise_std * torch.randn_like(z)
                return self.decode(z, c)

        return _AENet().to(self.device)

    def fit(self, c, y, c_val=None, y_val=None):
        """Entrena por RECONSTRUCCIÓN (MSE), sin KL. Early stopping con el val del fold.

        RECIBE
            c, y         : train ; c_val, y_val : val del fold (SIN FUGA; lo pasa el harness).
        DEVUELVE self.

        LÓGICA (numerado)
            1) `import torch`, TensorDataset/DataLoader; device; self.net=self._build_net().
            2) El batch debe llevar c Y y (el encoder necesita y). Armar x = concat([c, y], axis=1)
               para train y x_val = concat([c_val, y_val], axis=1); el target del loss sigue siendo y.
               → DataLoader de (x, y) (train shuffle=True) y (x_val, y_val) (shuffle=False), batch=config.BATCH.
            3) loss_fn = lambda y_hat, y_true: F.mse_loss(y_hat, y_true)   # SOLO reconstrucción, sin KL.
            4) self.history = trainer.train_torch(self.net, train_loader, val_loader, loss_fn,
                  epochs≈200, lr=config.LR, early_stopping=EarlyStopping(patience=10), seed=self.seed).
            5) self.net.eval(); return self.

        HERRAMIENTAS
            torch, np.concatenate (para x), TensorDataset/DataLoader, F.mse_loss, trainer.train_torch.
        """
        import torch
        import torch.nn.functional as F
        from src import trainer
        from src.trainer import EarlyStopping, TensorBatcher

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = self._build_net()
        if c_val is None:
            c_val, y_val = c, y

        def _xy(cc, yy):                                    # el encoder necesita [c|y]; tensores YA en GPU
            x = np.concatenate([cc, yy], axis=1)
            return (torch.as_tensor(x, dtype=torch.float32, device=self.device),
                    torch.as_tensor(yy, dtype=torch.float32, device=self.device))

        train_loader = TensorBatcher(*_xy(c, y), batch_size=config.BATCH, shuffle=True, seed=self.seed)
        val_loader = TensorBatcher(*_xy(c_val, y_val), batch_size=config.BATCH, shuffle=False, seed=self.seed)

        loss_fn = lambda y_hat, y_true: F.mse_loss(y_hat, y_true)   # SOLO reconstrucción, sin KL
        self.history = trainer.train_torch(
            self.net, train_loader, val_loader, loss_fn,
            epochs=200, lr=config.LR, early_stopping=EarlyStopping(patience=10, min_delta=0.0), seed=self.seed,
        )
        self.net.eval()
        return self

    def predict(self, c, K=config.K):
        """Decodifica K muestras de z para cada fila. SIN prior → muestreo heurístico (ver NOTA). MARCO-AGENTE.

        RECIBE  c : (N, 26) ; K : int.
        DEVUELVE np.ndarray (N, K, PRED, 2).

        LÓGICA (numerado)
            1) assert self.net is not None; self.net.eval(); `import torch`.
            2) c_t = tensor(c) en device; N = c.shape[0].
            3) Para k en 1..K: muestrear z_k ~ N(0, noise_std²·I) de dim (N, d_z) y decodificar:
               ŷ_k = decoder(concat(z_k, c_t))   # (N, 40).   (usar solo el DECODER; sin encoder, no hay y.)
            4) Apilar → (N, K, 40); numpy CPU; reshape (N, K, PRED, 2); assert_pred_shape; return.

        NOTA (la limitación, a propósito)
            Sampleamos z de una gaussiana porque NO tenemos `y` en test, pero el encoder nunca
            fue forzado a usar ese rango de z (no hay KL) → las muestras pueden salir pobres o
            incoherentes. Documentar esto en el notebook: es la evidencia empírica de que falta
            el prior, justo lo que agrega el CVAE.

        HERRAMIENTAS
            acceder al self.net.decoder, torch.randn, torch.cat, reshape, base.assert_pred_shape.
        """
        import torch

        assert self.net is not None, "llamá a fit(...) antes de predict(...)"
        self.net.eval()
        torch.manual_seed(self.seed)                        # muestreo reproducible
        c_t = torch.as_tensor(c, dtype=torch.float32, device=self.device)
        N = c_t.shape[0]
        outs = []
        with torch.no_grad():
            for _ in range(K):                              # SIN prior: sampleamos z ~ N(0, noise_std²·I) -> heurístico
                z = self.noise_std * torch.randn(N, self.net.d_z, device=self.device)
                outs.append(self.net.decode(z, c_t))        # solo el DECODER (en test no hay y)
        samples = torch.stack(outs, dim=1).cpu().numpy()    # (N, K, D_Y)
        out = samples.reshape(N, K, config.PRED, 2)         # (N, K, 20, 2) en MARCO-AGENTE
        assert_pred_shape(out, N, K)
        return out

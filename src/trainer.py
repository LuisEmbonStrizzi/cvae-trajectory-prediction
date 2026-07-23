"""
trainer.py — Entrenamiento genérico de los modelos torch
========================================================

RESPONSABILIDAD: el loop de entrenamiento compartido por todos los modelos por gradiente
(MLP, MDN, AE-ruido y la familia CVAE): batching en GPU sin overhead de DataLoader
(TensorBatcher), early stopping con restauración de los mejores pesos, y el schedule de
β-annealing que el CVAE inyecta por época. Los modelos definen su red y su pérdida; este
módulo solo itera.

CONTENIDO
  TensorBatcher(x, y, batch_size, shuffle, seed) — batches desde tensores ya en device
      (~1.5× más rápido por época que DataLoader para nuestros tamaños; medido en nb04).
  EarlyStopping(patience, min_delta)             — corta cuando la val-loss no mejora y
      restaura el state_dict de la mejor época (reusa el patrón del TP3).
  train_torch(...)                               — el loop: épocas, val por época, ES,
      hooks por época (β-annealing del CVAE), history para las curvas de aprendizaje.

DEPENDENCIAS: torch ; config.py.
"""

import random

import numpy as np
import torch

from src import config


def set_global_seed(seed=config.SEED):
    """Siembra numpy + torch (+ cudnn determinista) para reproducibilidad."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class EarlyStopping:
    """Corta el entrenamiento si val_loss no mejora en `patience` épocas; restaura los mejores pesos.

    Una mejora cuenta solo si baja MÁS de `min_delta`. Se guarda el mejor state_dict
    (en CPU) y se restaura al final con `restore(model)` para quedarse con la época
    de menor val_loss (no con la última).
    """

    def __init__(self, patience=10, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.best_epoch = -1
        self.num_bad = 0
        self.best_state = None
        self.should_stop = False

    def step(self, val_loss, model, epoch):
        """Registra la val_loss de la época; devuelve True si hay que cortar."""
        if val_loss < self.best - self.min_delta:
            self.best = val_loss
            self.best_epoch = epoch
            self.num_bad = 0
            self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            self.num_bad += 1
            if self.num_bad >= self.patience:
                self.should_stop = True
        return self.should_stop

    def restore(self, model):
        """Carga los mejores pesos guardados (los de la época con menor val_loss)."""
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


class TensorBatcher:
    """Minibatching RÁPIDO sobre tensores YA en GPU (sin el overhead del DataLoader de torch).

    El DataLoader de PyTorch agrega trabajo de Python por batch (colación, indexado, workers) que,
    con un modelo chico, DOMINA el tiempo y deja la GPU ociosa (~8% de uso). Acá los datos viven en
    GPU como un solo tensor y cada batch es un slice por índices → mucho más rápido para este proyecto.
    Re-iterable: cada `for xb, yb in batcher` re-baraja con un generador propio sembrado (reproducible).
    Interfaz compatible con el loop de train_torch (itera pares (xb, yb)).
    """

    def __init__(self, x, y, batch_size=config.BATCH, shuffle=True, seed=config.SEED):
        self.x, self.y, self.bs, self.shuffle = x, y, int(batch_size), shuffle
        self._g = torch.Generator(device=x.device); self._g.manual_seed(int(seed))

    def __len__(self):
        return (self.x.shape[0] + self.bs - 1) // self.bs

    def __iter__(self):
        n = self.x.shape[0]
        idx = (torch.randperm(n, generator=self._g, device=self.x.device)
               if self.shuffle else torch.arange(n, device=self.x.device))
        for i in range(0, n, self.bs):
            j = idx[i:i + self.bs]
            yield self.x[j], self.y[j]


def train_torch(model, train_loader, val_loader, loss_fn, *, epochs, lr=config.LR,
                scheduler_factory=None, grad_clip=None, early_stopping=None, beta_schedule=None,
                seed=config.SEED):
    """Loop de entrenamiento genérico (Adam) parametrizado por la pérdida.

    RECIBE
        model        : nn.Module, ya construido y en su device.
        train_loader : DataLoader de (x, y) de TRAIN.
        val_loader   : DataLoader de (x, y) de VALIDACIÓN (early stopping).
        loss_fn      : callable(out, y) -> escalar, donde out = model(x). Para el MLP
                       out = y_hat (B, D_Y); para el CVAE será una tupla y el loss_fn
                       desempaqueta + usa el beta de la época (ver beta_schedule).
        epochs       : int, tope de épocas (early stopping puede cortar antes).
        lr           : learning rate de Adam.
        scheduler_factory : opcional, callable(optimizer) -> scheduler de torch. Se construye
                       DENTRO sobre el MISMO Adam que entrena; si pasaras un scheduler ya armado
                       envolvería otro optimizador y su .step() no afectaría el LR real. .step()/época.
        grad_clip    : opcional, norma máx. de gradiente (clip_grad_norm_).
        early_stopping : opcional, EarlyStopping; corta y restaura los mejores pesos.
        beta_schedule  : opcional, lista/array de beta por época (CVAE KL-annealing);
                         se expone en model._beta para que loss_fn lo lea. None = sin uso.
        seed         : siembra global (shuffle del DataLoader, dropout).
    DEVUELVE
        history : dict con 'train_loss' y 'val_loss' (listas por época) y 'best_epoch'.

    INVARIANTE: model.train() en el paso de train (dropout activo), model.eval() en val
    (sin dropout, sin gradiente). Si hay early_stopping, al final se restauran los pesos
    de la mejor época (menor val_loss). Genérico: NO sabe de geometría ni del dataset.
    """
    set_global_seed(seed)
    device = next(model.parameters()).device
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    # el scheduler se construye DENTRO, sobre el MISMO Adam que entrena (si recibiéramos un
    # scheduler ya armado, envolvería otro optimizador y su .step() sería un no-op silencioso)
    scheduler = scheduler_factory(opt) if scheduler_factory is not None else None
    history = {"train_loss": [], "val_loss": [], "best_epoch": -1}

    for epoch in range(epochs):
        if beta_schedule is not None:
            model._beta = float(beta_schedule[min(epoch, len(beta_schedule) - 1)])

        model.train()
        tr_sum, tr_n = 0.0, 0                          # tr_sum acumula en GPU (tensor) -> 1 solo sync/época
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            tr_sum = tr_sum + loss.detach() * xb.size(0); tr_n += xb.size(0)   # SIN .item() por batch

        model.eval()
        va_sum, va_n = 0.0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                va_sum = va_sum + loss_fn(model(xb), yb).detach() * xb.size(0); va_n += xb.size(0)

        # media EXACTA del dataset; UN solo sync GPU->CPU por época (antes era uno POR BATCH -> lento)
        tr = float((tr_sum / tr_n).item()) if tr_n else float("nan")
        va = float((va_sum / va_n).item()) if va_n else float("nan")
        history["train_loss"].append(tr)
        history["val_loss"].append(va)

        if scheduler is not None:                 # .step() tras los opt.step() de la época (orden correcto)
            scheduler.step()
        if early_stopping is not None and early_stopping.step(va, model, epoch):
            break

    if early_stopping is not None:
        early_stopping.restore(model)
        history["best_epoch"] = early_stopping.best_epoch
    return history


def reparam_gradient_check(model, c1, y1, n_eps=256, h=1e-4, seed=config.SEED):
    """Verifica el gradiente del reparametrization trick contra diferencias finitas (consigna §4.2, estilo TP3).

    El truco escribe el muestreo como z = mu + sigma*eps con eps~N(0,I), justamente para que el gradiente
    pueda atravesar el muestreo y llegar al encoder. Para chequear que ese gradiente está bien calculado,
    comparamos el que da autograd A TRAVÉS del muestreo (el estimador reparametrizado) contra el que da una
    diferencia finita central de la MISMA expectativa: g(mu, logvar) = E_eps[f(z)] con f(z) = mean(z**2) y un
    banco de eps FIJO. Usamos esa f SUAVE a propósito, para aislar el muestreo: si pasáramos por el decoder, los
    quiebres de la ReLU ensuciarían la diferencia finita (gotcha clásico de gradient-checking) y taparían lo que
    queremos verificar, que es que el gradiente fluye por z = mu + sigma*eps hacia (mu, logvar). Como con eps fijo
    g es determinista y suave, los dos gradientes coinciden a precisión de máquina; si dieran distinto, el camino
    del gradiente por el muestreo estaría mal. Corre en CPU/float64 (sobre una copia del encoder, sin mutar el
    modelo) y no entrena nada: el reparam es correcto con cualquier peso.

    RECIBE
        model : CVAE con la API encode/decode/reparametrize; si .net no está construido, se arma con su seed.
        c1, y1: UNA ventana (arrays (1, D_C) y (1, D_Y)); el check se evalúa en ese punto.
        n_eps : tamaño del banco fijo de eps (no afecta la precisión del check, solo qué punto evaluamos).
        h     : paso de la diferencia finita central.
    DEVUELVE
        dict {grad_analitico, grad_fd (ambos sobre [mu | logvar]), d_z, max_abs_err, max_rel_err, ok}.
    """
    import copy

    if model.net is not None:
        net = copy.deepcopy(model.net)                     # copia: no tocamos el modelo del usuario
    else:
        model.device = "cpu"
        net = model._build_net()
    net = net.to("cpu").double().eval()
    d_z = model.d_z

    c_t = torch.as_tensor(np.asarray(c1, np.float64)).reshape(1, -1)
    y_t = torch.as_tensor(np.asarray(y1, np.float64)).reshape(1, -1)
    with torch.no_grad():
        mu0, logvar0 = net.encode(y_t, c_t)                # punto base (mu, logvar) que da el encoder
    eps = torch.randn(n_eps, d_z, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)  # banco FIJO

    def g_fn(mu, logvar):                                  # f(z)=mean(z**2): SUAVE, aísla el muestreo (sin los
        z = mu + torch.exp(0.5 * logvar) * eps             # quiebres de la ReLU del decoder, que ensucian la FD)
        return (z ** 2).mean()                             # reparam, broadcast (n_eps, d_z)

    mu_v = mu0.clone().detach().requires_grad_(True)       # gradiente ANALÍTICO (autograd por el muestreo)
    lv_v = logvar0.clone().detach().requires_grad_(True)
    g_fn(mu_v, lv_v).backward()
    grad_an = torch.cat([mu_v.grad.flatten(), lv_v.grad.flatten()]).numpy()

    base = torch.cat([mu0.flatten(), logvar0.flatten()]).clone()   # gradiente por DIFERENCIAS FINITAS (central)
    grad_fd = np.zeros(2 * d_z)
    with torch.no_grad():
        for i in range(2 * d_z):
            tp = base.clone(); tp[i] += h
            tm = base.clone(); tm[i] -= h
            gp = float(g_fn(tp[:d_z].reshape(1, -1), tp[d_z:].reshape(1, -1)))
            gm = float(g_fn(tm[:d_z].reshape(1, -1), tm[d_z:].reshape(1, -1)))
            grad_fd[i] = (gp - gm) / (2.0 * h)

    abs_err = np.abs(grad_an - grad_fd)
    rel = abs_err / (np.maximum(np.abs(grad_an), np.abs(grad_fd)) + 1e-12)
    return {"grad_analitico": grad_an, "grad_fd": grad_fd, "d_z": d_z,
            "max_abs_err": float(abs_err.max()), "max_rel_err": float(rel.max()),
            "ok": bool(rel.max() < 1e-5)}

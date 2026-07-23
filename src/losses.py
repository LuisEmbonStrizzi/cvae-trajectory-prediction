"""
losses.py — Pérdidas de los modelos generativos
===============================================

RESPONSABILIDAD: las piezas de las funciones objetivo que comparten los generativos del
Punto 3-4: la NLL gaussiana de la reconstrucción, la KL diagonal analítica entre gaussianas
(la del ELBO del CVAE), la NLL de la mezcla de la MDN (con log-sum-exp estable) y el
schedule del β-annealing. Los modelos las componen; acá viven las fórmulas con sus tests.

DEPENDENCIAS: torch ; config.py.
"""

import math

import torch


def mdn_nll(y, pi_logits, mu, log_sigma):
    """NLL de una mezcla de gaussianas DIAGONALES condicional (la pérdida de la MDN).

    Para cada ejemplo i, la red predice una mezcla de M gaussianas sobre el futuro y[D]:
    pesos pi(c) (softmax de pi_logits), medias mu(c) y escalas sigma(c)=exp(log_sigma).
    Devuelve  -mean_i log sum_m pi_m N(y_i; mu_im, diag sigma_im^2),  con log-sum-exp para estabilidad.

    RECIBE
        y         : (B, D)      futuro objetivo (marco-agente, D=40).
        pi_logits : (B, M)      logits de los pesos de mezcla (SIN softmax).
        mu        : (B, M, D)   medias por componente.
        log_sigma : (B, M, D)   log de las escalas por componente (ya recortado en la red).
    DEVUELVE
        escalar torch (media sobre el batch de la NLL).

    NOTA numérica
        Trabajamos en log: log_softmax para los pesos y logsumexp para la mezcla, así nunca
        exponenciamos la mezcla (que desbordaría). Es la receta estándar de MDN (Bishop, 1994).
    """
    log_pi = torch.log_softmax(pi_logits, dim=-1)                       # (B, M)
    z = (y.unsqueeze(1) - mu) * torch.exp(-log_sigma)                   # (B, M, D) = (y-mu)/sigma
    # log N(y|comp m) = sum_d [ -0.5 z^2 - log_sigma - 0.5 log(2π) ]
    comp_logprob = (-0.5 * z.pow(2) - log_sigma - 0.5 * math.log(2.0 * math.pi)).sum(dim=-1)   # (B, M)
    log_mix = torch.logsumexp(log_pi + comp_logprob, dim=-1)            # (B,)
    return -log_mix.mean()


# TODO (resto del contrato): kl_gaussian, nll_gaussian/laplace, elbo_loss, kl_per_dim,
# kl_annealing_schedule, free_bits. El CVAE hoy usa su ELBO inline en cvae.py.

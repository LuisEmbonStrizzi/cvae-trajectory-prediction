"""
cyra.py — Constant Yaw-Rate & Acceleration (modelo físico, inciso 2.2)
=====================================================================

QUÉ ES: el 2º "baseline determinístico" de la consigna (Punto 2 · inciso 2.2).
Modelo cinemático SIN entrenamiento: integra el movimiento del auto suponiendo
que en la ventana de predicción la VELOCIDAD ANGULAR (yaw rate, ω) y la
ACELERACIÓN LONGITUDINAL (a) se mantienen CONSTANTES. Es el escalón inmediato
por encima de Constant Velocity (CV, inciso 2.1): CV asume trayectoria recta a
rapidez fija; CYRA permite que el auto GIRE y FRENE/ACELERE de forma uniforme.

POR QUÉ MEJORA A CV EN CURVAS (la motivación de la escala de complejidad)
    CV propaga la última velocidad en línea recta: en una rotonda, donde el auto
    describe un arco, la predicción de CV se va por la TANGENTE y se separa cada
    vez más del arco real (error que crece ~cuadrático con el horizonte). CYRA,
    al arrastrar el yaw rate ω medido en la observación, CURVA la predicción
    siguiendo el giro; y al arrastrar la aceleración a, ajusta la rapidez (el auto
    que frena al entrar a la rotonda). En tramos rectos (ω≈0, a≈0) CYRA DEGENERA
    exactamente a CV, así que nunca debería ser peor: solo mejor donde hay curvatura.
    Aun así sigue siendo UNIMODAL y determinístico — no captura la bifurcación de
    intención (seguir vs. salir por un brazo), que es justamente lo que motiva el
    salto al CVAE más adelante en la escala.

CONTRATO (heredado de TrajectoryModel; idéntico para todos los modelos)
    predict(c, K) -> np.ndarray (N, K, PRED, 2)   en MARCO-AGENTE.
    Físico: NO entrena (hereda el fit() no-op de la base). La des-normalización
    al mundo (geometry.to_world) la hace quien evalúa, NO el modelo.

DEPENDENCIAS: numpy ; config.py ; base.py (TrajectoryModel, tile_to_k).
"""

import numpy as np

from src import config
from src.modelos.base import TrajectoryModel, tile_to_k


class ConstantYawRateAccel(TrajectoryModel):
    """Predicción física por integración con yaw rate y aceleración constantes.

    Es determinístico y unimodal: estima de la observación tres escalares por
    ventana —rapidez inicial v0, aceleración longitudinal a, yaw rate ω— e integra
    PRED pasos un movimiento de arco a rapidez linealmente variable. `predict`
    replica ese único futuro K veces (tile_to_k) para cumplir el contrato (N,K,PRED,2).

    No tiene estado entrenable: el __init__ de la base alcanza y `fit` es no-op.
    """

    def estimate_motion(self, c):
        """Estima por ventana los 3 escalares del modelo: v0, a, ω.

        RECIBE
            c : np.ndarray (N, 26)  — contexto en marco-agente (layout Opción A):
                  c[:, :20]   = pos_agente: las OBS=10 posiciones observadas
                                aplanadas; reconstruir con obs = c[:, :20].reshape(N, 10, 2).
                                La ÚLTIMA (obs[:, -1], el "ahora") es (0,0); la anterior es obs[:, -2].
                  c[:, 20:22] = vel_agente (vx, vy) en m/s, marco-agente (vx>0 = hacia adelante).
                  c[:, 22]    = yaw_rate en GRADOS/s.
                  c[:, 23:26] = one-hot tipo (car, truck, van)  — no se usa acá.
        DEVUELVE
            (v0, a, omega) : tupla de 3 arrays (N,)
                  v0    — rapidez inicial en t=ahora (m/s, >= 0).
                  a     — aceleración longitudinal (m/s^2; signo: + acelera, - frena).
                  omega — yaw rate en RADIANES/s (signo: + giro antihorario).

        LÓGICA  (numerada; tan concreta que se codea sin pensar el algoritmo)
            dt = 1.0 / config.FREQ_HZ          # 0.2 s (paso entre frames a 5 Hz)

            1) Reconstruir las posiciones observadas:
                   obs = c[:, :20].reshape(-1, config.OBS, 2)   # (N, 10, 2)
               (En marco-agente obs[:, -1] == (0,0) por construcción.)

            2) Rapidez inicial v0 (m/s):
               a) Tomar el vector velocidad del contexto: vxy = c[:, 20:22]   # (N, 2).
               b) v0 = norma euclídea por fila: v0 = np.linalg.norm(vxy, axis=1).  # (N,)
               (Alternativa robusta si vel_agente fuese ruidoso: rapidez de los
                últimos dos pasos = ||obs[:, -1] - obs[:, -2]|| / dt. Dejamos
                vel_agente como camino principal por consistencia con CV.)

            3) Aceleración longitudinal a (m/s^2)  — "cómo cambia la rapidez":
               a) Estimar la rapidez de pasos consecutivos sobre la observación:
                  diffs  = obs[:, 1:, :] - obs[:, :-1, :]            # (N, OBS-1, 2)
                  speeds = np.linalg.norm(diffs, axis=2) / dt        # (N, OBS-1) m/s
               b) Tomar la diferencia de rapidez entre el ÚLTIMO y el PENÚLTIMO
                  intervalo y pasarla a por-segundo:
                  a = (speeds[:, -1] - speeds[:, -2]) / dt           # (N,)
               (Usar solo los dos últimos intervalos: la aceleración "ahora" es
                la información causal más reciente. Si se prefiere menos ruido,
                ajustar una recta a speeds vs. tiempo y tomar la pendiente — pero
                eso es refinamiento, no el camino base.)

            4) Yaw rate ω (rad/s)  — "cuán rápido gira el heading":
               a) Camino principal: viene en el contexto en grados/s ->
                  omega = np.deg2rad(c[:, 22])                       # (N,)
               (Alternativa si no se confiara en c[:, 22]: derivar del cambio de
                heading entre los dos últimos pasos. El heading del paso k es
                np.arctan2(diffs[:, k, 1], diffs[:, k, 0]); omega = diferencia
                de heading consecutivos (envuelta a (-pi, pi] para evitar el salto
                +pi/-pi) dividida por dt. Camino secundario; usar c[:, 22] de base.)

            5) Devolver (v0, a, omega) como tres arrays (N,).

        HERRAMIENTAS
            reshape ; np.linalg.norm(..., axis=...) ; np.diff o resta con slicing ;
            np.deg2rad ; (alternativa) np.arctan2 + envoltura de ángulo.
        """
        dt = 1.0/config.FREQ_HZ
        obs = c[:, :20].reshape(-1, config.OBS, 2)
        #rapidez inicial
        vxy = c[:, 20:22]
        v0 = np.linalg.norm(vxy, axis=1) #rapidez en m/s de cada uno los n agentes

        #como cambia la rapidez
        diffs = obs[:, 1:, :] - obs[:, :-1, :] #vector desplazamiento
        speeds = np.linalg.norm(diffs, axis=2) / dt #norma euclidea del desplazamiento y la divido por dt. Esto es la rapidez media
        a = (speeds[:, -1] - speeds[:, -2]) / dt  #derivada discreta de la rapidez, uso los dos ultimos porque me interesa ahora

        #El yaw rate (velocidad angular) es qué tan rápido está rotando un agente sobre su eje vertical, es decir, qué tan rápido está cambiando su dirección de movimiento.
        omega = np.deg2rad(c[:, 22])

        return (v0, a, omega)
        

    def integrate(self, v0, a, omega):
        """Integra PRED pasos el movimiento de arco -> el único futuro en marco-agente.

        RECIBE
            v0    : np.ndarray (N,)  — rapidez inicial (m/s).
            a     : np.ndarray (N,)  — aceleración longitudinal (m/s^2).
            omega : np.ndarray (N,)  — yaw rate (rad/s).
        DEVUELVE
            fut : np.ndarray (N, PRED, 2)  — las PRED=20 posiciones futuras en
                  MARCO-AGENTE (el "ahora" está en (0,0) y el heading inicial
                  está alineado a +x, i.e. heading(t=ahora) = 0 rad).

        LÓGICA  (numerada; integración cinemática de arco a rapidez variable)
            dt = 1.0 / config.FREQ_HZ          # 0.2 s

            Idea: en marco-agente el heading arranca en 0 (mira a +x). Con ω y a
            constantes, en el instante t = k·dt (k = 1..PRED):
                heading_k = omega * (k * dt)             # gira uniforme desde 0
                speed_k   = v0 + a * (k * dt)            # rapidez lineal en t
            y la posición avanza un paso de longitud speed_k·dt en la dirección
            del heading vigente. Integramos discreto (suma de Euler hacia adelante):

            1) ks = np.arange(1, config.PRED + 1)        # (PRED,) -> 1..20
            2) t  = ks * dt                              # (PRED,) tiempos
            3) Para cada ventana (vectorizar con broadcasting (N,1) x (PRED,)):
                   heading = omega[:, None] * t[None, :]            # (N, PRED) rad
                   speed   = v0[:, None]   + a[:, None] * t[None, :] # (N, PRED) m/s
               (OJO: clipear speed a >= 0 con np.maximum(speed, 0) para que una
                aceleración negativa fuerte no "haga marcha atrás" físicamente
                absurda: el auto frena hasta detenerse, no retrocede.)
            4) Paso de avance en cada instante (vector desplazamiento):
                   step_len = speed * dt                            # (N, PRED)
                   dx = step_len * np.cos(heading)                  # (N, PRED)
                   dy = step_len * np.sin(heading)                  # (N, PRED)
            5) La posición es la suma ACUMULADA de los pasos (arranca en (0,0)):
                   x = np.cumsum(dx, axis=1)                        # (N, PRED)
                   y = np.cumsum(dy, axis=1)                        # (N, PRED)
               (cumsum del primer step ya da la posición en k=1; no sumamos el
                (0,0) inicial porque fut son las 20 posiciones FUTURAS, no incluye
                el "ahora".)
            6) Apilar en el eje de coordenadas:
                   fut = np.stack([x, y], axis=2)                   # (N, PRED, 2)
            7) Devolver fut.

        HERRAMIENTAS
            np.arange ; broadcasting con [:, None] / [None, :] ; np.cos / np.sin ;
            np.maximum (clip de speed) ; np.cumsum(axis=1) ; np.stack(axis=2).

        NOTA (degeneración a CV — el chequeo de cordura)
            Si omega == 0 y a == 0: heading_k = 0 -> dx = v0·dt, dy = 0 ->
            x = v0·dt·k, y = 0  ==  exactamente Constant Velocity en línea recta.
            Es el sanity check de que CYRA contiene a CV como caso particular.
        """
        dt = 1.0 / config.FREQ_HZ
        ks = np.arange(1, config.PRED + 1)
        t = ks * dt

        heading = omega[:, None] * t[None, :] #velocidad angular para cada agente i
        speed = v0[:, None] +  a[:, None] * t[None, :] #velocidad evaluada para cada agente i
        speed = np.maximum(0, speed)
        #desplazamiento vectorial en cada paso 
        step_len = speed * dt #distancia recorrida en ese intervalo
        dx = step_len * np.cos(heading) #componente x
        dy = step_len * np.sin(heading) #componente y

        # posicion acumulada de los pasos
        x = np.cumsum(dx, axis=1)
        y = np.cumsum(dy, axis=1)

        fut = np.stack([x, y], axis=2)

        return fut


    def predict(self, c, K=config.K):
        """Predicción del contrato congelado: K copias del único futuro físico.

        RECIBE
            c : np.ndarray (N, 26)  — contexto en marco-agente (ver estimate_motion).
            K : int                 — nº de modos a devolver (default config.K=20).
                                      Determinístico -> las K copias son idénticas.
        DEVUELVE
            np.ndarray (N, K, PRED, 2)  — en MARCO-AGENTE. Para cada ventana, el
            mismo arco integrado, replicado K veces (mode-averaging encubierto: un
            solo modo, no captura la multimodalidad de intención).

        LÓGICA  (numerada; orquesta los dos métodos de arriba + el helper de la base)
            1) v0, a, omega = self.estimate_motion(c)        # (N,), (N,), (N,)
            2) fut = self.integrate(v0, a, omega)            # (N, PRED, 2)
            3) return tile_to_k(fut, K)                      # (N, K, PRED, 2)
               (tile_to_k replica el eje de modos sin copiar de más; es el mismo
                helper que usa Constant Velocity, para que TODOS los deterministas
                devuelvan la forma exacta del contrato.)

        HERRAMIENTAS
            self.estimate_motion ; self.integrate ; tile_to_k (de base.py).

        ASSERTS sugeridos (al codear, para no romper el contrato aguas abajo)
            assert c.shape[1] == config.D_C
            out = ...
            assert out.shape == (c.shape[0], K, config.PRED, 2)
        """
        v0, a, omega = self.estimate_motion(c)
        fut = self.integrate(v0, a, omega)

        return tile_to_k(fut, K)


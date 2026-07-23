"""
plots.py — Figuras del EDA, el informe y el póster
==================================================

RESPONSABILIDAD: toda la generación de figuras del proyecto, en un solo lugar y con estilo
consistente. Recibe arrays ya en MUNDO (des-normalizados con geometry.to_world) o en marco-agente
según documenta cada función; no recomputa métricas ni entrena modelos. La regla editorial del
proyecto: cada figura del informe cierra una decisión ("por esto elegimos X"); si no, es
decorativa y no entra (límite de 4-5 figuras en 5 carillas IEEE).

ESTILO UNIFICADO
  aplicar_estilo()   — llama UNA vez en el setup del notebook: registra las tipografías del
                       póster (Inter / Space Grotesk / IBM Plex Mono, en informe/poster/fonts/)
                       y fija rcParams sobrios con la paleta validada del póster A-suizo.
  PALETA / SERIE / FAMILIA / EXITS — los colores del proyecto (ver el bloque de estilo).
  guardar(fig, nombre) — PNG 300 dpi (informe) + PDF vectorial (póster) en informe/figs/.

CONTENIDO (por bloque del EDA y por uso)
  Bloque 1 (multimodalidad): knn_multimodal_neighborhoods, plot_knn_fan, plot_dispersion_hist,
      multimodality_diagnostics, plot_multimodal_by_distance, plot_mode_averaging_gap.
  Bloque 2 (salidas): exit_fractions_per_track, plot_exit_rose.
  Bloques 3-8 y T2: plot_curvature_speed, plot_speed_by_phase, plot_roundabout_geometry,
      plot_location_balance, plot_split_diagram, plot_duration_hist, plot_filter_funnel,
      plot_velocity_colinearity, plot_corr_heatmap, y la cobertura temporal.
  Modelos y resultados: plot_cv_qualitative / plot_cyra_qualitative, plot_mlp_mode_averaging,
      plot_feature_importances, plot_cvae_roundabout, plot_minadek_vs_k, plot_kl_per_dim,
      plot_model_comparison, plot_secuencia_rotonda.

CONVENCIONES: títulos y etiquetas en español; colores por familia/maniobra desde la paleta única;
las figuras del informe/póster se regeneran en el notebook 10 con prefijo f10_.

DEPENDENCIAS: matplotlib (+ scikit-learn para k-NN/GMM donde aplica); config.py, geometry.py.
"""

import numpy as np
import matplotlib.pyplot as plt

from src import config


# =============================================================================
# Estilo unificado del proyecto (paleta del póster A-suizo + tipografías del repo)
# =============================================================================
# Paleta categórica VALIDADA (chequeo CVD del método de dataviz: ΔE adyacente mínimo 27,
# contraste ≥3:1 sobre blanco). El azul #2a5cf4 es el acento del póster; el resto se eligió
# para armonizar. El NEUTRO es solo para referencias (físicos, "sin salida"): nunca una serie
# protagonista sin etiqueta directa.
PALETA = {
    "azul":    "#2a5cf4",   # protagonista: CVAE / modelo final (el acento del póster)
    "ambar":   "#d97706",   # ML determinista
    "teal":    "#0f8a7a",   # generativos
    "violeta": "#6d5ae6",   # cuarta serie (candidatos / extras)
    "neutro":  "#66707c",   # referencias y "sin salida" (con etiqueta directa siempre)
    "tinta":   "#101319",   # texto principal (ink del póster)
    "gris":    "#b9c2cd",   # trazos secundarios (pasado observado, guías)
    "linea":   "#e3e6ea",   # hairlines / grillas
}
SERIE = [PALETA["azul"], PALETA["ambar"], PALETA["teal"], PALETA["violeta"], PALETA["neutro"]]
FAMILIA = {"CVAE": PALETA["azul"], "ML det.": PALETA["ambar"],
           "generativo": PALETA["teal"], "físico": PALETA["neutro"]}
EXITS = {0: PALETA["azul"], 1: PALETA["ambar"], 2: PALETA["teal"], 3: PALETA["violeta"], -1: PALETA["gris"]}


def aplicar_estilo():
    """Aplica el estilo visual unificado del proyecto (llamar UNA vez en el setup del notebook).

    Registra las tipografías del póster que viven en el repo (Inter para texto, Space Grotesk
    para títulos, IBM Plex Mono para números) y fija rcParams sobrios: sin spines superior/derecho,
    grilla hairline, ciclo de colores = SERIE. Si las fuentes no están (otra máquina), cae en
    silencio a la sans por defecto — el estilo degrada, no rompe.
    """
    from cycler import cycler
    from matplotlib import font_manager as fm
    fuentes = config.ROOT / "informe" / "poster" / "fonts"
    familia = ["DejaVu Sans"]
    if fuentes.exists():
        for f in ("Inter.ttf", "SpaceGrotesk.ttf", "IBMPlexMono-Regular.ttf"):
            if (fuentes / f).exists():
                fm.fontManager.addfont(str(fuentes / f))
        if any("Inter" in x.name for x in fm.fontManager.ttflist):
            familia = ["Inter", "DejaVu Sans"]
    plt.rcParams.update({
        "font.family": familia,
        "text.color": PALETA["tinta"], "axes.labelcolor": PALETA["tinta"],
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 10.5,
        "xtick.color": PALETA["neutro"], "ytick.color": PALETA["neutro"],
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "axes.edgecolor": PALETA["gris"], "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": PALETA["linea"], "grid.linewidth": 0.6,
        "axes.prop_cycle": cycler(color=SERIE),
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "legend.frameon": True, "legend.framealpha": 0.95, "legend.edgecolor": PALETA["linea"],
        "legend.fontsize": 9,
    })


def guardar(fig, nombre, figs_dir=None, dpi=300, pdf=True):
    """Guarda una figura en PNG (300 dpi, para el informe) y PDF (vectorial, para el póster)."""
    d = figs_dir if figs_dir is not None else (config.ROOT / "informe" / "figs")
    fig.savefig(d / f"{nombre}.png", dpi=dpi, bbox_inches="tight")
    if pdf:
        fig.savefig(d / f"{nombre}.pdf", bbox_inches="tight")
    return d / f"{nombre}.png"


# =============================================================================
# Bloque 1 — Multimodalidad (el corazón del EDA)
# =============================================================================

def knn_multimodal_neighborhoods(c, fut, meta, k=10, n_cand=5000, kbig=200, seed=0):
    """Busca vecindades MULTIMODALES en el espacio de c (k-NN CROSS-TRACK).

    Para una muestra de ventanas-candidatas busca sus vecinos más cercanos en c
    (contexto causal, solo observación) EXCLUYENDO los del mismo (recordingId,
    trackId) y mide la dispersión de los endpoints futuros.

    ⚠️ La exclusión same-track es CLAVE: con stride 5 las ventanas de un mismo
       track se solapan (29/30 puntos) → son casi duplicadas en c y tienen el
       MISMO futuro; si no se excluyen, enmascaran la multimodalidad real (mismo
       contexto, DISTINTO vehículo, futuros divergentes).

    RECIBE
        c    : (N, D_C)   contexto causal (se z-score internamente).
        fut  : (N, P, 2)  futuro en marco-agente (para los endpoints).
        meta : (N, >=2)   con columnas [recordingId, trackId, ...].
        k        : nº de vecinos cross-track por vecindad.
        n_cand   : nº de ventanas-candidatas a evaluar.
        kbig     : vecinos a pedir antes de filtrar same-track (kbig >> k).
        seed     : reproducibilidad del muestreo de candidatas.
    DEVUELVE
        dict con: disp (n_cand,) dispersión de endpoints por vecindad; ndist
        (n_cand,) distancia media en c; cand (n_cand,) índices candidatos;
        best (int) índice de la vecindad más multimodal (contextos parecidos,
        futuros dispersos); neighbors (k,) sus vecinos; frac_gt10/frac_gt20.
    """
    from sklearn.neighbors import NearestNeighbors
    c = np.asarray(c, float); fut = np.asarray(fut, float); meta = np.asarray(meta)
    N = len(c)
    cz = (c - c.mean(0)) / (c.std(0) + 1e-9)
    trackkey = meta[:, 0].astype(np.int64) * 100000 + meta[:, 1]
    nn = NearestNeighbors(n_neighbors=min(kbig, N)).fit(cz)
    rng = np.random.default_rng(seed)
    cand = rng.choice(N, size=min(n_cand, N), replace=False)
    cdist, cidx = nn.kneighbors(cz[cand])
    endp = fut[:, -1, :]
    disp = np.full(len(cand), np.nan)
    ndist = np.full(len(cand), np.nan)
    neigh = {}
    for i, qi in enumerate(cand):
        keep = trackkey[cidx[i]] != trackkey[qi]
        sel = cidx[i][keep][:k]
        if len(sel) < k:
            continue
        disp[i] = endp[sel].std(0).sum()
        ndist[i] = cdist[i][keep][:k].mean()
        neigh[i] = sel
    ok = ~np.isnan(disp)
    tight = ndist <= np.nanpercentile(ndist[ok], 40)     # contextos genuinamente parecidos
    pool = np.where(ok & tight)[0]
    best_i = int(pool[np.argmax(disp[pool])])
    return {
        "disp": disp, "ndist": ndist, "cand": cand,
        "best": int(cand[best_i]), "neighbors": neigh[best_i],
        "best_disp": float(disp[best_i]), "best_ndist": float(ndist[best_i]),
        "frac_gt10": float(np.mean(disp[~np.isnan(disp)] > 10)), "frac_gt20": float(np.mean(disp[~np.isnan(disp)] > 20)),
    }


def plot_knn_fan(obs, fut, query, neighbors, ax=None, title=None):
    """Abanico de multimodalidad (Bloque 1) + el PROMEDIO (mode-averaging).

    Contextos ~idénticos (de otros autos) cuyos futuros se abren en abanico hacia
    distintas salidas; el promedio L2 pasa por el medio y NO coincide con ninguno
    → prueba visual de por qué un baseline MSE colapsa a la media.

    RECIBE obs (N,10,2), fut (N,20,2) en marco-agente; query (int) y neighbors
    (k,) índices (de knn_multimodal_neighborhoods).
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5.2, 5.2))
    o = obs[query]
    ax.plot(o[:, 0], o[:, 1], "-o", color="black", lw=2.2, ms=3, label="observado (común)")
    for j in neighbors:
        f = np.vstack([o[-1], fut[j]])                   # pegar el "ahora" para continuidad
        ax.plot(f[:, 0], f[:, 1], "-", color=PALETA["azul"], alpha=0.5, lw=1.3)
    ax.plot([], [], "-", color=PALETA["azul"], alpha=0.6,
            label=f"{len(neighbors)} futuros reales (otros autos)")
    mean_f = np.vstack([o[-1], fut[neighbors].mean(0)])
    ax.plot(mean_f[:, 0], mean_f[:, 1], "--", color=PALETA["ambar"], lw=2.6,
            label="promedio → mode-averaging")
    ax.scatter([0], [0], c="black", zorder=5)
    ax.annotate("ahora (t=0)", (0, 0), textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.set_aspect("equal")
    ax.set_xlabel("x agente (m)"); ax.set_ylabel("y agente (m)")
    ax.set_title(title or "B1 · Multimodalidad: futuros en abanico (el promedio no es ninguno)",
                 fontsize=10)
    ax.legend(fontsize=8, loc="best")
    return ax


def plot_dispersion_hist(disp, thresholds=(10, 20), ax=None, pct=False):
    """Cuantifica B1: histograma de la dispersión de endpoints por vecindad cross-track.

    RECIBE disp (n_cand,) de knn_multimodal_neighborhoods (puede traer NaN).
    Marca los umbrales y el % de vecindades que los superan.
    Con pct=True el eje y pasa a porcentaje de vecindades (para el informe).
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5.2, 4))
    d = disp[~np.isnan(disp)]
    w = np.full(len(d), 100.0 / len(d)) if pct else None
    ax.hist(d, bins=40, color=PALETA["azul"], alpha=0.85, weights=w)
    for t in thresholds:
        ax.axvline(t, color=PALETA["ambar"], ls="--", lw=1.2)
        ax.text(t, ax.get_ylim()[1] * 0.95, f" {100*np.mean(d>t):.0f}% > {t} m",
                fontsize=8, rotation=90, va="top", ha="left", color=PALETA["ambar"])
    ax.set_xlabel("dispersión de endpoints entre vecinos (m)")
    ax.set_ylabel("% de vecindades" if pct else "nº de vecindades")
    ax.set_title("B1 · Cuánta multimodalidad hay (k-NN cross-track)", fontsize=10)
    return ax


def multimodality_diagnostics(c, fut, meta, frames, center, k=10, n_cand=8000, kbig=200, seed=0):
    """Diagnóstico de B1 para 'blindar' la multimodalidad. Por cada vecindad cross-track:
      - disp     : dispersión de endpoints (cuán multimodal es el contexto);
      - r_now    : distancia del 'ahora' al centro de la rotonda (DÓNDE vive la multimodalidad);
      - fde_mean : FDE de un predictor DETERMINISTA = media de los futuros vecinos;
      - minfde_k : minFDE_K = best-of-k contra el futuro real (proxy del predictor multimodal).
    El gap fde_mean − minfde_k, separado por subconjunto multimodal/unimodal, cuantifica el
    'premio' que captura un modelo generativo (mode-averaging gap).

    RECIBE c (N,D_C), fut (N,P,2), meta (N,>=2) con [recId,trackId,...];
           frames (N,3)=(origin_x,origin_y,theta); center (2,) centro de la rotonda (mundo).
    DEVUELVE dict con disp/r_now/fde_mean/minfde_k (n_cand,), cand, frac_gt10/frac_gt20.
    """
    from sklearn.neighbors import NearestNeighbors
    c = np.asarray(c, float); fut = np.asarray(fut, float); meta = np.asarray(meta)
    frames = np.asarray(frames, float); center = np.asarray(center, float)
    N = len(c)
    cz = (c - c.mean(0)) / (c.std(0) + 1e-9)
    trackkey = meta[:, 0].astype(np.int64) * 100000 + meta[:, 1]
    nn = NearestNeighbors(n_neighbors=min(kbig, N)).fit(cz)
    rng = np.random.default_rng(seed)
    cand = rng.choice(N, size=min(n_cand, N), replace=False)
    cdist, cidx = nn.kneighbors(cz[cand])
    endp = fut[:, -1, :]
    r_now = np.linalg.norm(frames[:, :2] - center, axis=1)
    disp = np.full(len(cand), np.nan)
    fde_mean = np.full(len(cand), np.nan)
    minfde_k = np.full(len(cand), np.nan)
    for i, qi in enumerate(cand):
        keep = trackkey[cidx[i]] != trackkey[qi]
        sel = cidx[i][keep][:k]
        if len(sel) < k:
            continue
        disp[i] = endp[sel].std(0).sum()
        mean_end = fut[sel].mean(0)[-1]                  # predicción determinista (media)
        true_end = fut[qi][-1]                           # futuro real del query
        fde_mean[i] = np.linalg.norm(true_end - mean_end)
        minfde_k[i] = np.linalg.norm(endp[sel] - true_end, axis=1).min()
    return {"disp": disp, "r_now": r_now[cand], "fde_mean": fde_mean, "minfde_k": minfde_k,
            "cand": cand, "frac_gt10": float(np.mean(disp[~np.isnan(disp)] > 10)),
            "frac_gt20": float(np.mean(disp[~np.isnan(disp)] > 20))}


def plot_multimodal_by_distance(disp, r_now, r_ring, thresh=10, ax=None):
    """Chequeo 1 (blindaje): % de vecindades multimodales vs distancia al centro (en r_ring).
    Muestra que la multimodalidad NO es uniforme: es mayor mientras el auto circula sobre/dentro
    del anillo (decisión de salida abierta) y cae una vez que se compromete a un brazo.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 4.6))
    ok = ~np.isnan(disp)
    ratio = r_now[ok] / r_ring
    dd = disp[ok]
    bins = np.linspace(0, 2.5, 13)
    idx = np.digitize(ratio, bins)
    xs, ys = [], []
    for b in range(1, len(bins)):
        m = idx == b
        if m.sum() >= 30:
            xs.append((bins[b - 1] + bins[b]) / 2)
            ys.append(100 * np.mean(dd[m] > thresh))
    ax.plot(xs, ys, "-o", color=PALETA["azul"])
    ax.axvspan(0, 1.0, color="orange", alpha=0.12, label="r ≤ anillo (circulando, decisión viva)")
    ax.axvline(1.0, color="gray", ls=":", lw=1)
    ax.set_xlabel("distancia al centro / radio del anillo")
    ax.set_ylabel(f"% vecindades multimodales (>{thresh} m)")
    ax.set_title("B1 · la multimodalidad es mayor donde la decisión sigue abierta", fontsize=10)
    ax.legend(fontsize=8)
    return ax


def plot_mode_averaging_gap(disp, fde_mean, minfde_k, hi=10, lo=5, ax=None):
    """Chequeo 2 (blindaje): FDE de un predictor-PROMEDIO vs minFDE_K (best-of-K), por subconjunto.
    El gap (grande en multimodal, chico en unimodal) es el 'premio' que captura el modelo generativo.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 4.6))
    ok = ~np.isnan(disp)
    mm, uni = ok & (disp > hi), ok & (disp < lo)
    med = lambda a, m: float(np.median(a[m]))
    mean_vals = [med(fde_mean, mm), med(fde_mean, uni)]
    mink_vals = [med(minfde_k, mm), med(minfde_k, uni)]
    x = np.arange(2); w = 0.35
    ax.bar(x - w / 2, mean_vals, w, label="FDE predictor-promedio", color=PALETA["ambar"])
    ax.bar(x + w / 2, mink_vals, w, label="minFDE_K (best-of-K)", color="tab:green")
    for xi, (a, b) in enumerate(zip(mean_vals, mink_vals)):
        ax.text(xi, max(a, b) + 0.1, f"gap {a - b:.1f} m", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"multimodal\n(>{hi} m)", f"unimodal\n(<{lo} m)"])
    ax.set_ylabel("FDE mediano (m)")
    ax.set_title("B1 · el premio del modelo multimodal (gap de mode-averaging)", fontsize=10)
    ax.legend(fontsize=8)
    return ax


# =============================================================================
# Bloque 2 — exit_id por rotonda (distribución de salidas)
# =============================================================================

def exit_fractions_per_track(meta):
    """Distribución de exit_id por rotonda, contada por TRACK (no por ventana).

    Cada track aporta UNA salida; contar por ventana inflaría los tracks largos.
    RECIBE meta (N,5) = [recId, trackId, locId, exit_id, frame0].
    DEVUELVE (ids, fracs): exit_ids presentes (orden creciente, sin el -1 de 'sin salida')
    y la fracción de tracks que sale por cada uno.
    """
    meta = np.asarray(meta)
    key = meta[:, 0].astype(np.int64) * 100000 + meta[:, 1]     # (recId, trackId) único
    _, first = np.unique(key, return_index=True)                # 1 fila por track
    eid = meta[first, 3]
    eid = eid[eid >= 0]                                          # descartar 'sin salida' (-1)
    ids, counts = np.unique(eid, return_counts=True)
    return ids, counts / counts.sum()


def plot_exit_rose(arm_angles_deg, fracs, title=None, ax=None, minor=0.05):
    """Rosa polar de salidas. Dibuja TODOS los brazos del mapa en su ÁNGULO real (con una línea
    guía gris, para que se vean aunque no se usen) y, encima, una barra de altura = fracción de
    autos que sale por ese brazo. Rojo = brazo minoritario (<minor). Un brazo casi sin uso (~0 %)
    se marca con un punto + etiqueta "~0%" (su barra mediría casi cero y no se vería).

    RECIBE arm_angles_deg (n_arms,) TODOS los brazos del mapa; fracs (n_arms,) alineado
    (fracción por brazo, 0 si no se usa).
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(4.2, 4.2), subplot_kw={"projection": "polar"})
    th = np.radians(np.asarray(arm_angles_deg, float))
    fr = np.asarray(fracs, float)
    top = max(float(fr.max()), 0.05)
    for t in th:                                              # línea guía por brazo (se ven TODOS)
        ax.plot([t, t], [0, top], color="0.8", lw=1, zorder=0)
    for t, f in zip(th, fr):
        if f >= 0.01:
            ax.bar(t, f, width=0.45, color=(PALETA["ambar"] if f < minor else PALETA["azul"]),
                   alpha=0.85, edgecolor="black", linewidth=0.5, zorder=2)
            ax.text(t, f + 0.02, f"{100*f:.0f}%", ha="center", fontsize=8)
        else:                                                 # brazo del mapa casi sin uso
            ax.plot(t, 0.0, "o", color="0.5", ms=5, zorder=3)
            ax.text(t, top * 0.55, "~0%", ha="center", fontsize=7, color="0.4")
    ax.set_theta_zero_location("E"); ax.set_theta_direction(1)
    ax.set_rlabel_position(135)
    if title:
        ax.set_title(title, fontsize=10, pad=15)
    return ax


# =============================================================================
# Bloque 5 — Desbalance por rotonda + diagrama del split
# =============================================================================

def plot_location_balance(recs, tracks, windows, names=("loc0", "loc1", "loc2"), ax=None):
    """Barras 100 % apiladas del desbalance por rotonda (grabaciones / vehículos / ventanas).
    Cada fila suma 100 %: muestra de un vistazo que loc0 concentra ~95 % de todo.
    RECIBE recs/tracks/windows: 3 listas (conteo por location, en orden names).
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 3))
    rows = [("grabaciones", np.array(recs, float)),
            ("vehículos (tracks)", np.array(tracks, float)),
            ("ventanas", np.array(windows, float))]
    colors = [PALETA["azul"], "tab:orange", "tab:green"]
    for yi, (label, vals) in enumerate(rows):
        pct = 100 * vals / vals.sum()
        left = 0.0
        for k, (p, c) in enumerate(zip(pct, colors)):
            ax.barh(yi, p, left=left, color=c, edgecolor="white")
            if p > 4:
                ax.text(left + p / 2, yi, f"{names[k]}\n{p:.0f}%", ha="center", va="center",
                        fontsize=8, color="white")
            left += p
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 100); ax.set_xlabel("% del total")
    ax.set_title("Desbalance por rotonda: loc0 concentra ~95 %", fontsize=10)
    ax.invert_yaxis()
    return ax


def plot_split_diagram(split, loc0_recs, ax=None):
    """Diagrama del split K-fold por grabación sobre loc0 (filas = folds, columnas = grabaciones).
    Cada celda = rol de esa grabación en ese fold: train / val / test. loc1/loc2 (zero-shot) van
    como nota: nunca entran a train.
    RECIBE split (de group_kfold_by_recording); loc0_recs (lista de recIds de loc0, ordenada).
    """
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 3))
    recs = list(loc0_recs)
    pos = {r: i for i, r in enumerate(recs)}
    K = len(split["folds"])
    M = np.zeros((K, len(recs)), int)                 # 0=train
    for f, fold in enumerate(split["folds"]):
        for r in fold["val"]:
            M[f, pos[r]] = 1                          # 1=val
        for r in fold["test"]:
            M[f, pos[r]] = 2                          # 2=test
    ax.imshow(M, cmap=ListedColormap(["#dddddd", "tab:orange", PALETA["azul"]]),
              vmin=0, vmax=2, aspect="auto")
    ax.set_xticks(range(len(recs))); ax.set_xticklabels(recs, fontsize=7)
    ax.set_yticks(range(K)); ax.set_yticklabels([f"fold {i}" for i in range(K)])
    ax.set_xlabel("grabación de loc0 (recordingId)")
    ax.legend(handles=[Patch(color="#dddddd", label="train"),
                       Patch(color="tab:orange", label="val (early-stopping)"),
                       Patch(color=PALETA["azul"], label="test")],
              ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.32), fontsize=8, frameon=False)
    zs = list(split["zeroshot_loc1"]) + list(split["zeroshot_loc2"])
    ax.set_title(f"K-fold (K={K}) por grabación sobre loc0   ·   loc1/loc2 (rec {zs}) = zero-shot",
                 fontsize=9, pad=26)
    return ax


# =============================================================================
# Bloque 4 — Geometría de las rotondas (densidad + lane graph)
# =============================================================================

def plot_roundabout_geometry(positions, map_points, center, title=None, ax=None, bins=120):
    """Geometría de una rotonda: heatmap de densidad de posiciones + lane graph del mapa
    superpuesto, todo en marco-MUNDO (ya alineados por el offset = xUtmOrigin).

    positions (M,2): posiciones de los vehículos en mundo (p.ej. el 'ahora' de cada ventana).
    map_points (P,2): nube del lane graph (de load_map_points). center (2,): centro del anillo.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(4.6, 4.6))
    ax.hist2d(positions[:, 0], positions[:, 1], bins=bins, cmap="magma", cmin=1)
    ax.scatter(map_points[:, 0], map_points[:, 1], s=3, c="deepskyblue", alpha=0.45,
               label="lane graph (mapa)")
    ax.scatter([center[0]], [center[1]], c="red", marker="+", s=90, label="centro")
    ax.set_aspect("equal")
    ax.set_xlabel("x mundo (m)"); ax.set_ylabel("y mundo (m)")
    if title:
        ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="upper right")
    return ax


# =============================================================================
# Bloque 3 — Cinemática por maniobra
# =============================================================================

def plot_curvature_speed(speed, curv, ax=None, kmax=0.3):
    """Curvatura |dθ/ds| (1/m) vs velocidad (m/s), hexbin en escala log. El envoltorio
    triangular (sin puntos arriba-derecha) muestra que no se gira cerrado a alta velocidad."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.hexbin(speed, np.clip(curv, 0, kmax), gridsize=40, cmap="viridis", bins="log", mincnt=1)
    ax.set_xlabel("velocidad (m/s)"); ax.set_ylabel("curvatura |dθ/ds| (1/m)")
    ax.set_title("Giros cerrados solo a baja velocidad", fontsize=10)
    return ax


def plot_speed_by_phase(speed, phase, ax=None, order=("entrar", "circular", "salir")):
    """Violines de velocidad por fase de la maniobra (entrar / circular / salir)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.violinplot([speed[phase == p] for p in order], showmedians=True)
    ax.set_xticks(range(1, len(order) + 1)); ax.set_xticklabels(list(order))
    ax.set_ylabel("velocidad (m/s)")
    ax.set_title("Velocidad por fase de la maniobra", fontsize=10)
    return ax


# =============================================================================
# Bloque 8 — Duración de tracks + embudo de filtros
# =============================================================================

def plot_duration_hist(durations_s, cap_s=40.0, clip_s=80.0, ax=None):
    """Histograma de duración de tracks (s, escala log en y) con la línea del cap de duración.
    La cola larga (recortada a clip_s para que se vea el grueso) justifica el cap."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 4.4))
    d = np.asarray(durations_s, float)
    ax.hist(np.clip(d, 0, clip_s), bins=60, color=PALETA["azul"])
    ax.axvline(cap_s, color=PALETA["ambar"], ls="--", label=f"cap {cap_s:.0f} s")
    ax.set_yscale("log")
    ax.set_xlabel("duración del track (s)"); ax.set_ylabel("nº de tracks (log)")
    ax.legend()
    ax.set_title(f"Duración (recortada a {clip_s:.0f} s; cola real hasta {d.max()/60:.0f} min)",
                 fontsize=10)
    return ax


def plot_filter_funnel(funnel, stages, ax=None):
    """Embudo de filtros por rotonda (escala log): nº de tracks que sobrevive a cada etapa.
    funnel: dict loc -> lista de conteos por etapa; stages: nombres de las etapas."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 4.4))
    x = np.arange(len(stages)); n = len(funnel); w = 0.8 / max(n, 1)
    for i, (loc, counts) in enumerate(sorted(funnel.items())):
        ax.bar(x + (i - (n - 1) / 2) * w, counts, w, label=f"loc{loc}")
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(stages, fontsize=8, rotation=12)
    ax.set_ylabel("nº de tracks (log)"); ax.legend()
    ax.set_title("Embudo de filtros por rotonda", fontsize=10)
    return ax


# =============================================================================
# T2 — Colinealidad de las velocidades (auditoría, inciso 1.6)
# =============================================================================

def plot_velocity_colinearity(lon_d, lat_d, lon_r, lat_r, max_err=None, ax=None, n=8000):
    """Scatter: velocidades lon/lat del dataset vs las recomputadas rotando (xVel,yVel) por el
    heading. Caen sobre y=x -> las 4 columnas de velocidad son 2 grados de libertad (redundantes)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.2, 4.6))
    lon_d = np.asarray(lon_d, float); lat_d = np.asarray(lat_d, float)
    lon_r = np.asarray(lon_r, float); lat_r = np.asarray(lat_r, float)
    idx = np.random.default_rng(0).choice(len(lon_d), size=min(n, len(lon_d)), replace=False)
    ax.scatter(lon_d[idx], lon_r[idx], s=3, alpha=0.3, label="longitudinal")
    ax.scatter(lat_d[idx], lat_r[idx], s=3, alpha=0.3, label="lateral")
    lo = float(min(lon_r[idx].min(), lat_r[idx].min())); hi = float(max(lon_r[idx].max(), lat_r[idx].max()))
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="y = x")
    ax.set_xlabel("dataset (lon/lat velocity)"); ax.set_ylabel("recomputado: (xVel,yVel) rotada por heading")
    t = "lon/lat = x/y rotadas por heading" + (f" (err máx {max_err:.0e})" if max_err is not None else "")
    ax.set_title(t, fontsize=10); ax.legend(fontsize=8)
    return ax


def plot_corr_heatmap(corr, labels, ax=None, title=None):
    """Heatmap de una matriz de correlación (de -1 a 1)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(np.asarray(corr, float), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=7)
    if title:
        ax.set_title(title, fontsize=10)
    ax.figure.colorbar(im, ax=ax, fraction=0.046)
    return ax


# =============================================================================
# Bloque 6 — Cobertura temporal (apéndice)
# =============================================================================

_LOC_COLORS = {0: PALETA["azul"], 1: "tab:orange", 2: "tab:green"}


def plot_temporal_coverage(loc, wd, hour, ax=None, wd_vals=(1, 2, 3),
                           wd_names=("martes", "miércoles", "jueves"), band=(9, 16)):
    """Cobertura temporal: día de semana (x) por hora de inicio (y), un punto por grabación,
    coloreado por location. La banda gris marca la franja diurna-laborable de validez."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 4.4))
    loc = np.asarray(loc); wd = np.asarray(wd, float); hour = np.asarray(hour, float)
    rng = np.random.default_rng(0)
    ax.axhspan(band[0], band[1], color="gray", alpha=0.08)
    for L in np.unique(loc):
        m = loc == L
        ax.scatter(wd[m] + rng.uniform(-0.12, 0.12, int(m.sum())), hour[m], s=40, alpha=0.75,
                   color=_LOC_COLORS.get(int(L), "gray"), label=f"loc{int(L)}")
    ax.set_xticks(list(wd_vals)); ax.set_xticklabels(list(wd_names))
    ax.set_ylabel("hora de inicio")
    ax.set_title("Cobertura temporal: día × hora", fontsize=10); ax.legend(fontsize=8)
    return ax


def plot_traffic_rate(loc, rate, ax=None):
    """Tasa de tráfico (vehículos por minuto) por grabación, agrupada por location."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 4.4))
    loc = np.asarray(loc); rate = np.asarray(rate, float)
    for L in np.unique(loc):
        m = loc == L
        ax.scatter([int(L)] * int(m.sum()), rate[m], s=30, alpha=0.6, color=_LOC_COLORS.get(int(L), "gray"))
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["loc0", "loc1", "loc2"])
    ax.set_ylabel("vehículos por minuto")
    ax.set_title("Tasa de tráfico por grabación", fontsize=10)
    return ax


# =============================================================================
# Bloque 7 — Interacción social (STRETCH)
# =============================================================================

def plot_yield_by_occupancy(occ, spd, ax=None,
                            bins=((0, 0), (1, 2), (3, 4), (5, 99)), labels=("0", "1-2", "3-4", "5+")):
    """B7: velocidad de entrada por nivel de ocupación del anillo (violines). Si la velocidad baja
    al aumentar la ocupación, hay un efecto social de ceder el paso (que el modelo single-agent no ve)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4.4))
    occ = np.asarray(occ); spd = np.asarray(spd, float)
    groups, labs = [], []
    for (lo, hi), lab in zip(bins, labels):
        g = spd[(occ >= lo) & (occ <= hi)]
        if len(g) > 10:
            groups.append(g); labs.append(lab)
    ax.violinplot(groups, showmedians=True)
    ax.set_xticks(range(1, len(labs) + 1)); ax.set_xticklabels(labs)
    ax.set_xlabel("vehículos en el anillo (ocupación)"); ax.set_ylabel("velocidad de entrada (m/s)")
    corr = float(np.corrcoef(occ, spd)[0, 1])
    ax.set_title(f"¿ceden el paso? (corr ocupación-velocidad {corr:.2f})", fontsize=10)
    return ax


# =============================================================================
# Punto 2 — Inspección cualitativa del mode-averaging (MLP-MSE)
# =============================================================================

def plot_mlp_mode_averaging(obs, real_fut, pred_fut, ax=None, pred_fut2=None, labels=None):
    """Mode-averaging del MLP-MSE sobre una vecindad multimodal (en marco-agente).

    Sobre ventanas con contexto `c` parecido pero futuros que se BIFURCAN, superpone
    los futuros REALES (que se abren en abanico) y las PREDICCIONES del MLP (que
    colapsan hacia el promedio condicional, "apuntando al centro"). Es la evidencia
    visual de por qué un regresor unimodal no alcanza y motiva el CVAE.
    Todo en marco-agente: el "ahora" en (0,0), heading inicial sobre +x.

    RECIBE
        obs      : (M, OBS, 2) observaciones de las M ventanas vecinas.
        real_fut : (M, PRED, 2) futuros reales (la rama que tomó cada auto).
        pred_fut : (M, PRED, 2) predicción del MLP para cada ventana.
        ax       : matplotlib Axes | None.
        pred_fut2 : (M, PRED, 2) | None  — 2ª predicción a superponer (p.ej. L1) para comparar dos pérdidas.
        labels   : (str, str) | None     — rótulos de pred_fut y pred_fut2 (def. "predicción MLP-MSE"/"...L1").
    DEVUELVE
        ax.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 6))
    obs = np.asarray(obs); real_fut = np.asarray(real_fut); pred_fut = np.asarray(pred_fut)
    pred_fut2 = None if pred_fut2 is None else np.asarray(pred_fut2)
    lab0 = "predicción MLP-MSE" if labels is None else labels[0]
    lab1 = "predicción MLP-L1" if labels is None else labels[1]

    for i in range(len(obs)):
        ax.plot(obs[i, :, 0], obs[i, :, 1], color="0.8", lw=1.0, zorder=1)            # pasado observado (faint)
        rf = np.vstack([obs[i, -1], real_fut[i]])                                     # conectar al "ahora"
        ax.plot(rf[:, 0], rf[:, 1], color=PALETA["azul"], lw=1.3, alpha=0.55, zorder=2,
                label="futuro real (se bifurca)" if i == 0 else None)
        pf = np.vstack([obs[i, -1], pred_fut[i]])
        ax.plot(pf[:, 0], pf[:, 1], color=PALETA["ambar"], lw=1.3, ls="--", alpha=0.85, zorder=3,
                label=lab0 if i == 0 else None)
        if pred_fut2 is not None:                                                     # 2ª predicción (p.ej. L1) superpuesta
            pf2 = np.vstack([obs[i, -1], pred_fut2[i]])
            ax.plot(pf2[:, 0], pf2[:, 1], color=PALETA["violeta"], lw=1.5, ls=":", alpha=0.95, zorder=4,
                    label=lab1 if i == 0 else None)

    mean_real = real_fut.mean(axis=0)                                                 # el promedio = la "isla"
    ax.plot(mean_real[:, 0], mean_real[:, 1], color="black", lw=2.4, zorder=4,
            label="promedio de los futuros reales")
    ax.scatter([0], [0], c="black", s=45, zorder=5, label="ahora (t=0)")

    disp_real = float(np.linalg.norm(real_fut[:, -1] - real_fut[:, -1].mean(0), axis=1).mean())
    disp_pred = float(np.linalg.norm(pred_fut[:, -1] - pred_fut[:, -1].mean(0), axis=1).mean())
    ax.set_aspect("equal", "box")
    ax.set_xlabel("x agente [m]"); ax.set_ylabel("y agente [m]")
    if pred_fut2 is None:
        ax.set_title("Mode-averaging del MLP-MSE\n"
                     f"dispersión del punto final: real {disp_real:.1f} m  vs  predicción {disp_pred:.1f} m",
                     fontsize=10)
    else:
        d12 = float(np.linalg.norm(pred_fut[:, -1] - pred_fut2[:, -1], axis=1).mean())
        ax.set_title(f"{lab0} vs {lab1}: ambas colapsan a un único futuro\n"
                     f"distancia entre sus predicciones: {d12:.2f} m  ·  abanico real: {disp_real:.1f} m",
                     fontsize=10)
    ax.legend(loc="best", fontsize=8)
    return ax


def plot_feature_importances(names, importances, ax=None, title="Importancia de variables"):
    """Barras horizontales de importancia de variables (p.ej. Gini de un Random Forest).

    RECIBE
        names       : lista[str] (F,)   — nombres de las features.
        importances : np.ndarray (F,)   — importancia de cada una (suman ~1).
        ax          : matplotlib Axes | None.
        title       : str.
    DEVUELVE
        ax.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 4.2))
    names = np.asarray(names); importances = np.asarray(importances, float)
    order = np.argsort(importances)                                   # ascendente → la más alta arriba
    ax.barh(names[order], importances[order], color="tab:green", alpha=0.85)
    for i, v in enumerate(importances[order]):
        ax.text(v, i, f" {v:.2f}", va="center", fontsize=8)
    ax.set_xlabel("importancia (reducción de impureza)")
    ax.set_title(title, fontsize=10)
    ax.margins(x=0.12)
    return ax


def plot_model_comparison(rows, title="Comparativa de modelos — loc0-val (5-fold, media±desvío)"):
    """Comparativa de TODOS los modelos en loc0-val: 2 paneles (minADE$_K$, minFDE$_K$).

    Barras horizontales con el desvío entre folds, coloreadas por familia y ordenadas por minADE
    (mejor arriba). Es la figura maestra de la escala: físicos → ML deterministas → generativos → CVAE.
    TODOS deben venir medidos en el MISMO subconjunto (loc0-val) para que la comparación sea justa
    y no toque el test (reservado al nb08).

    RECIBE
        rows : lista de dict con keys 'modelo', 'familia' ('físico'|'ML det.'|'generativo'|'CVAE'),
               'minADE', 'minADE_std', 'minFDE', 'minFDE_std'  (medias y desvíos sobre los 5 folds).
        title: título general.
    DEVUELVE fig.
    """
    from matplotlib.patches import Patch
    fam_color = dict(FAMILIA)                       # paleta unificada del proyecto (póster A-suizo)
    rows = sorted(rows, key=lambda r: r["minADE"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 0.5 * len(rows) + 1.6), sharey=True)
    y = np.arange(len(rows)); cols = [fam_color.get(r["familia"], "#777") for r in rows]
    for ax, met in [(a1, "minADE"), (a2, "minFDE")]:
        vals = [r[met] for r in rows]; errs = [r.get(met + "_std", 0.0) for r in rows]
        ax.barh(y, vals, xerr=errs, color=cols, alpha=0.9, capsize=2)
        for i, v in enumerate(vals):
            ax.text(v + (errs[i] or 0), i, f" {v:.2f}", va="center", fontsize=8)
        ax.set_xlabel(f"{met}$_{{20}}$ (m)"); ax.margins(x=0.16); ax.invert_yaxis()
    a1.set_yticks(y); a1.set_yticklabels([r["modelo"] for r in rows])
    a2.legend(handles=[Patch(color=c, label=f) for f, c in fam_color.items()], fontsize=8, loc="lower right")
    fig.suptitle(title, fontsize=11); fig.tight_layout()
    return fig


# =============================================================================
# Punto 2 — Inspección cualitativa de CYRA (el arco que se despega)
# =============================================================================

def plot_cyra_qualitative(obs_ex, gt_ex, pred_ex, fde_ex, err_by_step, dt=0.2, titles=None,
                          model_name="CYRA", suptitle=None):
    """Análisis cualitativo de CYRA: 3 ventanas ejemplo + la curva de error vs horizonte.

    Muestra POR QUÉ CYRA acierta cerca del "ahora" y se desvía lejos: congela la tasa de giro
    y la aceleración en t=0 e integra 4 s, así que el arco predicho sigue al real al principio y
    se separa hacia el final (cuando el auto corrige el giro, la curvatura supuesta deja de valer).
    Los 3 paneles van de menor a mayor error (giro suave → corrección brusca) y el 4º panel agrega
    la curva del error medio por paso, que crece con el horizonte (es la cara visual de minFDE >> minADE).
    Todo en marco-agente: el "ahora" en (0,0).

    RECIBE
        obs_ex   : (3, OBS, 2)  observaciones de las 3 ventanas ejemplo.
        gt_ex    : (3, PRED, 2) futuros reales de esas ventanas.
        pred_ex  : (3, PRED, 2) predicción de CYRA para esas ventanas.
        fde_ex   : (3,)         FDE en mundo (m) de cada ejemplo (para el título del panel).
        err_by_step : (PRED,)   error medio de posición por paso del horizonte (mundo, m) sobre el test.
        dt       : float        paso temporal (s) para rotular el eje del 4º panel (1/FREQ_HZ).
        titles   : lista de 3 str | None  rótulos de los paneles ejemplo.
    DEVUELVE
        fig (matplotlib Figure).
    """
    obs_ex, gt_ex, pred_ex = np.asarray(obs_ex), np.asarray(gt_ex), np.asarray(pred_ex)
    if titles is None:
        titles = ["CYRA acierta (giro suave)", "intermedio", "CYRA se desvía (corrección brusca)"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    axes = axes.ravel()

    for j in range(3):
        ax = axes[j]
        o, g, p = obs_ex[j], gt_ex[j], pred_ex[j]
        ax.plot(o[:, 0], o[:, 1], color="0.7", lw=1.6, label="pasado" if j == 0 else None, zorder=1)
        gg = np.vstack([o[-1], g]); pp = np.vstack([o[-1], p])     # conectar el "ahora" con el futuro
        ax.plot(gg[:, 0], gg[:, 1], color="black", lw=2.4, label="futuro real" if j == 0 else None, zorder=2)
        ax.plot(pp[:, 0], pp[:, 1], color=PALETA["ambar"], lw=2.4, ls="--", label=model_name if j == 0 else None, zorder=4)
        ax.plot([g[-1, 0], p[-1, 0]], [g[-1, 1], p[-1, 1]], color=PALETA["ambar"], lw=1.0, alpha=0.6, zorder=2)
        ax.scatter([g[-1, 0]], [g[-1, 1]], color="black", s=32, zorder=5)
        ax.scatter([p[-1, 0]], [p[-1, 1]], color=PALETA["ambar"], s=32, zorder=5)
        ax.scatter([0], [0], color="black", s=18, zorder=5)
        ax.margins(0.13)
        ax.set_aspect("equal", "box")
        ax.set_title(f"{titles[j]}  ·  FDE = {fde_ex[j]:.1f} m", fontsize=9)
        ax.set_xlabel("x agente [m]"); ax.set_ylabel("y agente [m]")
        if j == 0:
            ax.legend(loc="best", fontsize=8)

    ax = axes[3]
    secs = np.arange(1, len(err_by_step) + 1) * dt
    ax.plot(secs, err_by_step, color=PALETA["ambar"], lw=2.4, marker="o", ms=3)
    ax.fill_between(secs, 0, err_by_step, color=PALETA["ambar"], alpha=0.12)
    ax.set_xlabel("horizonte [s]"); ax.set_ylabel("error medio de posición [m]")
    ax.set_title(f"el error se acumula: {err_by_step[0]:.2f} m (a 0.2 s) → {err_by_step[-1]:.1f} m (a 4 s)",
                 fontsize=9)
    ax.grid(alpha=0.3); ax.set_ylim(bottom=0)

    if suptitle is None:
        suptitle = "CYRA: la física acierta cerca y se desvía lejos (yaw-rate y aceleración congelados en t=0)"
    fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    return fig


def plot_cv_qualitative(obs_ex, gt_ex, pred_ex, fde_ex, err_by_step, dt=0.2, titles=None):
    """Análisis cualitativo de CV — mismo formato que CYRA, rótulos propios.

    CV extrapola el último paso en LÍNEA RECTA: arranca pegado al futuro real (el auto todavía no
    curvó) y se va por la TANGENTE en cuanto dobla. Reusa plot_cyra_qualitative parametrizando los
    rótulos (model_name="CV" + suptitle de la tangente).
    """
    if titles is None:
        titles = ["CV acierta (casi recto)", "intermedio", "CV se va por la tangente (giro cerrado)"]
    return plot_cyra_qualitative(
        obs_ex, gt_ex, pred_ex, fde_ex, err_by_step, dt=dt, titles=titles, model_name="CV",
        suptitle="CV: extrapola en línea recta — se va por la tangente en cuanto el auto curva")


# =============================================================================
# Punto 3 — El CVAE se amolda a la rotonda (figura estrella: 20 futuros por ventana)
# =============================================================================

def plot_cvae_roundabout(obs_w, gt_w, pred_w, ring_center, ring_radius, bg=None, ncols=2):
    """Cómo el CVAE 'se amolda a la rotonda': por ventana, las K muestras del prior decodificadas
    se abren siguiendo los brazos del anillo y el futuro real (negro) cae DENTRO del abanico.

    A diferencia del MLP (que colapsa al promedio) o del GMM (que ignora `c`), el CVAE propone K
    futuros DISTINTOS y condicionados al pasado de ESE auto, que respetan la geometría de la rotonda.
    Todo en MUNDO (des-normalizado), sobre el anillo de loc0. Las muestras se colorean por el RUMBO de
    su punto final respecto al centro → muestras hacia el mismo brazo comparten color (se ve la cobertura
    de salidas).

    RECIBE
        obs_w   : (M, OBS, 2)     observaciones (pasado) de M ventanas, en mundo.
        gt_w    : (M, PRED, 2)    futuro real de cada ventana.
        pred_w  : (M, K, PRED, 2) las K muestras del CVAE por ventana.
        ring_center : (2,)        centro del anillo (loc0).
        ring_radius : float       radio del anillo.
        bg      : (B, 2) | None   nube de fondo (posiciones que trazan la rotonda); opcional.
        ncols   : int             columnas de la grilla.
    DEVUELVE
        fig.
    """
    import matplotlib.pyplot as plt
    from matplotlib import cm
    obs_w, gt_w, pred_w = np.asarray(obs_w), np.asarray(gt_w), np.asarray(pred_w)
    M = len(obs_w); nrows = int(np.ceil(M / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.8 * nrows))
    axes = np.atleast_1d(axes).ravel()
    cx, cy = float(ring_center[0]), float(ring_center[1])
    ring = np.linspace(0, 2 * np.pi, 240)

    for j in range(M):
        ax = axes[j]
        if bg is not None:
            ax.scatter(bg[:, 0], bg[:, 1], s=2, c="0.86", zorder=0)               # traza de la rotonda
        ax.plot(cx + ring_radius * np.cos(ring), cy + ring_radius * np.sin(ring),
                color="0.6", lw=1.0, ls=":", zorder=1)                            # anillo
        o, g, P = obs_w[j], gt_w[j], pred_w[j]                                     # (OBS,2),(PRED,2),(K,PRED,2)
        bearing = np.arctan2(P[:, -1, 1] - cy, P[:, -1, 0] - cx)                   # rumbo del endpoint vs centro
        rng = np.ptp(bearing) or 1.0                                              # normalizar por ventana →
        colors = cm.turbo((bearing - bearing.min()) / rng)                        # rango de color completo en el abanico
        for k in range(P.shape[0]):
            seg = np.vstack([o[-1], P[k]])                                         # del "ahora" al futuro
            ax.plot(seg[:, 0], seg[:, 1], color=colors[k], lw=1.0, alpha=0.65, zorder=3)
        ax.plot(o[:, 0], o[:, 1], color="0.25", lw=2.2, zorder=4)                  # pasado observado
        gg = np.vstack([o[-1], g])
        ax.plot(gg[:, 0], gg[:, 1], color="black", lw=2.8, zorder=5)              # futuro REAL
        ax.scatter([o[-1, 0]], [o[-1, 1]], color="black", s=34, zorder=6)         # "ahora"
        # zoom al entorno de la ventana (auto + abanico) con margen
        allp = np.vstack([o, g, P.reshape(-1, 2)])
        xmin, ymin = allp.min(0); xmax, ymax = allp.max(0)
        mx, my = 0.18 * (xmax - xmin + 1), 0.18 * (ymax - ymin + 1)
        ax.set_xlim(xmin - mx, xmax + mx); ax.set_ylim(ymin - my, ymax + my)
        ax.set_aspect("equal", "box"); ax.set_xticks([]); ax.set_yticks([])

    for j in range(M, len(axes)):
        axes[j].axis("off")
    fig.suptitle("El CVAE se amolda a la rotonda: 20 futuros muestreados por ventana "
                 "(color = dirección de la muestra; negro = futuro real)", fontsize=12)
    fig.tight_layout()
    return fig


# =============================================================================
# Punto 3 — minADE_K vs K: el CVAE domina en TODO K (el discriminador fuerte)
# =============================================================================

def plot_minadek_vs_k(curves, kgrid, ax=None):
    """minADE_K (en mundo) en función de K, una curva por modelo. La figura que separa de verdad:
    el CVAE queda por debajo del GMM en TODO K (el GMM solo "cubre" gastando muchas muestras), y
    los deterministas son líneas PLANAS (K copias idénticas -> subir K no ayuda: el mode-averaging
    no se arregla muestreando lo mismo). El cruce del CVAE por debajo del MLP marca dónde la
    multimodalidad empieza a pagar.

    RECIBE
        curves : dict {nombre_modelo: lista de minADE_K alineada con kgrid}.
        kgrid  : lista de K (p. ej. [1,2,3,5,10,20]).
        ax     : matplotlib Axes | None.
    DEVUELVE
        ax.
    """
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))
    styles = {"CVAE": (PALETA["azul"], "-", "o"), "CVAE-TCN": (PALETA["azul"], "-", "o"),
              "CVAE-final": (PALETA["violeta"], "-", "o"), "GMM": (PALETA["teal"], "-", "s"),
              "MLP-MSE": (PALETA["ambar"], "--", "^"), "MLP": (PALETA["ambar"], "--", "^"),
              "CYRA": (PALETA["neutro"], "--", "v"), "CV": (PALETA["neutro"], ":", "v")}
    for name, vals in curves.items():
        c, ls, mk = styles.get(name, ("black", "-", "o"))
        ax.plot(kgrid, vals, color=c, ls=ls, marker=mk, lw=2.0, ms=5, label=name)
    ax.set_xscale("log"); ax.set_xticks(kgrid); ax.set_xticklabels([str(k) for k in kgrid])
    ax.set_xlabel("K (nº de muestras por ventana)"); ax.set_ylabel("minADE$_K$ [m]")
    ax.set_title("minADE$_K$ vs K — el CVAE domina en todo K;\nlos deterministas son planos (K no ayuda)",
                 fontsize=11)
    ax.grid(alpha=0.3, which="both"); ax.legend()
    return ax


def plot_secuencia_rotonda(camino_w, fut_w, preds_w, momentos, ring_center, ring_radius, bg=None):
    """La sucesión completa de UN vehículo atravesando la rotonda: en cada instante elegido,
    las K muestras que el modelo genera EN ESE MOMENTO.

    Es la versión temporal de `plot_cvae_roundabout`: en vez de 4 ventanas distintas, un solo
    vehículo retratado en varios momentos de su recorrido. Se ve la historia entera de la
    predicción multimodal: el abanico se abre en la entrada (todas las salidas son posibles),
    se poda a medida que el conductor se compromete, y termina apuntando a la salida que tomó.
    Mismo lenguaje visual que las figuras p3/p5: muestras coloreadas por el rumbo de su punto
    final, futuro real 4 s en negro, recorrido hecho en gris oscuro; acá se suma el RESTO del
    camino real en gris punteado (a dónde va a terminar yendo).

    RECIBE
        camino_w : (T, 2)          posición real del vehículo por ventana (1 punto por segundo), en mundo.
        fut_w    : (T, PRED, 2)    el futuro real de 4 s de cada ventana, en mundo.
        preds_w  : (T, K, PRED, 2) las K muestras del modelo por ventana, en mundo.
        momentos : lista de índices de ventana a retratar (un panel por momento).
        ring_center, ring_radius, bg : geometría del anillo y nube de fondo (como en plot_cvae_roundabout).
    DEVUELVE
        fig (tira de 1 x len(momentos) paneles con ejes compartidos: el ojo sigue el movimiento).
    """
    import matplotlib.pyplot as plt
    from matplotlib import cm
    camino_w, fut_w, preds_w = np.asarray(camino_w), np.asarray(fut_w), np.asarray(preds_w)
    n = len(momentos)
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 4.4))
    axes = np.atleast_1d(axes)
    cx, cy = float(ring_center[0]), float(ring_center[1])
    ring = np.linspace(0, 2 * np.pi, 240)
    allp = np.vstack([camino_w, preds_w.reshape(-1, 2)])
    xmin, ymin = allp.min(0); xmax, ymax = allp.max(0)
    mx, my = 0.10 * (xmax - xmin + 1), 0.10 * (ymax - ymin + 1)

    for ax, w in zip(axes, momentos):
        if bg is not None:
            ax.scatter(bg[:, 0], bg[:, 1], s=2, c="0.88", zorder=0)
        ax.plot(cx + ring_radius * np.cos(ring), cy + ring_radius * np.sin(ring),
                color="0.6", lw=1.0, ls=":", zorder=1)
        ax.plot(camino_w[w:, 0], camino_w[w:, 1], color="0.72", lw=1.1, ls="--", zorder=2)   # lo que VENDRÁ
        ax.plot(camino_w[:w + 1, 0], camino_w[:w + 1, 1], color="0.25", lw=2.2, zorder=4)    # lo recorrido
        P = preds_w[w]                                                                        # (K, PRED, 2)
        bearing = np.arctan2(P[:, -1, 1] - cy, P[:, -1, 0] - cx)
        rng = np.ptp(bearing) or 1.0
        colors = cm.turbo((bearing - bearing.min()) / rng)
        for k in range(P.shape[0]):
            seg = np.vstack([camino_w[w], P[k]])
            ax.plot(seg[:, 0], seg[:, 1], color=colors[k], lw=1.0, alpha=0.6, zorder=3)
        gg = np.vstack([camino_w[w], fut_w[w]])
        ax.plot(gg[:, 0], gg[:, 1], color="black", lw=2.6, zorder=5)                          # futuro real 4 s
        ax.scatter([camino_w[w, 0]], [camino_w[w, 1]], color="black", s=36, zorder=6)         # "ahora"
        ax.set_title(f"t = {w} s", fontsize=11)
        ax.set_xlim(xmin - mx, xmax + mx); ax.set_ylim(ymin - my, ymax + my)
        ax.set_aspect("equal", "box"); ax.set_xticks([]); ax.set_yticks([])

    fig.tight_layout()
    return fig


# ============================================================================
# Diagramas estilo paper (IEEE) — arquitectura y pipeline, para nb10/informe.
# Lenguaje visual: cajas redondeadas pastel + borde de la PALETA, flechas
# sólidas = camino de generación (inferencia), punteadas = solo entrenamiento
# (el estilo de la Fig. 2 del tutorial CVAE de Ivanovic & Pavone, RA-L 2020).
# ============================================================================

_PASTEL = {"azul": "#e7edfd", "ambar": "#fbeedd", "teal": "#e0f2ef",
           "violeta": "#ece8fb", "neutro": "#eef0f3", "blanco": "#ffffff"}


def _caja(ax, cx, cy, w, h, texto, color="neutro", ls="-", fs=8.0, sub=None):
    """Caja redondeada centrada en (cx, cy); color = clave de PALETA/_PASTEL."""
    from matplotlib.patches import FancyBboxPatch
    borde = PALETA.get(color, PALETA["neutro"]) if color != "blanco" else PALETA["tinta"]
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle="round,pad=0.012,rounding_size=0.018",
                                fc=_PASTEL.get(color, _PASTEL["neutro"]), ec=borde,
                                lw=1.1, ls=ls, mutation_aspect=1.0, zorder=3))
    dy = 0.016 if sub else 0.0
    ax.text(cx, cy + dy, texto, ha="center", va="center", fontsize=fs,
            color=PALETA["tinta"], zorder=4, linespacing=1.25)
    if sub:
        ax.text(cx, cy - h / 2 + 0.021, sub, ha="center", va="center",
                fontsize=fs - 1.6, color=PALETA["neutro"], zorder=4)


def _flecha(ax, p0, p1, ls="-", color=None, lw=1.2, rad=0.0, doble=False):
    from matplotlib.patches import FancyArrowPatch
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="<->" if doble else "-|>",
                                 mutation_scale=9, lw=lw, ls=ls,
                                 color=color or PALETA["tinta"],
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=2, shrinkB=2, zorder=2))


def _dado(ax, cx, cy, s=0.016):
    """Mini dado de muestreo (como en las figuras de CVAE de los papers)."""
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((cx - s, cy - s), 2 * s, 2 * s,
                                boxstyle="round,pad=0.002,rounding_size=0.006",
                                fc="white", ec=PALETA["tinta"], lw=0.9, zorder=5))
    for dx, dy in [(-0.45, 0.45), (0, 0), (0.45, -0.45)]:
        ax.add_patch(plt.Circle((cx + dx * s, cy + dy * s), s * 0.16,
                                color=PALETA["tinta"], zorder=6))


def _lienzo(figsize):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_aspect(figsize[1] / figsize[0] / (1.0 / 1.0), adjustable="box")
    ax.axis("off"); ax.grid(False)
    return fig, ax


def plot_diagrama_modelo_grafico():
    """F6b — modelo gráfico del CVAE condicional (nodos c, z, y)."""
    fig, ax = plt.subplots(figsize=(3.4, 2.3)); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off"); ax.grid(False)
    pos = {"c": (0.18, 0.72), "z": (0.62, 0.72), "y": (0.40, 0.28)}
    for n, (x, y) in pos.items():
        ax.add_patch(plt.Circle((x, y), 0.085, fc="white", ec=PALETA["tinta"], lw=1.2, zorder=3))
        ax.text(x, y, f"${n}$", ha="center", va="center", fontsize=12, zorder=4)
    _flecha(ax, (0.265, 0.72), (0.535, 0.72))                       # c -> z (prior)
    _flecha(ax, (0.235, 0.655), (0.345, 0.345))                     # c -> y
    _flecha(ax, (0.565, 0.655), (0.455, 0.345))                     # z -> y (decoder)
    _flecha(ax, (0.47, 0.32), (0.585, 0.64), ls=":", color=PALETA["ambar"], rad=0.35)  # y -> z (q)
    _flecha(ax, (0.26, 0.77), (0.54, 0.79), ls=":", color=PALETA["ambar"], rad=-0.25)  # c -> z (q)
    ax.text(0.40, 0.645, r"$p_\psi(z\,|\,c)$", ha="center", va="top", fontsize=8.5, color=PALETA["tinta"], bbox=dict(fc="white", ec="none", pad=1.2))
    ax.text(0.43, 0.485, r"$p(y\,|\,z,c)$", ha="right", fontsize=8.5, color=PALETA["tinta"], bbox=dict(fc="white", ec="none", pad=1.2))
    ax.text(0.67, 0.55, r"$q_\varphi(z\,|\,y,c)$", ha="left", fontsize=8.5, color=PALETA["ambar"], bbox=dict(fc="white", ec="none", pad=1.2))
    ax.plot([0.05, 0.13], [0.10, 0.10], color=PALETA["tinta"], lw=1.2)
    ax.text(0.15, 0.10, "generación (inferencia)", fontsize=7.2, va="center")
    ax.plot([0.55, 0.63], [0.10, 0.10], color=PALETA["ambar"], lw=1.2, ls=":")
    ax.text(0.65, 0.10, "solo entrenamiento", fontsize=7.2, va="center")
    fig.tight_layout()
    return fig

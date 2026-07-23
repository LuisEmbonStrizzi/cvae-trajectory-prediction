"""
predict_referencias.py — Los 4 modelos de referencia → CSVs de predicciones (mismo protocolo que el final)
==========================================================================================================

Complemento de `predict_final.py` para la entrega multi-modelo: genera los CSV de
CVAE-final, MDN, MLP-MSE y CYRA con EXACTAMENTE el mismo protocolo y formato que el
CSV del CVAE-TCN (una fila por ventana × muestra; mundo; 2 decimales):

  · loc0: cada ventana la predice el modelo entrenado en el fold donde esa grabación
    cayó en TEST (train = train del fold, early stopping = val del fold) — ningún
    modelo predice una ventana que vio;
  · loc1/loc2 completas en ZERO-SHOT con un modelo all-loc0 (ES = val del fold 0),
    idéntico a eval_final del nb08.

DIFERENCIA OPERATIVA con el modelo final: las referencias NO tienen checkpoints (el
nb08 las corrió con ckpt=False), así que acá se RE-ENTRENAN en el momento con la misma
config y semilla del destape (config.SEED). Por eso los números derivados del CSV
reproducen los del informe salvo ruido de re-entrenamiento (device/cudnn); el script
los verifica contra los caches test_*.pkl del destape y reporta los deltas.

USO
  python -m scripts.predict_referencias                # los 4 CSVs (~1-1.5 h en GPU)
  python -m scripts.predict_referencias --solo MDN     # un modelo
  python -m scripts.predict_referencias --smoke        # plomería end-to-end en ~3 min
"""

import argparse
import csv
import json
import pickle
import time

import numpy as np
import torch

from src import config, data, modelos
from scripts.predict_final import _to_world, _write_chunk

PROC = config.ROOT / "data" / "processed"
CACHE = config.ROOT / "data" / "cache"

# nombre de archivo → (constructor, entrena, nombre del cache del destape)
REFERENCIAS = {
    "CYRA":      (lambda seed: modelos.ConstantYawRateAccel(),                                        False, "test_CYRA"),
    "MLPMSE":    (lambda seed: modelos.MLPRegressorMSE(hidden=config.HIDDEN, dropout=0.1, seed=seed), True,  "test_MLP-MSE"),
    "MDN":       (lambda seed: modelos.MixtureDensityNetwork(n_components=5, hidden=config.HIDDEN, seed=seed), True, "test_MDN"),
    "CVAEfinal": (lambda seed: modelos.CVAE(learned_prior=True, beta=1.0, d_z=2, warmup=10, seed=seed), True, "test_CVAE-final"),
}


def _gw(fut, frames):
    """Futuro real (N, PRED, 2) marco-agente → mundo (para las métricas de verificación)."""
    return _to_world(fut[:, None], frames)[:, 0]


def _made(P_world, gw):
    """minADE sobre K muestras, en mundo — la métrica del destape, por ventana."""
    return np.linalg.norm(P_world - gw[:, None], axis=-1).mean(-1).min(-1)


def generate_model(nombre, out_csv, K=config.K, seed=config.SEED,
                   limit_per_split=None, smoke=False, verbose=True):
    """Entrena (si corresponde) y genera el CSV de UN modelo de referencia. Devuelve el sanity dict."""
    mk, entrena, cache_name = REFERENCIAS[nombre]
    split = data.group_kfold_by_recording(data.build_rec2loc(), k=5, seed=config.SEED)
    D0 = np.load(PROC / "loc0.npz", allow_pickle=True)
    total, n_nan, xy_max = 0, 0, 0.0
    made_loc0, made_zs, t0 = [], {}, time.time()

    def _fit(tr_mask, va_mask, tag):
        m = mk(seed)
        if entrena:
            c_tr, y_tr = D0["c"][tr_mask], D0["y"][tr_mask]
            if smoke:                                          # plomería: submuestra el train
                sub = np.random.default_rng(0).choice(len(c_tr), min(6000, len(c_tr)), replace=False)
                c_tr, y_tr = c_tr[sub], y_tr[sub]
            t = time.time()
            m.fit(c_tr, y_tr, D0["c"][va_mask], D0["y"][va_mask])
            if verbose:
                print(f"    [{nombre}] fit {tag}: {time.time() - t:.0f} s", flush=True)
        return m

    with open(out_csv, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["recordingId", "trackId", "frame0", "locationId", "k"]
                        + [f"{ax}{t}" for t in range(1, config.PRED + 1) for ax in ("x", "y")])

        # loc0: fold a fold, cada ventana con el modelo que NO la vio
        for f, fold in enumerate(split["folds"]):
            tr = np.isin(D0["meta"][:, 0], fold["train"])
            va = np.isin(D0["meta"][:, 0], fold["val"])
            idx = np.where(np.isin(D0["meta"][:, 0], fold["test"]))[0]
            if limit_per_split:
                idx = idx[:limit_per_split]
            m = _fit(tr, va, f"fold {f}")
            P = _to_world(m.predict(D0["c"][idx], K=K).astype(np.float32), D0["frames"][idx])
            made_loc0.append(float(_made(P, _gw(D0["fut"][idx], D0["frames"][idx])).mean()))
            meta_rows = [(int(D0["meta"][i, 0]), int(D0["meta"][i, 1]), int(D0["meta"][i, 4]), 0) for i in idx]
            _write_chunk(writer, meta_rows, P)
            total += len(idx) * K
            n_nan += int(np.isnan(P).sum()); xy_max = max(xy_max, float(np.abs(P).max()))
            if verbose:
                print(f"    [{nombre}] fold {f}: {len(idx)} ventanas → minADE {made_loc0[-1]:.3f}", flush=True)

        # loc1/loc2 en zero-shot con el modelo all-loc0 (ES = val del fold 0)
        va0 = np.isin(D0["meta"][:, 0], split["folds"][0]["val"])
        mall = _fit(~va0, va0, "all-loc0")
        for loc in (1, 2):
            mloc = np.load(PROC / f"loc{loc}.npz", allow_pickle=True)
            idx = np.arange(len(mloc["c"]))
            if limit_per_split:
                idx = idx[:limit_per_split]
            P = _to_world(mall.predict(mloc["c"][idx], K=K).astype(np.float32), mloc["frames"][idx])
            made_zs[loc] = float(_made(P, _gw(mloc["fut"][idx], mloc["frames"][idx])).mean())
            meta_rows = [(int(mloc["meta"][i, 0]), int(mloc["meta"][i, 1]), int(mloc["meta"][i, 4]), loc) for i in idx]
            _write_chunk(writer, meta_rows, P)
            total += len(idx) * K
            n_nan += int(np.isnan(P).sum()); xy_max = max(xy_max, float(np.abs(P).max()))
            if verbose:
                print(f"    [{nombre}] loc{loc} zero-shot: {len(idx)} ventanas → minADE {made_zs[loc]:.3f}", flush=True)

    # verificación contra el destape (mismo criterio, corrida re-entrenada: se esperan deltas chicos)
    verif = {"disponible": False}
    cache_p = CACHE / f"{cache_name}.pkl"
    if cache_p.exists() and not (smoke or limit_per_split):
        r = pickle.load(open(cache_p, "rb"))
        ref_loc0 = float(np.mean([fo["minADE"] for fo in r["por_fold"]]))
        verif = {"disponible": True,
                 "loc0 (csv vs destape)": (round(float(np.mean(made_loc0)), 3), round(ref_loc0, 3)),
                 "loc1": (round(made_zs[1], 3), round(r["zs"][1]["minADE"], 3)),
                 "loc2": (round(made_zs[2], 3), round(r["zs"][2]["minADE"], 3))}

    sanity = {"filas": total, "nan": n_nan, "max|xy| (m)": round(xy_max, 1),
              "min": round((time.time() - t0) / 60, 1),
              "ok": n_nan == 0 and xy_max < 500.0, "verif": verif}
    if verbose:
        print(f"  [{nombre}] CSV → {out_csv}\n  SANITY: {sanity}", flush=True)
    return sanity


def main():
    ap = argparse.ArgumentParser(description="Referencias re-entrenadas → CSVs de predicciones")
    ap.add_argument("--solo", choices=list(REFERENCIAS), help="generar un único modelo")
    ap.add_argument("--prefijo", default="Embon_Yeger")
    ap.add_argument("--smoke", action="store_true", help="plomería: train submuestreado + 30 ventanas/split")
    a = ap.parse_args()
    nombres = [a.solo] if a.solo else list(REFERENCIAS)
    resumen = {}
    for n in nombres:
        out = config.ROOT / f"{a.prefijo}_{n}_predictions.csv"
        if a.smoke:
            out = config.ROOT / f"{a.prefijo}_{n}_predictions_SMOKE.csv"
        print(f"== {n} ==", flush=True)
        resumen[n] = generate_model(n, out, limit_per_split=30 if a.smoke else None, smoke=a.smoke)
    print("\nRESUMEN:", json.dumps(resumen, indent=1, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

"""
predict_final.py — Modelo final congelado → CSV de predicciones (sobre NUESTRO test)
====================================================================================

EL ENTREGABLE EJECUTABLE. ⚠ Protocolo corregido (Preguntas/44): la cátedra NO publica un test
propio → el CSV se genera sobre NUESTRA sección reservada, con la misma regla que la evaluación
final del nb08:
  · cada ventana de loc0 la predice el checkpoint del FOLD donde esa grabación cayó en test
    (ningún modelo predice una ventana que vio en entrenamiento);
  · loc1 y loc2 completas en ZERO-SHOT con el checkpoint entrenado en todo loc0.
Los checkpoints son los MISMOS que produjo el destape del nb08 (`checkpoints/CVAE-TCN_s<seed>_f{0..4}.pt`
y `_all.pt`): el número reportado y el CSV entregado provienen del mismo modelo congelado.

MODELO FINAL (decidido en nb07 §7, congelado el 6 jul):
    CVAE-TCN — learned_prior=True, β=1, d_z=2, warmup=10, hidden_tcn=64, kernel=2.
    (Sin stats de normalización aparte: c/y viven en marco-agente; el state_dict es el modelo entero.)

FORMATO DEL CSV (una fila por ventana × muestra; coordenadas de MUNDO, 2 decimales):
    recordingId, trackId, frame0, locationId, k, x1, y1, x2, y2, ..., x20, y20
    → filas = (ventanas loc0 + loc1 + loc2) × K = (120359 + 3166 + 2766) × 20 = 2 525 820.

USO
  python -m scripts.predict_final --out Embon_Yeger_Model1_predictions.csv     # CSV real (~30-60 min CPU)
  python -m scripts.predict_final --dry-run                                    # ensayo: 40 ventanas por split
  (o desde el nb09: from scripts import predict_final; predict_final.generate_predictions(...))

CONTRATO DE VALIDEZ DE LOS CHECKPOINTS: la asociación checkpoint↔fold es por nombre de archivo;
los .pt solo son válidos bajo el mismo config.SEED y k=5 que regeneran el split determinístico
(group_kfold_by_recording). Si la semilla o el k cambiaran, la garantía "ningún modelo predice una
ventana que vio" dejaría de estar asegurada por construcción. La config del modelo vive también en
checkpoints/freeze_CVAE-TCN.json (el manifiesto del freeze).

SANITY CHECKS AUTOMÁTICOS: nº de filas == ventanas×K; sin NaN; coordenadas dentro del rango del
mapa (±500 m del origen); ninguna ventana de loc0 predicha por un modelo que la vio en train
(garantizado por construcción: se recorre fold a fold con las máscaras de test, que son disjuntas).
"""

import argparse
import csv

import numpy as np
import torch

from src import config, data, modelos

CKPT_DIR = config.ROOT / "checkpoints"
PROC = config.ROOT / "data" / "processed"


def _load_model(ckpt_path, seed=config.SEED):
    """Reconstruye el CVAE-TCN congelado y carga el state_dict (la config es parte del freeze)."""
    m = modelos.CVAE_TCN(learned_prior=True, beta=1.0, d_z=2, warmup=10,
                         hidden_tcn=64, kernel=2, seed=seed)
    m.device = "cuda" if torch.cuda.is_available() else "cpu"
    m.net = m._build_net()
    m.net.load_state_dict(torch.load(ckpt_path, map_location=m.device))
    m.net.eval()
    return m


def _to_world(P, frames):
    """(N, K, T, 2) marco-agente → mundo, vectorizado (la misma rotación que geometry.to_world)."""
    c, s = np.cos(frames[:, 2]), np.sin(frames[:, 2])
    x, y = P[..., 0], P[..., 1]
    xw = frames[:, None, None, 0] + x * c[:, None, None] - y * s[:, None, None]
    yw = frames[:, None, None, 1] + x * s[:, None, None] + y * c[:, None, None]
    return np.stack([xw, yw], axis=-1)


def _write_chunk(writer, meta_rows, P_world):
    """Vuelca un bloque (ventanas × K) al CSV: una fila por muestra, con la trayectoria aplanada."""
    N, K = P_world.shape[:2]
    flat = np.round(P_world.reshape(N, K, -1), 2)                  # (N, K, 40) → x1,y1,...,x20,y20
    for i in range(N):
        rec, tid, fr0, loc = meta_rows[i]
        for k in range(K):
            writer.writerow([rec, tid, fr0, loc, k] + flat[i, k].tolist())


def generate_predictions(out_csv, K=config.K, seed=config.SEED, limit_per_split=None, verbose=True):
    """Genera el CSV del entregable. `limit_per_split` recorta cada split (dry-run). Devuelve el sanity dict."""
    split = data.group_kfold_by_recording(data.build_rec2loc(), k=5, seed=config.SEED)
    D0 = np.load(PROC / "loc0.npz", allow_pickle=True)
    total, n_nan, xy_max = 0, 0, 0.0

    with open(out_csv, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["recordingId", "trackId", "frame0", "locationId", "k"]
                        + [f"{ax}{t}" for t in range(1, config.PRED + 1) for ax in ("x", "y")])

        # loc0: cada ventana con el modelo del fold donde cayó en TEST (sin fuga, por construcción)
        for f, fold in enumerate(split["folds"]):
            idx = np.where(np.isin(D0["meta"][:, 0], fold["test"]))[0]
            if limit_per_split:
                idx = idx[:limit_per_split]
            m = _load_model(CKPT_DIR / f"CVAE-TCN_s{seed}_f{f}.pt", seed)
            P = _to_world(m.predict(D0["c"][idx], K=K).astype(np.float32), D0["frames"][idx])
            meta_rows = [(int(D0["meta"][i, 0]), int(D0["meta"][i, 1]), int(D0["meta"][i, 4]), 0) for i in idx]
            _write_chunk(writer, meta_rows, P)
            total += len(idx) * K
            n_nan += int(np.isnan(P).sum()); xy_max = max(xy_max, float(np.abs(P).max()))
            if verbose:
                print(f"  fold {f}: {len(idx)} ventanas de loc0-test → {len(idx) * K} filas")

        # loc1/loc2: zero-shot con el modelo all-loc0
        mall = _load_model(CKPT_DIR / f"CVAE-TCN_s{seed}_all.pt", seed)
        for loc in (1, 2):
            mloc = np.load(PROC / f"loc{loc}.npz", allow_pickle=True)
            idx = np.arange(len(mloc["c"]))
            if limit_per_split:
                idx = idx[:limit_per_split]
            P = _to_world(mall.predict(mloc["c"][idx], K=K).astype(np.float32), mloc["frames"][idx])
            meta_rows = [(int(mloc["meta"][i, 0]), int(mloc["meta"][i, 1]), int(mloc["meta"][i, 4]), loc) for i in idx]
            _write_chunk(writer, meta_rows, P)
            total += len(idx) * K
            n_nan += int(np.isnan(P).sum()); xy_max = max(xy_max, float(np.abs(P).max()))
            if verbose:
                print(f"  loc{loc} (zero-shot): {len(idx)} ventanas → {len(idx) * K} filas")

    sanity = {"filas": total, "nan": n_nan, "max|xy| (m)": round(xy_max, 1),
              "ok": n_nan == 0 and xy_max < 500.0}
    if verbose:
        print(f"CSV → {out_csv}\nSANITY: {sanity}" + ("  ✓" if sanity["ok"] else "  ⚠ REVISAR"))
    return sanity


def main():
    ap = argparse.ArgumentParser(description="Modelo final congelado (CVAE-TCN) → CSV de predicciones")
    ap.add_argument("--out", default="Embon_Yeger_Model1_predictions.csv")
    ap.add_argument("--K", type=int, default=config.K)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--dry-run", action="store_true", help="ensayo con 40 ventanas por split")
    a = ap.parse_args()
    out = a.out if not a.dry_run else a.out.replace(".csv", "_DRYRUN.csv")
    generate_predictions(out, K=a.K, seed=a.seed, limit_per_split=40 if a.dry_run else None)


if __name__ == "__main__":
    main()

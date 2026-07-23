"""
build_dataset.py — CLI: CSV crudos de rounD → caché .npz procesado
==================================================================

FASE: Semana 1 · CORE. Materializa el sub-gate del 17 jun.
ROL: envoltorio de línea de comandos sobre src.data.build_dataset(). Corre la
auditoría de las 24 grabaciones, el pipeline de filtros/ventaneo/split y guarda
los .npz en data/processed/. Es reproducible y idempotente.

USO PREVISTO
  python -m scripts.build_dataset --locations 0 --stride 5 --out data/processed/loc0.npz
  python -m scripts.build_dataset --all --audit          # auditoría + dataset completo

ARGUMENTOS (contrato)
  --locations / --all     qué rotondas procesar (0 = loc0; 1,2 = zero-shot)
  --stride                submuestreo/ventaneo (default config.STRIDE = 5)
  --no-exit-id            saltar exit_id (modo sub-gate del 17 jun)
  --audit                 correr data.audit_recordings (NaN/contigüidad de las 24)
  --out                   ruta del .npz de salida

SALIDAS: data/processed/*.npz (obs, fut, c, y, meta, frames) + un results_audit.json.
INVARIANTE: no versionar las salidas (van en .gitignore); son regenerables.

DEPENDENCIAS: src.data, src.config.

CÓMO CORRER (desde PF_Trayectorias/, con el venv activado):
  python -m scripts.build_dataset --locations 0 --no-exit-id     # sub-gate rápido
  python -m scripts.build_dataset --all --audit                  # 3 rotondas + auditoría
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from src import config, data


def _parse_args():
    p = argparse.ArgumentParser(description="rounD CSV -> .npz procesado (sub-gate de datos).")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--locations", nargs="+", type=int, default=None,
                   help="rotondas a procesar (0/1/2). Default: solo 0 (loc0).")
    g.add_argument("--all", action="store_true", help="procesar las 3 rotondas (0,1,2).")
    p.add_argument("--stride", type=int, default=config.STRIDE,
                   help=f"submuestreo/ventaneo (default config.STRIDE={config.STRIDE}).")
    p.add_argument("--no-exit-id", action="store_true",
                   help="saltar exit_id (modo sub-gate rápido; no lee los .xodr).")
    p.add_argument("--audit", action="store_true",
                   help="correr audit_recordings (NaN/inf/contigüidad de las 24).")
    p.add_argument("--out", type=str, default=None, help="ruta del .npz de salida.")
    return p.parse_args()


def main():
    args = _parse_args()
    locations = (0, 1, 2) if args.all else (tuple(args.locations) if args.locations else (0,))
    with_exit_id = not args.no_exit_id

    # 0) sanity: mapeo recId -> locId (esperado {0:22, 1:1, 2:1})
    rec2loc = data.build_rec2loc()
    print(f"[rec2loc] grabaciones por location: {dict(sorted(Counter(rec2loc.values()).items()))}")

    # 1) auditoría opcional (T1: 0 NaN/inf, 0 no-contiguos)
    if args.audit:
        audit = data.audit_recordings()
        n_nan, n_inf = int(audit["n_nan"].sum()), int(audit["n_inf"].sum())
        n_noncontig = int(audit["n_tracks_no_contiguos"].sum())
        print(f"[audit] {len(audit)} grabaciones | NaN={n_nan} inf={n_inf} no-contiguos={n_noncontig}")
        config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        audit.to_json(config.PROCESSED_DIR / "results_audit.json", orient="records", indent=2)

    # 2) construir el dataset (orquesta todo el pipeline 1->6)
    print(f"[build] locations={locations} stride={args.stride} with_exit_id={with_exit_id} ...")
    arrays = data.build_dataset(locations=locations, stride=args.stride, with_exit_id=with_exit_id)

    # 3) resumen + verificación del contrato
    N = arrays["obs"].shape[0]
    print(f"[shapes] N={N} | obs{arrays['obs'].shape} fut{arrays['fut'].shape} c{arrays['c'].shape} "
          f"y{arrays['y'].shape} meta{arrays['meta'].shape} frames{arrays['frames'].shape}")
    assert arrays["c"].shape[1] == config.D_C, "c no tiene D_C columnas"
    assert arrays["y"].shape[1] == config.D_Y, "y no tiene D_Y columnas"
    meta = arrays["meta"]
    for loc in locations:
        m = meta[:, 2] == loc
        line = f"[loc{loc}] ventanas={int(m.sum())}"
        if with_exit_id:
            ids = meta[m, 3]
            hist = dict(sorted(Counter(ids[ids >= 0].tolist()).items()))
            n_sin = int((ids < 0).sum())
            line += f" | exit_id hist={hist}" + (f" (sin salida={n_sin})" if n_sin else "")
        print(line)

    # 4) guardar .npz + manifest (para detectar caché incompatible)
    if args.out is not None:
        out = Path(args.out)
    else:
        tag = "all" if args.all else "_".join(f"loc{loc}" for loc in locations)
        out = config.PROCESSED_DIR / f"{tag}.npz"
    data.cache_npz(arrays, out)
    manifest = {"locations": list(locations), "stride": args.stride, "with_exit_id": with_exit_id,
                "SEED": config.SEED, "D_C": config.D_C, "D_Y": config.D_Y,
                "OBS": config.OBS, "PRED": config.PRED, "n_windows": int(N)}
    Path(f"{out}.manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[ok] guardado {out}  (+ {out}.manifest.json)")


if __name__ == "__main__":
    main()

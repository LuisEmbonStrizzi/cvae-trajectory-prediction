#!/usr/bin/env python3
"""
generate_data.py — synthetic demo scenes + REAL CVAE-TCN predictions
====================================================================

The rounD license does not allow redistributing the data, so the public demo
ships **zero real trajectories**: every vehicle below follows a procedurally
generated path through a *fictional* roundabout (same scale and circulation
sense as rounD loc0, so the model stays in-distribution). The prediction fans,
however, are REAL: each set of K=20 futures is sampled from the trained
checkpoint (`checkpoints/CVAE-TCN_s18042303_f0.pt`) through the exact same
pipeline as the paper — agent-centered windows of 2 s of past at 5 Hz,
context c ∈ R²⁶ = [obs(20) | v_agent(2) | yaw_rate(1) | one-hot class(3)].

Output (same JSON contract as the original playground):
    rotonda.json            — geometry + synthetic "traffic cloud" + track index
    tracks/<id>.json        — {id, clase, dt_camino, dt_pred, camino, extra, preds}
    escenas/multi.json      — several vehicles sharing a timeline
    escenas/interaccion.json— a scripted yield: A waits at the entry while B passes

Usage:
    python demo/generate_data.py --out demo/web/public/data
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src import config, data, geometry, modelos  # noqa: E402

# ---------------------------------------------------------------- geometry ---
CTR = np.array([80.0, -46.0])   # same scale as loc0 so the canvas tuning holds
R = 22.0                        # circulating-traffic ring radius (m)
ARMS = np.deg2rad([8.0, 97.0, 183.0, 272.0])   # 4 arms, slightly irregular
LANE_OFF = 3.4                  # lateral lane offset from the arm centerline (m)
V_CREEP = 0.35                  # "almost stopped" speed while yielding (m/s)

CLASSES = ["auto", "camion", "van"]            # display names used by the app
DYN = {                          # vmax (m/s), a_lat, a_acc, a_dec (m/s²)
    "auto":   (12.5, 2.3, 1.9, 2.6),
    "van":    (11.0, 2.0, 1.6, 2.4),
    "camion": (8.8, 1.5, 1.1, 2.0),
}

OBS, PRED, STRIDE, FREQ = config.OBS, config.PRED, config.STRIDE, config.FREQ_HZ


def u(a):
    return np.array([np.cos(a), np.sin(a)])


def n(a):                        # CCW tangent (circulation is counterclockwise)
    return np.array([-np.sin(a), np.cos(a)])


def bezier(p0, p1, p2, p3, m=60):
    t = np.linspace(0.0, 1.0, m)[:, None]
    return ((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1
            + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3)


def resample(poly, ds=0.1):
    d = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    keep = np.concatenate([[True], d > 1e-9])
    poly = poly[keep]
    d = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    S = np.arange(0.0, s[-1], ds)
    out = np.column_stack([np.interp(S, s, poly[:, 0]), np.interp(S, s, poly[:, 1])])
    return out, S


def smooth(x, win):
    if win < 3:
        return x
    pad = win // 2
    xp = np.pad(x, pad, mode="edge")
    return np.convolve(xp, np.ones(win) / win, mode="valid")[: len(x)]


def build_path(arm_in, arm_out, rng, approach=50.0, exit_len=50.0):
    """Dense centerline: entry straight → blend → CCW ring arc → blend → exit straight."""
    phi_e, phi_x = ARMS[arm_in], ARMS[arm_out]
    Rr = R + rng.normal(0.0, 0.5)
    off = LANE_OFF + rng.normal(0.0, 0.25)
    d_in = np.arctan2(off, np.sqrt(Rr ** 2 - off ** 2))
    a_in, a_out = phi_e + d_in, phi_x - d_in
    sweep = (a_out - a_in) % (2 * np.pi)
    if sweep < 0.35:                       # same arm → full loop around the ring
        sweep += 2 * np.pi

    P_far = CTR + (Rr + approach) * u(phi_e) + off * n(phi_e)
    P_near = CTR + (Rr + 9.0) * u(phi_e) + off * n(phi_e)
    Q_in = CTR + Rr * u(a_in)
    Q_out = CTR + Rr * u(a_in + sweep)
    P_onear = CTR + (Rr + 9.0) * u(phi_x) - off * n(phi_x)
    P_ofar = CTR + (Rr + exit_len) * u(phi_x) - off * n(phi_x)
    h = 5.0

    angs = a_in + np.linspace(0.0, sweep, max(int(sweep * Rr / 0.3), 12))
    parts = [
        np.linspace(P_far, P_near, max(int(approach / 0.3), 8)),
        bezier(P_near, P_near - h * u(phi_e), Q_in - h * n(a_in), Q_in),
        CTR + Rr * np.column_stack([np.cos(angs), np.sin(angs)]),
        bezier(Q_out, Q_out + h * n(a_in + sweep), P_onear - h * u(phi_x), P_onear),
        np.linspace(P_onear, P_ofar, max(int(exit_len / 0.3), 8)),
    ]
    poly, _ = resample(np.vstack(parts), ds=0.1)
    poly = np.column_stack([smooth(poly[:, 0], 15), smooth(poly[:, 1], 15)])
    return resample(poly, ds=0.1)


def plan_speed(poly, S, clase, rng, stop=None):
    """Curvature-limited speed profile with accel limits; optional yield stop."""
    vmax, a_lat, a_acc, a_dec = DYN[clase]
    ds = S[1] - S[0]
    g = np.gradient(poly, axis=0)
    psi = np.unwrap(np.arctan2(g[:, 1], g[:, 0]))
    kappa = smooth(np.abs(np.gradient(psi)) / ds, 51)
    vlim = np.minimum(vmax * rng.uniform(0.88, 1.08), np.sqrt(a_lat / np.maximum(kappa, 1e-4)))
    vlim = np.maximum(smooth(vlim, 51), 1.2)
    if stop is not None:                    # hold V_CREEP over hold_s seconds worth of arc
        s_stop, hold_s = stop
        i0 = int(s_stop / ds)
        i1 = i0 + max(int(hold_s * V_CREEP / ds), 3)
        vlim[i0:i1] = V_CREEP
    v = vlim.copy()
    for i in range(1, len(v)):
        v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2 * a_acc * ds))
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * a_dec * ds))
    t = np.concatenate([[0.0], np.cumsum(2 * ds / (v[1:] + v[:-1]))])
    return v, psi, t


def sample_5hz(poly, S, v, psi, t):
    """World-frame series at 5 Hz: position, heading (deg) and velocity."""
    T = np.arange(0.0, t[-1] - 0.05, 1.0 / FREQ)
    s_t = np.interp(T, t, S)
    pos = np.column_stack([np.interp(s_t, S, poly[:, 0]), np.interp(s_t, S, poly[:, 1])])
    psi_t = np.interp(s_t, S, psi)
    v_t = np.interp(T, t, v)
    vel = np.column_stack([v_t * np.cos(psi_t), v_t * np.sin(psi_t)])
    return {"pos": pos, "head": np.degrees(psi_t), "vel": vel, "t": T}


def make_track(arm_in, arm_out, clase, rng, stop_at_entry=None, approach=50.0):
    poly, S = build_path(arm_in, arm_out, rng, approach=approach)
    stop = None
    if stop_at_entry is not None:           # yield line ≈ 6 m outside the ring
        dctr = np.linalg.norm(poly - CTR, axis=1)
        s_stop = S[np.argmax(dctr < R + 6.0)]
        stop = (s_stop, stop_at_entry)
    v, psi, t = plan_speed(poly, S, clase, rng, stop=stop)
    tr = sample_5hz(poly, S, v, psi, t)
    tr["clase"] = clase
    return tr


# ------------------------------------------------------------- model side ---
def load_model():
    ckpt = ROOT / "checkpoints" / "CVAE-TCN_s18042303_f0.pt"
    m = modelos.CVAE_TCN(learned_prior=True, beta=1.0, d_z=2, warmup=10,
                         hidden_tcn=64, kernel=2, seed=18042303)
    m.device = "cuda" if torch.cuda.is_available() else "cpu"
    m.net = m._build_net()
    m.net.load_state_dict(torch.load(ckpt, map_location=m.device))
    m.net.eval()
    return m


def tw(traj, origin, theta):
    """Agent frame → world (same rotation as geometry.to_world)."""
    c, s = np.cos(theta), np.sin(theta)
    x, y = traj[..., 0], traj[..., 1]
    return np.stack([origin[0] + x * c - y * s, origin[1] + x * s + y * c], axis=-1)


def windows_of(tr):
    """Anchors every 1 s → contexts c (T,26) + frames (T,3), exactly as build_dataset."""
    # static3: one-hot in CLASS_ORDER = (car, truck, van) — display names are es
    onehot = np.array({"auto": [1, 0, 0], "camion": [0, 1, 0], "van": [0, 0, 1]}[tr["clase"]],
                      dtype=float)
    N = len(tr["pos"])
    anchors = list(range(OBS - 1, N - PRED, STRIDE))
    C, frames = [], []
    for j in anchors:
        obs_w = tr["pos"][j - OBS + 1: j + 1]
        theta = np.deg2rad(tr["head"][j])
        origin = obs_w[-1]
        obs_a = geometry.to_agent(obs_w, origin, theta)
        vel_a = geometry.rot(-theta) @ tr["vel"][j]
        yaw = ((tr["head"][j] - tr["head"][j - 1] + 180.0) % 360.0 - 180.0) * FREQ
        C.append(data.build_context(obs_a, vel_a, yaw, onehot))
        frames.append([origin[0], origin[1], theta])
    return np.array(C), np.array(frames), anchors


def doc_vehiculo(tr, model, vid, offset=None):
    """One vehicle payload — same contract as the original tracks/<id>.json."""
    C, frames, anchors = windows_of(tr)
    preds = model.predict(C, K=config.K)                     # (T, 20, 20, 2) agent frame
    preds_w = np.stack([tw(preds[i], frames[i, :2], frames[i, 2])
                        for i in range(len(anchors))])
    j = anchors[-1]
    extra = tr["pos"][j + 1: j + PRED + 1][4::5]             # GT at +1, +2, +3, +4 s
    doc = {
        "id": vid, "clase": tr["clase"], "dt_camino": 1.0, "dt_pred": 0.2,
        "camino": np.round(np.column_stack([frames[:, :2], frames[:, 2]]), 3).tolist(),
        "extra": np.round(extra, 2).tolist(),
        "preds": np.round(preds_w, 2).tolist(),
    }
    if offset is not None:
        doc["offset"] = round(float(offset + (OBS - 1) / FREQ), 2)
    return doc


def time_at_angle(tr, target_ang):
    """First time the vehicle is inside the ring near a given ring angle."""
    rel = tr["pos"] - CTR
    d = np.linalg.norm(rel, axis=1)
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    dang = np.abs((ang - target_ang + np.pi) % (2 * np.pi) - np.pi)
    ok = (d < R + 4.0) & (dang < 0.18)
    idx = np.argmax(ok)
    return tr["t"][idx] if ok.any() else None


# ------------------------------------------------------------------ scenes ---
def make_bg(rng):
    """Synthetic 'traffic cloud' along the ring and the 8 lanes (schematic bg)."""
    pts = []
    ang = rng.uniform(0, 2 * np.pi, 2600)
    rad = R + rng.normal(0.0, 1.7, 2600)
    pts.append(CTR + np.column_stack([rad * np.cos(ang), rad * np.sin(ang)]))
    for phi in ARMS:
        for off in (LANE_OFF, -LANE_OFF):
            dist = rng.uniform(R + 1.0, R + 52.0, 400)
            lat = off + rng.normal(0.0, 0.9, 400)
            pts.append(CTR + dist[:, None] * u(phi) + lat[:, None] * n(phi))
    return np.vstack(pts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "tracks").mkdir(parents=True, exist_ok=True)
    (out / "escenas").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    model = load_model()
    print("[demo] checkpoint loaded (CVAE-TCN, learned prior, d_z=2)")

    # ---- singles for the playground: every arm/exit combo flavor + classes ----
    recipes = [
        (0, 1, "auto"), (1, 2, "auto"), (2, 3, "auto"), (3, 0, "auto"),   # 1st exit
        (0, 2, "auto"), (1, 3, "van"), (2, 0, "auto"), (3, 1, "van"),     # 2nd exit
        (0, 3, "camion"), (1, 0, "auto"), (2, 1, "van"), (3, 2, "camion"),  # 3rd exit
        (0, 0, "auto"), (2, 2, "auto"),                                    # full loop
    ]
    indice = []
    for k, (ai, ao, cl) in enumerate(recipes, start=1):
        tr = make_track(ai, ao, cl, rng, approach=rng.uniform(42, 55))
        doc = doc_vehiculo(tr, model, f"s0_t{100 + k}")
        (out / "tracks" / f"{doc['id']}.json").write_text(json.dumps(doc, separators=(",", ":")))
        indice.append({"id": doc["id"], "clase": doc["clase"], "T": len(doc["camino"])})
        print(f"[demo] {doc['id']}: arm {ai}→{ao} clase={cl} T={len(doc['camino'])}")

    # ---- scene: several vehicles on a shared timeline ----
    specs = [(0, 2, "auto", 0.0), (1, 3, "van", 2.0), (2, 0, "auto", 4.5),
             (3, 1, "camion", 7.0), (0, 1, "auto", 10.0)]
    vehs = []
    for k, (ai, ao, cl, t0) in enumerate(specs, start=1):
        tr = make_track(ai, ao, cl, rng, approach=rng.uniform(42, 52))
        vehs.append(doc_vehiculo(tr, model, f"s0_m{k}", offset=t0))
    dur = max(v["offset"] + len(v["camino"]) + 4 for v in vehs)
    multi = {"id": "multi", "titulo": "Several vehicles at once",
             "dur": round(float(dur), 1), "momentos": [], "vehiculos": vehs}
    (out / "escenas" / "multi.json").write_text(json.dumps(multi, separators=(",", ":")))
    print(f"[demo] scene multi: {len(vehs)} vehicles, ~{dur:.0f}s")

    # ---- scene: scripted yield (A waits at the entry while B passes) ----
    trA = make_track(2, 0, "auto", rng, stop_at_entry=4.5, approach=48)
    trB = make_track(1, 3, "van", rng, approach=46)
    dA = np.linalg.norm(trA["pos"] - CTR, axis=1)
    t_stop = float(trA["t"][np.argmax((dA < R + 6.5) & (np.linalg.norm(trA["vel"], axis=1) < 1.0))])
    entry_ang = ARMS[2] + LANE_OFF / R
    tauB = time_at_angle(trB, entry_ang)
    offB = max(t_stop + 2.2 - (tauB if tauB else 8.0), 0.3)
    trC = make_track(3, 1, "auto", rng, approach=50)
    vehs = [doc_vehiculo(trA, model, "s0_i1", offset=0.0),
            doc_vehiculo(trB, model, "s0_i2", offset=offB),
            doc_vehiculo(trC, model, "s0_i3", offset=t_stop + 6.0)]
    vehs[0]["rol"] = "yields"
    vehs[1]["rol"] = "has priority"
    t_resume = float(trA["t"][np.argmax((trA["t"] > t_stop + 2.0)
                                        & (np.linalg.norm(trA["vel"], axis=1) > 2.0))])
    momentos = [
        {"t": round(t_stop, 1), "texto": "The car brakes at the entry: it yields"},
        {"t": round(max(t_stop + 2.2, 0.1), 1), "texto": "The van passes close by — priority inside the ring"},
        {"t": round(max(t_resume, t_stop + 5.0), 1), "texto": "Gap found: the car merges into the roundabout"},
    ]
    dur = max(v["offset"] + len(v["camino"]) + 4 for v in vehs)
    inter = {"id": "interaccion", "titulo": "Yielding at the entry",
             "dur": round(float(dur), 1), "momentos": momentos, "vehiculos": vehs}
    (out / "escenas" / "interaccion.json").write_text(json.dumps(inter, separators=(",", ":")))
    print(f"[demo] scene interaccion: stop at t={t_stop:.1f}s, B offset {offB:.1f}s")

    # ---- roundabout: synthetic cloud + geometry + index ----
    bg = make_bg(rng)
    bounds = [float(bg[:, 0].min()), float(bg[:, 1].min()), float(bg[:, 0].max()), float(bg[:, 1].max())]
    rotonda = {"centro": [round(float(CTR[0]), 2), round(float(CTR[1]), 2)],
               "radio": round(R, 2), "bounds": [round(b, 1) for b in bounds],
               "bg": np.round(bg, 1).tolist(), "tracks": indice}
    (out / "rotonda.json").write_text(json.dumps(rotonda, separators=(",", ":")))
    kb = sum(f.stat().st_size for f in (out / "tracks").glob("*.json")) // 1024
    print(f"[demo] DONE: rotonda.json + {len(indice)} tracks ({kb} KB) + 2 scenes → {out}")


if __name__ == "__main__":
    main()

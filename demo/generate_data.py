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

Realism notes (so it *feels* like drone traffic, not a diagram):
  · lanes sweep tangentially into the ring (one long Bezier per approach,
    long handles) instead of radial spokes with a sharp turn;
  · each arm has its own character (length, skew, lane offset) — asymmetric;
  · the background "traffic cloud" is built the same way the original was:
    positions sampled from ~110 ghost vehicles driving every arm→exit combo;
  · driving stats are matched to real recordings: ring speeds of ~4-5 m/s,
    a personal cruise of 6-7.8 m/s that telegraphs the roundabout, COMFORT
    braking (~1.3 m/s²), yield/queue creep-holds at the entries, and slow
    speed wander;
  · windows are tracker-clean (heading = path tangent, smooth speeds): the
    fan width the model produces tracks how clean the observed kinematics
    are — with pristine windows the fans are tight and confident, matching
    the original demo's statistics (fan spread, pruning survival, minFDE).

Output (same JSON contract as the original playground):
    rotonda.json            — geometry + traffic cloud + track index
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
MERGE = 0.42                    # rad downstream/upstream of the arm where lanes touch the ring

# Per-arm road character: angle, corridor length beyond the ring, skew of the
# far heading (bows the whole corridor — entry and exit lanes stay PARALLEL,
# like one road that only flares into a Y near the ring), lane offset.
# E/W long, N/S short → wide asymmetric frame like a real drone crop.
ARM = [
    {"phi": np.deg2rad(8.0),   "d_in": 44.0, "d_out": 46.0, "skew": +0.24, "off": 3.5},
    {"phi": np.deg2rad(97.0),  "d_in": 24.0, "d_out": 21.0, "skew": -0.30, "off": 3.3},
    {"phi": np.deg2rad(183.0), "d_in": 42.0, "d_out": 38.0, "skew": +0.16, "off": 3.6},
    {"phi": np.deg2rad(272.0), "d_in": 27.0, "d_out": 30.0, "skew": -0.20, "off": 3.4},
]

CLASSES = ["auto", "camion", "van"]            # display names used by the app
DYN = {                          # vmax (m/s), a_lat, a_acc, a_dec (m/s²)
    "auto":   (9.4, 2.3, 1.3, 1.4),            # comfort accel/braking — humans
    "van":    (8.6, 2.1, 1.2, 1.3),            # brake EARLY and gently, and the
    "camion": (7.4, 1.6, 0.9, 1.1),            # model expects exactly that
}

OBS, PRED, STRIDE, FREQ = config.OBS, config.PRED, config.STRIDE, config.FREQ_HZ


def u(a):
    return np.array([np.cos(a), np.sin(a)])


def n(a):                        # CCW tangent (circulation is counterclockwise)
    return np.array([-np.sin(a), np.cos(a)])


def bezier(p0, p1, p2, p3, m=120):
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


def entry_sweep(arm, rng, Rr):
    """One long tangential Bezier from the far end of the corridor to the merge point."""
    a_in = arm["phi"] + MERGE + rng.normal(0.0, 0.03)
    off = arm["off"] + rng.normal(0.0, 0.35)
    far_dir = -u(arm["phi"] + arm["skew"])                 # heading inward at the far end
    p_far = CTR + (R + arm["d_in"]) * u(arm["phi"] + arm["skew"] * 0.55) + off * n(arm["phi"])
    q = CTR + Rr * u(a_in)
    c1 = p_far + arm["d_in"] * rng.uniform(0.40, 0.52) * far_dir
    c2 = q - rng.uniform(15.0, 20.0) * n(a_in)
    return bezier(p_far, c1, c2, q), a_in


def exit_sweep(arm, rng, Rr):
    """The mirror image: tangential departure from the ring out along the SAME
    corridor as the entry (parallel lanes, one road)."""
    a_out = arm["phi"] - MERGE + rng.normal(0.0, 0.03)
    off = arm["off"] + rng.normal(0.0, 0.35)
    out_dir = u(arm["phi"] + arm["skew"])                  # heading outward at the far end
    p_far = CTR + (R + arm["d_out"]) * u(arm["phi"] + arm["skew"] * 0.55) - off * n(arm["phi"])
    q = CTR + Rr * u(a_out)
    c1 = q + rng.uniform(10.0, 14.0) * n(a_out)
    c2 = p_far - arm["d_out"] * rng.uniform(0.40, 0.52) * out_dir
    return bezier(q, c1, c2, p_far), a_out


def build_path(arm_in, arm_out, rng, ring_sd=0.8):
    """Dense polyline entry-sweep → CCW ring arc → exit-sweep, with lateral wiggle.

    Returns (poly, S, s_merge): s_merge = arc length where the vehicle touches the ring
    (the yield line lives a couple of meters before it).
    """
    Rr = R + rng.normal(0.0, ring_sd)
    ein, a_in = entry_sweep(ARM[arm_in], rng, Rr)
    eout, a_out = exit_sweep(ARM[arm_out], rng, Rr)
    sweep = (a_out - a_in) % (2 * np.pi)
    if sweep < 0.30:                       # same arm → full loop around the ring
        sweep += 2 * np.pi
    angs = a_in + np.linspace(0.0, sweep, max(int(sweep * Rr / 0.3), 12))
    arc = CTR + Rr * np.column_stack([np.cos(angs), np.sin(angs)])
    s_merge = float(np.sum(np.linalg.norm(np.diff(ein, axis=0), axis=1)))

    poly, S = resample(np.vstack([ein, arc, eout]), ds=0.1)
    # lateral wiggle: drivers don't hold the lane center perfectly
    ph = rng.uniform(0.0, 2 * np.pi, 2)
    w = (0.09 * np.sin(2 * np.pi * S / rng.uniform(40.0, 60.0) + ph[0])
         + 0.05 * np.sin(2 * np.pi * S / rng.uniform(15.0, 25.0) + ph[1]))
    g = np.gradient(poly, axis=0)
    nrm = np.column_stack([-g[:, 1], g[:, 0]])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    poly = poly + nrm * w[:, None]

    poly = np.column_stack([smooth(poly[:, 0], 15), smooth(poly[:, 1], 15)])
    poly, S = resample(poly, ds=0.1)
    return poly, S, s_merge


def plan_speed(poly, S, clase, rng, holds=()):
    """Tracker-clean speed profile: curvature-limited, capped at a per-vehicle
    RING SPEED (real circulating traffic sits at ~4.5-6 m/s regardless of what
    lateral acceleration would allow), accel/decel-limited, with a slow wander
    and creep-holds (yields/queues) baked in as slow zones.

    Why a planner and not a model-in-the-loop rollout: the fan width the demo
    shows is a function of how CLEAN the observed kinematics are — feeding the
    checkpoint windows with tracker-like smoothness is what reproduces the
    original's tight, confident fans (verified by feature ablation: replacing
    the observed past with a perfect arc collapses the fan to the model's
    floor). A rollout re-injects step noise and erratic speed patterns, and
    the model reads that as an unpredictable driver.
    """
    vmax, a_lat, a_acc, a_dec = DYN[clase]
    ds = S[1] - S[0]
    g = np.gradient(poly, axis=0)
    psi = np.unwrap(np.arctan2(g[:, 1], g[:, 0]))
    kappa = smooth(np.abs(np.gradient(psi)) / ds, 51)
    d_ctr = np.linalg.norm(poly - CTR, axis=1)
    ring_v = rng.uniform(3.6, 5.4)                      # personal circulating speed
    cruise = rng.uniform(6.0, 7.8)                      # approach/exit cruise — real
    vlim = np.minimum(vmax * rng.uniform(0.90, 1.05),   # drivers already telegraph
                      np.sqrt(a_lat / np.maximum(kappa, 1e-4)))   # the roundabout
    vlim = np.minimum(vlim, cruise)
    vlim = np.where(d_ctr < R + 7.0, np.minimum(vlim, ring_v), vlim)
    vlim = np.maximum(smooth(vlim, 51), 0.9)
    z = smooth(np.cumsum(rng.normal(0.0, 1.0, len(vlim))), 201)
    z = (z - z.mean()) / (z.std() + 1e-9)
    vlim = vlim * (1.0 + 0.05 * z)
    for h_s, dur, vc in holds:                          # creep-hold: vc m/s over ~dur s
        i0 = int(max(h_s, 0.0) / ds)
        i1 = i0 + max(int(max(vc, 0.15) * dur / ds), 3)
        vlim[i0:i1] = vc
    v = vlim.copy()
    for i in range(1, len(v)):
        v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2 * a_acc * ds))
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * a_dec * ds))
    t = np.concatenate([[0.0], np.cumsum(2 * ds / (v[1:] + v[:-1]))])
    return v, psi, t


ONEHOT = {"auto": [1, 0, 0], "camion": [0, 1, 0], "van": [0, 0, 1]}


def sample_5hz(poly, S, v, psi, t):
    """World-frame series at 5 Hz. Heading = path tangent and velocity = v·tangent,
    exactly consistent with the positions — pristine, tracker-like windows."""
    T = np.arange(0.0, t[-1] - 0.05, 1.0 / FREQ)
    s_t = np.interp(T, t, S)
    pos = np.column_stack([np.interp(s_t, S, poly[:, 0]), np.interp(s_t, S, poly[:, 1])])
    psi_t = np.interp(s_t, S, np.degrees(psi))
    v_t = np.interp(T, t, v)
    rad = np.radians(psi_t)
    vel = np.column_stack([v_t * np.cos(rad), v_t * np.sin(rad)])
    return {"pos": pos, "head": psi_t, "vel": vel, "t": T}


def make_track(arm_in, arm_out, clase, rng, model=None, hesitate=False, stop_at_entry=None,
               trim_after=32):
    poly, S, s_merge = build_path(arm_in, arm_out, rng)
    holds = []
    if stop_at_entry is not None:          # scripted yield ~6 m before touching the ring
        holds.append([s_merge - rng.uniform(5.5, 7.0), stop_at_entry, 0.25])
    elif hesitate:                          # queue/yield creep at the entry
        holds.append([s_merge - rng.uniform(3.5, 7.0), rng.uniform(2.0, 6.0),
                      rng.uniform(0.15, 0.6)])
    v, psi, t = plan_speed(poly, S, clase, rng, holds=holds)
    tr = sample_5hz(poly, S, v, psi, t)
    tr["clase"] = clase
    # demo-sized tracks: once well past the ring, cut the tail
    lim = trim_after * STRIDE + OBS
    if len(tr["pos"]) > lim:
        d = np.linalg.norm(tr["pos"] - CTR, axis=1)
        beyond = np.where(d[lim:] > R + 10.0)[0]
        cut = lim + (int(beyond[0]) if len(beyond) else len(d) - lim - 1)
        if d[min(cut, len(d) - 1)] > R + 10.0:
            for k in ("pos", "head", "vel", "t"):
                tr[k] = tr[k][:cut]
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
    onehot = np.array(ONEHOT[tr["clase"]], dtype=float)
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
def deconflict(trs, offs, min_gap=3.5, skip=()):
    """Nudge later vehicles' start offsets so no two are ever closer than
    min_gap on the shared timeline (pairs in `skip` are exempt — e.g. the
    scripted yield, whose closeness is the point)."""
    offs = list(offs)
    for i in range(1, len(trs)):
        for _ in range(12):
            clash = False
            for j in range(i):
                if (j, i) in skip or (i, j) in skip:
                    continue
                t0 = max(offs[i], offs[j])
                t1 = min(offs[i] + trs[i]["t"][-1], offs[j] + trs[j]["t"][-1])
                tt = np.arange(t0, t1, 0.4)
                if not len(tt):
                    continue
                ia = np.clip(np.round((tt - offs[i]) * FREQ).astype(int), 0, len(trs[i]["pos"]) - 1)
                ib = np.clip(np.round((tt - offs[j]) * FREQ).astype(int), 0, len(trs[j]["pos"]) - 1)
                if np.min(np.linalg.norm(trs[i]["pos"][ia] - trs[j]["pos"][ib], axis=1)) < min_gap:
                    clash = True
                    break
            if not clash:
                break
            offs[i] += 1.3
    return offs


def make_bg(rng, n_ghosts=110, target=6200):
    """Traffic cloud built like the original one: positions sampled from ghost
    vehicles driving every arm→exit combo (corridors and density emerge naturally),
    plus small queues creeping at a couple of entries."""
    combos = [(i, j) for i in range(4) for j in range(4) if i != j]
    pts = []
    for k in range(n_ghosts):
        ai, ao = combos[k % len(combos)] if k % 9 else (k % 4, k % 4)  # a few full loops
        poly, _, _ = build_path(ai, ao, rng, ring_sd=2.1)   # two ring lanes → wide annulus
        sel = poly[:: int(2.2 / 0.1)]
        pts.append(sel + rng.normal(0.0, 0.5, sel.shape))
    for arm_i in (0, 2):                      # queues on the long arms
        arm = ARM[arm_i]
        for q in range(14):
            dist = R + 6.0 + q * rng.uniform(5.2, 6.4)
            if dist > R + arm["d_in"] - 3:
                break
            p = CTR + dist * u(arm["phi"] + arm["skew"] * 0.35) + arm["off"] * n(arm["phi"])
            pts.append(p + rng.normal(0.0, 0.55, (rng.integers(2, 5), 2)))
    P = np.vstack(pts)
    if len(P) > target:
        P = P[rng.choice(len(P), target, replace=False)]
    return P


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
        (0, 1, "auto"), (1, 2, "auto"), (2, 3, "auto"), (3, 0, "auto"),     # 1st exit
        (0, 2, "auto"), (1, 3, "van"), (2, 0, "auto"), (3, 1, "van"),       # 2nd exit
        (0, 3, "camion"), (1, 0, "auto"), (2, 1, "van"), (3, 2, "camion"),  # 3rd exit
        (0, 0, "auto"), (2, 2, "auto"),                                     # full loop
        (0, 2, "camion"), (2, 0, "van"), (1, 0, "auto"), (3, 2, "auto"),    # repeats, new style
    ]
    indice = []
    for k, (ai, ao, cl) in enumerate(recipes, start=1):
        tr = make_track(ai, ao, cl, rng, model, hesitate=rng.random() < 0.55)
        doc = doc_vehiculo(tr, model, f"s0_t{100 + k}")
        (out / "tracks" / f"{doc['id']}.json").write_text(json.dumps(doc, separators=(",", ":")))
        indice.append({"id": doc["id"], "clase": doc["clase"], "T": len(doc["camino"])})
        vmed = float(np.median(np.linalg.norm(tr["vel"], axis=1)))
        print(f"[demo] {doc['id']}: arm {ai}→{ao} clase={cl} T={len(doc['camino'])} vmed={vmed:.1f}")

    # ---- scene: several vehicles on a shared timeline ----
    specs = [(0, 2, "auto", 0.0), (1, 3, "van", 2.0), (2, 0, "auto", 4.5),
             (3, 1, "camion", 7.0), (0, 1, "auto", 10.0)]
    trs = [make_track(ai, ao, cl, rng, model, hesitate=rng.random() < 0.5, trim_after=26)
           for ai, ao, cl, _ in specs]
    offs = deconflict(trs, [t0 for *_, t0 in specs])
    vehs = [doc_vehiculo(tr, model, f"s0_m{k}", offset=off)
            for k, (tr, off) in enumerate(zip(trs, offs), start=1)]
    dur = max(v["offset"] + len(v["camino"]) + 4 for v in vehs)
    multi = {"id": "multi", "titulo": "Several vehicles at once",
             "dur": round(float(dur), 1), "momentos": [], "vehiculos": vehs}
    (out / "escenas" / "multi.json").write_text(json.dumps(multi, separators=(",", ":")))
    print(f"[demo] scene multi: {len(vehs)} vehicles, offsets {[round(o,1) for o in offs]}, ~{dur:.0f}s")

    # ---- scene: scripted yield (A waits at the entry while B passes) ----
    trA = make_track(2, 0, "auto", rng, model, stop_at_entry=4.5, trim_after=26)
    trB = make_track(1, 3, "van", rng, model, trim_after=26)
    dA = np.linalg.norm(trA["pos"] - CTR, axis=1)
    t_stop = float(trA["t"][np.argmax((dA < R + 10.0) & (np.linalg.norm(trA["vel"], axis=1) < 1.0))])
    entry_ang = ARM[2]["phi"] + MERGE
    tauB = time_at_angle(trB, entry_ang)
    offB = max(t_stop + 2.2 - (tauB if tauB else 8.0), 0.3)
    trC = make_track(3, 1, "auto", rng, model, hesitate=True, trim_after=26)
    offs = deconflict([trA, trB, trC], [0.0, offB, t_stop + 6.0], skip={(0, 1)})
    vehs = [doc_vehiculo(trA, model, "s0_i1", offset=offs[0]),
            doc_vehiculo(trB, model, "s0_i2", offset=offs[1]),
            doc_vehiculo(trC, model, "s0_i3", offset=offs[2])]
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

    # ---- roundabout: traffic cloud + geometry + index ----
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

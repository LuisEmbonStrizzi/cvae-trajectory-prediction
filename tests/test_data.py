"""
test_data.py — Tests del módulo src/data.py (pipeline completo, en UN solo archivo)
==================================================================================

Consolida lo que antes estaba dividido en test_data_pipeline.py + test_data_split.py.
Cubre: carga (build_rec2loc, load_tracks/_meta, audit_recordings), filtros
(filter_class, filter_motion, require_min_length), ventaneo (subsample, make_windows),
marco-agente (normalize_agent) y — comentados hasta implementarlos — contexto/exit_id/
split/anti-leakage/orquestador.

Datos SINTÉTICOS + fixtures con CSV de juguete (monkeypatch de config.TRACKS_DIR):
NO depende del dataset rounD real.

Cómo correr (desde PF_Trayectorias/, con el venv activado):
    python -m pytest tests/test_data.py -v

------------------------------------------------------------------------------
⚠️  Con el código actual fallan los tests de las funciones que todavía tienen bug
    (los fallos son la validación funcionando: te marcan qué arreglar). Al
    corregir cada bug, su test pasa. Fixes pendientes conocidos:
      • build_rec2loc          → pd.read_csv recibe una LISTA. Fix: [pd.read_csv(p)
                                  for p in sorted(...)] + pd.concat(ignore_index=True).
      • subsample_25_to_5hz    → el assert diffea el DataFrame entero. Fix:
                                  np.diff(sorted_tracks["frame"].to_numpy()).
      • normalize_agent        → tuple(a, b) crashea. Fix: (origin, theta) y
                                  (obs_agent, fut_agent, frame).
------------------------------------------------------------------------------
"""

import numpy as np
import pandas as pd
import pytest

from src import config, data, geometry


# =============================================================================
# Helpers / fixtures
# =============================================================================

def _track_df(frames, tid=1, rid=0):
    """DataFrame de UN track con columnas mínimas (frame + numéricas dummy)."""
    frames = np.asarray(frames)
    return pd.DataFrame({
        "recordingId": rid,
        "trackId": tid,
        "frame": frames,
        "xCenter": frames.astype(float),
        "yCenter": -frames.astype(float),
    })


@pytest.fixture
def fake_tracks_dir(tmp_path, monkeypatch):
    """config.TRACKS_DIR de juguete (monkeypatch). 3 recordingMeta con el mapeo real
    rec00->loc1, rec01->loc2, rec02->loc0. Los tracks/tracksMeta los crea cada test."""
    d = tmp_path / "data"
    d.mkdir()
    pd.DataFrame({"recordingId": [0], "locationId": [1]}).to_csv(d / "00_recordingMeta.csv", index=False)
    pd.DataFrame({"recordingId": [1], "locationId": [2]}).to_csv(d / "01_recordingMeta.csv", index=False)
    pd.DataFrame({"recordingId": [2], "locationId": [0]}).to_csv(d / "02_recordingMeta.csv", index=False)
    monkeypatch.setattr(config, "TRACKS_DIR", d)
    return d


def _fake_map_points(arm_angles_deg, ring_r=15.0):
    """Nube de mapa sintética (como la de load_map_points): anillo (radio ring_r) +
    un brazo por cada ángulo, modelado como abanico fino de ±5° (así un brazo a 0°
    CRUZA el 359/0 y testea el wrap). Cada brazo solo aporta puntos r > EXIT_R_OUT."""
    t = np.linspace(0, 2 * np.pi, 240, endpoint=False)
    pts = [ring_r * np.c_[np.cos(t), np.sin(t)]]                       # anillo (se filtra: r < EXIT_R_OUT)
    for a in arm_angles_deg:
        for da in (-5.0, 0.0, 5.0):                                    # abanico ±5°
            ang = np.deg2rad(a + da)
            r = np.linspace(config.EXIT_R_OUT + 1.0, 40.0, 20)         # solo r > EXIT_R_OUT
            pts.append(np.c_[r * np.cos(ang), r * np.sin(ang)])
    return np.vstack(pts)


def _full_track_df(tid, rid, n=200, x0=0.0, vx=0.5, heading_deg=0.0):
    """Track COMPLETO con todas las columnas que usa build_dataset: posición, heading
    y velocidad. Recto sobre +x a 25 Hz → se mueve (>5 m neto) y 'sale' a ang≈0°.
    `heading_deg` es la columna heading (define la rotación al marco-agente); la velocidad-mundo
    queda sobre +x → con heading≠0 sirve para testear que build_dataset ROTA la velocidad."""
    frames = np.arange(n)
    return pd.DataFrame({
        "recordingId": rid, "trackId": tid, "frame": frames,
        "xCenter": x0 + vx * frames, "yCenter": np.zeros(n),
        "heading": np.full(n, heading_deg),
        "xVelocity": np.full(n, vx * config.RAW_FREQ_HZ), "yVelocity": np.zeros(n),
        "width": 2.0, "length": 4.5,
    })


@pytest.fixture
def fake_dataset(tmp_path, monkeypatch):
    """Dataset sintético completo (3 grabaciones: loc1/loc2/loc0, 2 tracks 'car' c/u de
    200 frames) → build_dataset puede correr end-to-end sin el rounD real."""
    d = tmp_path / "data"
    d.mkdir()
    for rid, loc in [(0, 1), (1, 2), (2, 0)]:
        pd.DataFrame({"recordingId": [rid], "locationId": [loc]}).to_csv(
            d / f"{rid:02d}_recordingMeta.csv", index=False)
        pd.concat([_full_track_df(1, rid), _full_track_df(2, rid, x0=5.0)], ignore_index=True) \
            .to_csv(d / f"{rid:02d}_tracks.csv", index=False)
        pd.DataFrame({"recordingId": [rid, rid], "trackId": [1, 2], "numFrames": [200, 200],
                      "width": [2.0, 2.0], "length": [4.5, 4.5], "class": ["car", "car"]}) \
            .to_csv(d / f"{rid:02d}_tracksMeta.csv", index=False)
    monkeypatch.setattr(config, "TRACKS_DIR", d)
    return d


# =============================================================================
# 1) CARGA
# =============================================================================

def test_build_rec2loc(fake_tracks_dir):
    assert data.build_rec2loc() == {0: 1, 1: 2, 2: 0}


def test_load_tracks_meta(fake_tracks_dir):
    pd.DataFrame({"recordingId": [0, 0], "trackId": [1, 2], "class": ["car", "van"]}) \
        .to_csv(fake_tracks_dir / "00_tracksMeta.csv", index=False)
    df = data.load_tracks_meta(0)
    assert list(df["class"]) == ["car", "van"] and len(df) == 2


def test_load_tracks(fake_tracks_dir):
    _track_df(np.arange(5)).to_csv(fake_tracks_dir / "00_tracks.csv", index=False)
    df = data.load_tracks(0)
    assert {"frame", "xCenter", "yCenter"}.issubset(df.columns) and len(df) == 5


def test_audit_recordings_limpio(fake_tracks_dir):
    _track_df(np.arange(5)).to_csv(fake_tracks_dir / "00_tracks.csv", index=False)
    fila = data.audit_recordings([0]).iloc[0]
    assert fila["n_nan"] == 0 and fila["n_inf"] == 0
    assert fila["n_tracks_no_contiguos"] == 0 and fila["n_tracks"] == 1


def test_audit_recordings_detecta_gap(fake_tracks_dir):
    _track_df([0, 1, 2, 4, 5]).to_csv(fake_tracks_dir / "00_tracks.csv", index=False)
    assert data.audit_recordings([0]).iloc[0]["n_tracks_no_contiguos"] == 1


# =============================================================================
# 2) FILTROS
# =============================================================================

def test_filter_class():
    meta = pd.DataFrame({
        "trackId": [1, 2, 3, 4, 5, 6],
        "class": ["car", "truck", "van", "bus", "pedestrian", "bicycle"],
    })
    out = data.filter_class(meta)
    assert set(out["class"]) == {"car", "truck", "van"} and len(out) == 3


def test_require_min_length():
    assert data.require_min_length(config.MIN_FRAMES) is True
    assert data.require_min_length(config.MIN_FRAMES - 1) is False
    assert data.require_min_length(10_000) is True
    assert data.require_min_length(0) is False


def test_filter_motion():
    movil = np.array([[0.0, 0.0], [10.0, 0.0]])     # disp 10 m > 5 → se mueve
    quieto = np.array([[0.0, 0.0], [1.0, 1.0]])      # ~1.41 m < 5 → estacionario
    assert data.filter_motion(movil)
    assert not data.filter_motion(quieto)


# =============================================================================
# 3) SUBMUESTREO + VENTANEO
# =============================================================================

def test_subsample_contiguo():
    out = data.subsample_25_to_5hz(_track_df(np.arange(30)), stride=5)
    assert list(out["frame"]) == [0, 5, 10, 15, 20, 25]


def test_subsample_detecta_gap():
    with pytest.raises(AssertionError):
        data.subsample_25_to_5hz(_track_df([0, 1, 2, 4, 5]), stride=2)


def test_make_windows_basico():
    assert data.make_windows(30, obs=10, pred=20, stride=5) == [0]
    assert data.make_windows(29, obs=10, pred=20, stride=5) == []
    assert data.make_windows(45, obs=10, pred=20, stride=5) == [0, 5, 10, 15]
    assert len(data.make_windows(100, obs=10, pred=20, stride=5)) == 15


def test_make_windows_stride1():
    assert data.make_windows(31, obs=10, pred=20, stride=1) == [0, 1]


# =============================================================================
# 4) MARCO-AGENTE
# =============================================================================

def test_normalize_agent_roundtrip():
    obs = np.array([[1.0, 1.0], [2.0, 2.0], [5.0, 3.0]])
    fut = np.array([[6.0, 3.0], [7.0, 4.0]])
    obs_a, fut_a, frame = data.normalize_agent(obs, fut, heading_obs_end_deg=30.0)
    origin, theta = frame
    np.testing.assert_allclose(obs_a[-1], [0.0, 0.0], atol=1e-9)             # el "ahora" → origen
    np.testing.assert_allclose(geometry.to_world(obs_a, origin, theta), obs, atol=1e-9)  # round-trip
    np.testing.assert_allclose(geometry.to_world(fut_a, origin, theta), fut, atol=1e-9)


# =============================================================================
# TODO — CONTEXTO / exit_id / ORQUESTADOR  (descomentar al implementar)
# =============================================================================

def test_build_context_dimension_y_layout():
    """c (26,) con el layout Opción A: obs(20) | vel_agent(2) | yaw(1) | static3 one-hot(3)."""
    c = data.build_context(np.zeros((config.OBS, 2)), vel_agent=np.array([5.0, 0.0]),
                           yaw_rate_t=0.3, static3=np.array([1.0, 0.0, 0.0]))
    assert c.shape == (config.D_C,)                                   # == 26
    np.testing.assert_allclose(c[:config.OBS * 2], 0.0)               # obs aplanado (20)
    np.testing.assert_allclose(c[config.OBS * 2:config.OBS * 2 + 2], [5.0, 0.0])  # vel_agent (2)
    assert c[config.OBS * 2 + 2] == 0.3                               # yaw_rate (1)
    np.testing.assert_allclose(c[-3:], [1.0, 0.0, 0.0])               # static3 one-hot (3)

def test_derive_exit_ids_sectores():
    """exit_id anclado al MAPA: auto-detecta los brazos del .xodr (sin fijar k) y
    asigna cada salida al más cercano; maneja el brazo que cruza 0°."""
    map_points = _fake_map_points([0.0, 120.0, 240.0])              # un brazo cruza 0°
    exit_angles = np.array([2.0, 358.0, 119.0, 121.0, 238.0, 242.0])
    labels, arm_angles = data.derive_exit_ids(exit_angles, map_points)
    assert len(arm_angles) == 3                                     # auto-detecta 3 brazos (no fija k)
    assert set(np.unique(labels)) <= {0, 1, 2}
    assert labels[0] == labels[1]                                   # 2° y 358° = mismo brazo (cruza 0°)
    assert labels[2] == labels[3] and labels[4] == labels[5]        # mismos brazos (120°, 240°)
    assert len({int(labels[0]), int(labels[2]), int(labels[4])}) == 3   # tres brazos distintos

def test_build_dataset_subgate_shapes(fake_dataset):
    """SUB-GATE 17 jun: locations=(0,), with_exit_id=False → shapes del contrato (con ventanas)."""
    d = data.build_dataset(locations=(0,), with_exit_id=False)
    N = d["obs"].shape[0]
    assert N > 0                                          # produjo ventanas
    assert d["obs"].shape[1:] == (config.OBS, 2)
    assert d["fut"].shape[1:] == (config.PRED, 2)
    assert d["y"].shape == (N, config.D_Y) and d["c"].shape == (N, config.D_C)
    assert d["meta"].shape == (N, 5) and d["frames"].shape == (N, 3)


def test_build_dataset_meta_frames_causal_roundtrip(fake_dataset):
    """meta/frames correctos; y == fut aplanado; c arranca con el obs (causal); frames invierten al mundo."""
    d = data.build_dataset(locations=(0,), with_exit_id=False)
    obs, fut, y, c, meta, frames = (d[k] for k in ("obs", "fut", "y", "c", "meta", "frames"))
    N = obs.shape[0]

    assert set(meta[:, 2]) == {0}                         # solo loc0
    assert set(meta[:, 0]) == {2}                         # recordingId = la grabación de loc0
    assert (meta[:, 3] == -1).all()                       # sub-gate → exit_id sin asignar
    np.testing.assert_allclose(y, fut.reshape(N, -1))     # y = fut aplanado
    # c es causal: sus primeros 20 valores SON el obs en marco-agente (no usa el futuro)
    np.testing.assert_allclose(c[:, :config.OBS * 2], obs.reshape(N, -1), atol=1e-6)
    # layout Opción A: bloque velocidad (acá heading=0 → vel_agente = vel_mundo = (12.5, 0))
    assert np.allclose(c[:, config.OBS * 2:config.OBS * 2 + 2], [0.5 * config.RAW_FREQ_HZ, 0.0], atol=1e-6)
    # static3 = one-hot válido; 'car' → primer slot de config.CLASS_ORDER
    assert np.all(c[:, -3:].sum(axis=1) == 1) and set(np.unique(c[:, -3:])) <= {0.0, 1.0}
    assert np.allclose(c[:, -3:], [1.0, 0.0, 0.0])
    # frames des-normalizan: el "ahora" (último obs) vuelve al origin guardado
    origin, theta = frames[0, :2], frames[0, 2]
    np.testing.assert_allclose(geometry.to_world(obs[0], origin, theta)[-1], origin, atol=1e-6)


def test_build_dataset_zero_shot_locations(fake_dataset):
    """locations=(0,1,2): las 3 rotondas aparecen en meta[:,2] (loc1/loc2 = zero-shot)."""
    d = data.build_dataset(locations=(0, 1, 2), with_exit_id=False)
    assert set(d["meta"][:, 2]) == {0, 1, 2}


def test_build_dataset_with_exit_id(fake_dataset, monkeypatch):
    """with_exit_id=True asigna exit_id (>=0) — mapa sintético, sin leer .xodr."""
    monkeypatch.setattr(data, "load_map_points",
                        lambda loc: _fake_map_points([0.0, 90.0, 180.0, 270.0]))
    d = data.build_dataset(locations=(0,), with_exit_id=True)
    assert (d["meta"][:, 3] >= 0).all()                   # todas las ventanas etiquetadas
    assert (d["meta"][:, 3] != -1).all()                  # ya no es el placeholder


def test_build_dataset_velocidad_rotada_al_marco_agente(tmp_path, monkeypatch):
    """La velocidad en c está EN MARCO-AGENTE (rot(-θ)·v_mundo), no en el mundo. Con heading=90° y
    velocidad-mundo sobre +x, el bloque velocidad debe salir (0, -speed): el auto 'mira' al norte
    pero se mueve a su derecha. Es lo que protege el zero-shot (ver Preguntas/17)."""
    d = tmp_path / "data"
    d.mkdir()
    pd.DataFrame({"recordingId": [2], "locationId": [0]}).to_csv(d / "02_recordingMeta.csv", index=False)
    _full_track_df(1, 2, heading_deg=90.0).to_csv(d / "02_tracks.csv", index=False)
    pd.DataFrame({"recordingId": [2], "trackId": [1], "numFrames": [200],
                  "width": [2.0], "length": [4.5], "class": ["car"]}).to_csv(d / "02_tracksMeta.csv", index=False)
    monkeypatch.setattr(config, "TRACKS_DIR", d)

    c = data.build_dataset(locations=(0,), with_exit_id=False)["c"]
    speed = 0.5 * config.RAW_FREQ_HZ                       # vx-mundo = 12.5
    assert np.allclose(c[:, config.OBS * 2:config.OBS * 2 + 2], [0.0, -speed], atol=1e-6)


def test_cache_load_npz_roundtrip_dict_completo(tmp_path):
    """cache_npz guarda cada array bajo su key (con **); load_npz devuelve el dict y valida el contrato."""
    arrays = {"obs": np.zeros((3, config.OBS, 2)), "c": np.ones((3, config.D_C)),
              "y": np.arange(3 * config.D_Y).reshape(3, config.D_Y).astype(float)}
    p = tmp_path / "sub" / "loc0.npz"                     # subcarpeta inexistente → cache_npz la crea
    data.cache_npz(arrays, p)
    out = data.load_npz(p)
    assert set(out.keys()) == set(arrays.keys())          # cada array bajo su propia key
    for k in arrays:
        np.testing.assert_array_equal(out[k], arrays[k])


def test_load_npz_detecta_contrato_roto(tmp_path):
    """load_npz levanta AssertionError si c no tiene D_C columnas (.npz viejo/incompatible)."""
    p = tmp_path / "malo.npz"
    np.savez_compressed(p, c=np.zeros((3, config.D_C - 1)))   # c con shape equivocado
    with pytest.raises(AssertionError):
        data.load_npz(p)


# =============================================================================
# TODO — SPLIT + ANTI-LEAKAGE  (inciso 1.5; descomentar al implementar el split)
# =============================================================================

def _rec2loc_sintetico():
    """rec2loc tipo rounD: rec0->loc1, rec1->loc2, rec2..23->loc0 (desbalance 22/1/1)."""
    r2l = {0: 1, 1: 2}
    r2l.update({r: 0 for r in range(2, 24)})
    return r2l


def test_split_sin_trayectorias_compartidas():
    """assert_no_leakage: pasa si ninguna (recordingId, trackId) se repite entre splits,
    y levanta AssertionError si una misma track cae en dos particiones."""
    # meta = columnas [recordingId, trackId] por ventana ; split_of = bucket de cada ventana
    meta_ok = np.array([[2, 0], [2, 0], [2, 1], [3, 0], [5, 3], [5, 3]])
    split_ok = np.array(["train", "train", "train", "val", "test", "test"])
    data.assert_no_leakage(meta_ok, split_ok)            # caso limpio → NO levanta

    meta_leak = np.array([[2, 0], [2, 0], [2, 0], [5, 3]])
    split_leak = np.array(["train", "train", "test", "test"])   # (2,0) en train Y test
    with pytest.raises(AssertionError):
        data.assert_no_leakage(meta_leak, split_leak)


def test_split_por_grabacion_no_por_ventana():
    """group_kfold_by_recording: por fold, train/val/test son DISJUNTOS por grabación y cubren
    loc0; las 22 grabaciones pasan por test exactamente una vez a lo largo de los k folds."""
    rec2loc = _rec2loc_sintetico()
    out = data.group_kfold_by_recording(rec2loc, k=5, seed=config.SEED)
    loc0 = sorted(r for r, l in rec2loc.items() if l == 0)

    assert len(out["folds"]) == 5
    cobertura_test = []
    for f in out["folds"]:
        tr, va, te = set(f["train"]), set(f["val"]), set(f["test"])
        assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)  # disjuntos dentro del fold
        assert tr | va | te == set(loc0)                 # cubren loc0 (sin sobra ni falta)
        assert len(va) == 1                              # 1 grabación de inner-val
        cobertura_test += f["test"]
    assert sorted(cobertura_test) == loc0                # cada grabación: test exactamente 1 vez

def test_contexto_c_es_causal(fake_dataset):
    """c se arma SOLO con obs + escalares del 'ahora'; el futuro NO entra (build_context no lo recibe)."""
    import inspect
    params = inspect.signature(data.build_context).parameters
    assert "fut" not in params and "future" not in params          # no hay forma de pasar el futuro
    d = data.build_dataset(locations=(0,), with_exit_id=False)
    N = d["obs"].shape[0]
    np.testing.assert_allclose(d["c"][:, :config.OBS * 2], d["obs"].reshape(N, -1), atol=1e-6)  # c[:20]=obs


def test_dimensiones_contrato(fake_dataset):
    """obs (N,10,2) · fut (N,20,2) · c (N,26) · y (N,40); D_Y==PRED*2; suma de bloques de c == D_C."""
    assert config.D_Y == config.PRED * 2
    assert config.OBS * 2 + 2 + 1 + 3 == config.D_C                # bloques Opción A: obs|vel|yaw|static3 = 26
    d = data.build_dataset(locations=(0,), with_exit_id=False)
    N = d["obs"].shape[0]
    assert d["obs"].shape == (N, config.OBS, 2) and d["fut"].shape == (N, config.PRED, 2)
    assert d["c"].shape == (N, config.D_C) and d["y"].shape == (N, config.D_Y)


def test_exit_id_no_entra_en_c(fake_dataset, monkeypatch):
    """exit_id vive en meta (etiqueta); nunca en c: build_context no lo recibe y c sigue siendo (·,26)."""
    import inspect
    assert "exit_id" not in inspect.signature(data.build_context).parameters
    monkeypatch.setattr(data, "load_map_points",
                        lambda loc: _fake_map_points([0.0, 90.0, 180.0, 270.0]))
    d = data.build_dataset(locations=(0,), with_exit_id=True)
    assert d["c"].shape[1] == config.D_C                           # c NO creció por el exit_id
    assert (d["meta"][:, 3] >= 0).all()                            # exit_id está en meta, aparte

def test_zero_shot_loc1_loc2_separados():
    """loc1/loc2 (1 grabación c/u) van a sus buckets zero-shot y NUNCA entran a train/val/test."""
    rec2loc = _rec2loc_sintetico()
    out = data.group_kfold_by_recording(rec2loc, k=5, seed=config.SEED)

    assert out["zeroshot_loc1"] == [0]                   # la grabación de loc1
    assert out["zeroshot_loc2"] == [1]                   # la grabación de loc2
    for f in out["folds"]:
        usadas = set(f["train"]) | set(f["val"]) | set(f["test"])
        assert 0 not in usadas and 1 not in usadas       # zero-shot fuera de todos los folds

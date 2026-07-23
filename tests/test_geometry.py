"""
test_geometry.py — Tests de src/geometry.py (pytest).

Correr desde PF_Trayectorias/ con el venv activado:
    python -m pytest tests/test_geometry.py -v
"""
import numpy as np
import pytest

from src import geometry as g


# =============================================================================
# wrap360
# =============================================================================
def test_wrap360_escalares():
    assert np.isclose(g.wrap360(370), 10.0)
    assert np.isclose(g.wrap360(-5), 355.0)
    assert np.isclose(g.wrap360(720), 0.0)
    assert np.isclose(g.wrap360(359.9), 359.9)


def test_wrap360_array():
    out = g.wrap360(np.array([359.9, 0.1, 370.0, -5.0]))
    assert np.allclose(out, [359.9, 0.1, 10.0, 355.0])


# =============================================================================
# unwrap_deg  (para yaw-rate: sin saltos 359->0)
# =============================================================================
def test_unwrap_deg_sin_saltos():
    h = np.array([350.0, 355.0, 0.0, 5.0, 10.0])     # cruza 360
    out = g.unwrap_deg(h)
    diffs = np.diff(out)
    # cada paso es +5° en radianes, sin pico falso por el wrap
    assert np.allclose(diffs, np.deg2rad(5.0)), f"diffs={diffs}"


# =============================================================================
# heading_to_sincos  (docstring: escalar -> (2,) ; array (N,) -> (N, 2))
# =============================================================================
def test_heading_to_sincos_escalar():
    assert np.allclose(g.heading_to_sincos(0.0), [0.0, 1.0], atol=1e-9)
    assert np.allclose(g.heading_to_sincos(90.0), [1.0, 0.0], atol=1e-9)


def test_heading_to_sincos_array_shape():
    h = np.array([0.0, 90.0, 45.0])
    out = g.heading_to_sincos(h)
    assert out.shape == (3, 2), f"docstring dice (N,2)=(3,2), obtuve {out.shape}"
    assert np.allclose(out[0], [0.0, 1.0], atol=1e-9)
    s45 = np.sin(np.deg2rad(45.0))
    assert np.allclose(out[2], [s45, s45], atol=1e-9)


# =============================================================================
# rot
# =============================================================================
def test_rot_identidad_y_cuarto():
    assert np.allclose(g.rot(0.0), np.eye(2))
    assert np.allclose(g.rot(np.pi / 2), [[0, -1], [1, 0]], atol=1e-9)


# =============================================================================
# to_agent  (recentra al presente y alinea el heading a +x)
# =============================================================================
def test_to_agent_origen_a_cero():
    o = np.array([50.0, -40.0]); th = 1.2
    out = g.to_agent(o.reshape(1, 2), o, th)
    assert np.allclose(out, [[0.0, 0.0]], atol=1e-9)


def test_to_agent_alinea_heading_a_x():
    o = np.array([50.0, -40.0]); th = 1.2
    adelante = o + np.array([np.cos(th), np.sin(th)])     # 1 m en la dirección del heading
    out = g.to_agent(adelante.reshape(1, 2), o, th)
    assert np.allclose(out, [[1.0, 0.0]], atol=1e-9), f"out={out}"


# =============================================================================
# to_world  (INVERSA EXACTA de to_agent)  -- el test crítico
# =============================================================================
def test_roundtrip_origen_cero():
    # con origin=0 el round-trip aísla SOLO la rotación
    rng = np.random.default_rng(0)
    traj = rng.normal(size=(30, 2)) * 20
    o = np.zeros(2); th = 1.2
    assert np.allclose(g.to_world(g.to_agent(traj, o, th), o, th), traj, atol=1e-9)


def test_roundtrip_general():
    # caso real: origin = posición en t=obs_end (NO cero)
    rng = np.random.default_rng(1)
    traj = rng.normal(size=(30, 2)) * 20
    o = traj[9].copy(); th = 1.2
    back = g.to_world(g.to_agent(traj, o, th), o, th)
    assert np.allclose(back, traj, atol=1e-9), \
        "to_world NO recupera el original cuando origin != 0"


# =============================================================================
# ring_center  (centroide iterativo del anillo)
# =============================================================================
def test_ring_center_recupera_centro_conocido():
    center = np.array([50.0, -40.0])
    ang = np.linspace(0, 2 * np.pi, 240, endpoint=False)
    anillo = center + 20.0 * np.c_[np.cos(ang), np.sin(ang)]          # radio 20
    # carriles de aproximación: sesgan el promedio crudo hacia +x
    aprox = center + np.c_[np.linspace(40, 70, 60), np.zeros(60)]
    pts = np.vstack([anillo, aprox])
    c = g.ring_center(pts)
    assert np.allclose(c, center, atol=1.0), f"centro estimado={c}, esperado={center}"


# =============================================================================
# polar_angle
# =============================================================================
def test_polar_angle_cardinales():
    c = np.zeros(2)
    assert np.isclose(g.polar_angle(np.array([1.0, 0.0]), c), 0.0)
    assert np.isclose(g.polar_angle(np.array([0.0, 1.0]), c), 90.0)
    assert np.isclose(g.polar_angle(np.array([-1.0, 0.0]), c), 180.0)
    assert np.isclose(g.polar_angle(np.array([0.0, -1.0]), c), 270.0)


# =============================================================================
# polar_exit  (último punto: si está fuera -> ángulo ; si está dentro -> None)
# =============================================================================
def test_polar_exit_sale():
    c = np.zeros(2)
    traj = np.array([[0.0, 0.0], [10.0, 0.0], [30.0, 0.0]])   # termina en r=30 > r_out
    assert np.isclose(g.polar_exit(traj, c), 0.0)


def test_polar_exit_no_sale():
    c = np.zeros(2)
    traj = np.array([[30.0, 0.0], [10.0, 0.0], [5.0, 0.0]])   # termina en r=5 < r_out
    assert g.polar_exit(traj, c) is None


# =============================================================================
# CASOS BORDE (ronda 2) — buscando el "error que seguro queda"
# =============================================================================

def test_wrap360_siempre_en_rango():
    # wrap360 debe devolver SIEMPRE [0, 360). El borde sucio: un negativo diminuto
    # (mat. da 360-eps, que en float puede redondear a 360.0 -> fuera de rango).
    vals = np.array([0.0, 360.0, -360.0, 720.0, -1e-16, -1e-9, 359.9999999])
    out = g.wrap360(vals)
    assert np.all(out >= 0.0) and np.all(out < 360.0), f"valores fuera de [0,360): {out}"


def test_heading_to_sincos_norma_y_valores():
    for h, esp in [(0.0, [0, 1]), (90.0, [1, 0]), (180.0, [0, -1]), (270.0, [-1, 0])]:
        sc = g.heading_to_sincos(h)
        assert np.allclose(sc, esp, atol=1e-9), f"h={h}: {sc} != {esp}"
        assert np.isclose(sc[0] ** 2 + sc[1] ** 2, 1.0)           # norma unitaria
    out = g.heading_to_sincos(np.array([0.0, 90.0, 45.0]))         # array -> (N,2)
    assert out.shape == (3, 2)


def test_rot_propiedades():
    for th in [0.0, 0.3, np.pi / 2, np.pi, -1.1, 2 * np.pi + 0.5]:
        R = g.rot(th)
        assert np.allclose(R @ g.rot(-th), np.eye(2), atol=1e-9)   # inversa = rot(-th)
        assert np.isclose(np.linalg.det(R), 1.0)                    # rotación pura (det 1)
        assert np.allclose(R.T, g.rot(-th), atol=1e-9)              # transpuesta = inversa


def test_to_world_directo():
    # to_world correcto en términos ABSOLUTOS: un punto '3 m adelante' en marco-agente
    # vuelve a  o + 3*(cosθ, sinθ)  en el mundo.
    o = np.array([80.0, -47.0]); th = 1.1
    esp = (o + 3.0 * np.array([np.cos(th), np.sin(th)])).reshape(1, 2)
    assert np.allclose(g.to_world(np.array([[3.0, 0.0]]), o, th), esp, atol=1e-9)


@pytest.mark.parametrize("th", [0.0, 0.7, np.pi, -2.0, 2 * np.pi + 0.4])
def test_roundtrip_varios_thetas(th):
    rng = np.random.default_rng(7)
    traj = rng.normal(size=(40, 2)) * 30 + np.array([80.0, -47.0])   # escala/posición rounD
    o = traj[9].copy()
    back = g.to_world(g.to_agent(traj, o, th), o, th)
    assert np.allclose(back, traj, atol=1e-8), f"round-trip falla con theta={th}"


def test_to_agent_preserva_forma():
    rng = np.random.default_rng(3)
    traj = rng.normal(size=(30, 2))
    assert g.to_agent(traj, traj[9].copy(), 0.5).shape == (30, 2)


def test_ring_center_otro_centro_y_sesgo():
    center = np.array([80.0, -47.0]); R = 18.0
    ang = np.linspace(0, 2 * np.pi, 480, endpoint=False)
    anillo = center + R * np.c_[np.cos(ang), np.sin(ang)]            # anillo denso, todos los ángulos
    arm = center + np.c_[np.linspace(40, 70, 60), np.zeros(60)]      # carril de aproximación (sesgo)
    c = g.ring_center(np.vstack([anillo, arm]))
    assert c.shape == (2,)
    assert np.allclose(c, center, atol=1.5), f"centro estimado={c}, esperado={center}"


def test_polar_angle_diagonales_y_centro():
    c0 = np.zeros(2)
    assert np.isclose(g.polar_angle(np.array([1.0, 1.0]), c0), 45.0)
    assert np.isclose(g.polar_angle(np.array([-1.0, 1.0]), c0), 135.0)
    assert np.isclose(g.polar_angle(np.array([-1.0, -1.0]), c0), 225.0)
    assert np.isclose(g.polar_angle(np.array([1.0, -1.0]), c0), 315.0)
    c = np.array([50.0, -40.0])                                      # centro != origen
    assert np.isclose(g.polar_angle(np.array([51.0, -40.0]), c), 0.0)
    assert np.isclose(g.polar_angle(np.array([50.0, -39.0]), c), 90.0)


def test_polar_exit_diagonal_y_corta_adentro():
    c = np.array([50.0, -40.0])
    sale = c + 30.0 * np.array([np.cos(np.deg2rad(135)), np.sin(np.deg2rad(135))])
    traj_sale = np.array([c + [40.0, 0.0], c + [5.0, 0.0], sale])    # sale hacia ~135°
    assert np.isclose(g.polar_exit(traj_sale, c), 135.0, atol=1.0)
    traj_corta = np.array([c + [40.0, 0.0], c + [8.0, 0.0], c + [4.0, 0.0]])  # entra y se corta adentro
    assert g.polar_exit(traj_corta, c) is None

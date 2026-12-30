import numpy as np

from conftest import make_camera
from tiny_splat.camera import Camera, look_at, orbit_cameras


def test_look_at_is_rotation_and_centers_target():
    R, t = look_at([2.0, -3.0, 1.5], [0.1, 0.2, -0.3])
    assert np.allclose(R @ R.T, np.eye(3))
    assert np.isclose(np.linalg.det(R), 1.0)
    cam = Camera(64, 48, 50.0, 50.0, 32.0, 24.0, R, t)
    uv, z = cam.project(np.array([[0.1, 0.2, -0.3]]))
    assert np.allclose(uv, [[32.0, 24.0]]) and z[0] > 0
    assert np.allclose(cam.center, [2.0, -3.0, 1.5])


def test_look_at_straight_down():
    R, _ = look_at([0, 0, 5.0], [0, 0, 0])
    assert np.allclose(R @ R.T, np.eye(3))
    assert np.allclose(R[2], [0, 0, -1])


def test_image_axes_follow_opencv():
    cam = make_camera(eye=(5.0, 0.0, 0.0))  # looking down -x with z up
    uv, _ = cam.project(np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]))
    assert uv[0, 1] < cam.cy          # world up is image up (smaller v)
    assert uv[1, 0] > cam.cx          # facing -x with z up, world +y is on the right


def test_blender_round_trip():
    rng = np.random.default_rng(1)
    for _ in range(5):
        cam = make_camera(eye=rng.normal(size=3) * 3 + 0.1)
        back = Camera.from_blender(cam.to_blender(), cam.width, cam.height,
                                   2 * np.arctan(cam.width / (2 * cam.fx)))
        assert np.allclose(back.R, cam.R) and np.allclose(back.t, cam.t)
        assert np.isclose(back.fx, cam.fx)


def test_blender_camera_looks_down_minus_z():
    c2w = np.eye(4)
    c2w[:3, 3] = [0, 0, 4.0]
    cam = Camera.from_blender(c2w, 100, 100, 0.69)
    uv, z = cam.project(np.array([[0.0, 0.0, 0.0]]))
    assert np.allclose(uv, [[50, 50]]) and np.isclose(z[0], 4.0)
    assert np.isclose(cam.tan_fovx, np.tan(0.345)) and np.isclose(cam.tan_fovy, cam.tan_fovx)


def test_scaled_and_orbit():
    cam = make_camera().scaled(2.0)
    assert (cam.width, cam.height) == (80, 72) and np.isclose(cam.fx, 80.0)
    cams = orbit_cameras(8, 4.0, 30.0, 50, 50, 0.7)
    for c in cams:
        assert np.isclose(np.linalg.norm(c.center), 4.0)
        uv, _ = c.project(np.zeros((1, 3)))
        assert np.allclose(uv, [[25, 25]])
    assert np.isclose(cams[0].center[2], 4.0 * np.sin(np.radians(30)))

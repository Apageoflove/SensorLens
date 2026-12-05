"""Synthetic tests for the NumPy-only PnP solver."""
import numpy as np
import pytest

from sensorlens.camera import Camera
from sensorlens.pnp import _pixels_to_rays, _validate_camera, estimate_pnp


def _pose(rotvec=(0.0, 0.0, 0.0), translation=(0.0, 0.0, 0.0)):
    angle = np.linalg.norm(rotvec)
    axis = np.asarray(rotvec, dtype=float)
    if angle > 0:
        axis = axis / angle
    x, y, z = axis
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    R = np.eye(3) + np.sin(angle) * cross + (1.0 - np.cos(angle)) * (cross @ cross)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = translation
    return T


def _scene(T_parent_camera, n=24, seed=4):
    """Generate parent-frame points with depth variation and an off-axis view."""
    rng = np.random.default_rng(seed)
    points_camera = np.column_stack([
        rng.uniform(-2.4, 2.4, n),
        rng.uniform(-1.5, 1.5, n),
        rng.uniform(5.0, 14.0, n),
    ])
    points_camera[:min(6, n)] = np.array([
        [-1.0, -0.5, 6.0], [1.0, -0.5, 6.0], [0.0, 1.0, 6.0],
        [-1.0, 0.5, 10.0], [1.0, 0.5, 10.0], [0.0, -1.0, 12.0],
    ])[:min(6, n)]
    points_parent = points_camera @ T_parent_camera[:3, :3].T + T_parent_camera[:3, 3]
    return points_parent


def _camera_points(points_parent, T_parent_camera):
    """Invert p_parent = R p_camera + t for synthetic pixel generation."""
    points_parent = np.asarray(points_parent, dtype=np.float64)
    return (points_parent - T_parent_camera[:3, 3]) @ T_parent_camera[:3, :3]


def _assert_recovered(result, expected_T, expected_inliers, n, tolerance=2e-5):
    assert result["converged"], result["message"]
    assert set(result) == {
        "T_parent_camera", "inliers", "residuals_px", "rms_px", "inlier_count", "converged", "message"
    }
    T = result["T_parent_camera"]
    assert T.shape == (4, 4)
    assert np.allclose(T[3], [0.0, 0.0, 0.0, 1.0], atol=1e-12)
    assert np.linalg.det(T[:3, :3]) == pytest.approx(1.0, abs=1e-10)
    assert np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-10)
    assert np.allclose(T, expected_T, atol=tolerance)
    assert result["inliers"].dtype == np.bool_
    assert result["inliers"].shape == (n,)
    assert np.array_equal(result["inliers"], expected_inliers)
    assert result["inlier_count"] == int(expected_inliers.sum())
    assert result["residuals_px"].shape == (n,)
    assert np.all(result["residuals_px"][result["inliers"]] < 1e-5)
    assert result["rms_px"] == pytest.approx(
        np.sqrt(np.mean(result["residuals_px"][result["inliers"]] ** 2)), abs=1e-12
    )
    assert result["rms_px"] < 1e-5
    assert isinstance(result["message"], str) and result["message"]


def test_exact_pinhole_recovery():
    camera = Camera(640, 480, [[700.0, 4.0, 321.0], [0.0, 710.0, 239.0], [0.0, 0.0, 1.0]])
    expected_T = _pose((0.10, -0.16, 0.07), (0.35, -0.20, 0.15))
    points = _scene(expected_T)
    pixels, _, valid = camera.project(_camera_points(points, expected_T))
    assert valid.all()
    expected_inliers = np.ones(len(points), dtype=bool)

    result = estimate_pnp(points, pixels, camera, min_points=6, iterations=100, seed=3)
    _assert_recovered(result, expected_T, expected_inliers, len(points))
    # Repeated runs must be bit-for-bit deterministic.
    repeated = estimate_pnp(points, pixels, camera, min_points=6, iterations=100, seed=3)
    np.testing.assert_array_equal(result["T_parent_camera"], repeated["T_parent_camera"])
    np.testing.assert_array_equal(result["inliers"], repeated["inliers"])


def test_opencv_distorted_recovery():
    camera = Camera(
        800, 600,
        [[620.0, 2.0, 401.0], [0.0, 615.0, 298.0], [0.0, 0.0, 1.0]],
        "opencv", [-0.16, 0.035, 0.0015, -0.002, 0.004],
    )
    expected_T = _pose((-0.13, 0.08, 0.19), (-0.40, 0.30, -0.20))
    points = _scene(expected_T, n=30)
    pixels, _, valid = camera.project(_camera_points(points, expected_T))
    assert valid.all()

    result = estimate_pnp(points, pixels, camera, iterations=150, seed=7)
    _assert_recovered(result, expected_T, np.ones(len(points), dtype=bool), len(points), tolerance=2e-4)


def test_opencv_eight_coefficients_and_large_parent_translation():
    camera = Camera(
        800, 600,
        [[620.0, 2.0, 401.0], [0.0, 615.0, 298.0], [0.0, 0.0, 1.0]],
        "opencv", [-0.12, 0.01, 0.001, -0.0005, 0.002, 0.0001, -0.00001, 0.000001],
    )
    expected_T = _pose((-0.13, 0.08, 0.19), (-400.0, 300.0, -200.0))
    points = _scene(expected_T, n=30)
    pixels, _, valid = camera.project(_camera_points(points, expected_T))
    assert valid.all()

    result = estimate_pnp(points, pixels, camera, iterations=150, seed=7)
    _assert_recovered(result, expected_T, np.ones(len(points), dtype=bool), len(points), tolerance=2e-4)


def test_t_pre_is_composed_with_the_estimated_camera_to_parent_pose():
    camera = Camera(
        640, 480, [[650.0, 0.0, 320.0], [0.0, 655.0, 240.0], [0.0, 0.0, 1.0]],
        "opencv", [-0.08, 0.01, 0.0005, -0.0005, 0.001],
        T_pre=_pose((0.03, -0.02, 0.01), (0.02, -0.01, 0.03)),
    )
    expected_T = _pose((-0.08, 0.06, 0.04), (0.25, -0.10, 0.15))
    points = _scene(expected_T, n=22)
    pixels, _, valid = camera.project(_camera_points(points, expected_T))
    assert valid.all()

    result = estimate_pnp(points, pixels, camera, iterations=120, seed=19)
    _assert_recovered(result, expected_T, np.ones(len(points), dtype=bool), len(points), tolerance=2e-4)


def test_fisheye_recovery_including_point_behind_camera():
    # Moderate coefficients keep the KB polynomial monotone through 100 degrees.
    camera = Camera(1600, 1200, [[430.0, 0.0, 800.0], [0.0, 425.0, 600.0], [0.0, 0.0, 1.0]],
                    "fisheye", [0.012, -0.001, 0.00008, -0.000003])
    expected_T = _pose((0.07, -0.05, -0.09), (0.15, 0.10, -0.05))
    points = _scene(expected_T, n=28)
    # Replace one point with a camera-space ray at 96 degrees.  Its z is
    # negative, so a pinhole-only PnP implementation cannot recover it.
    angle = np.deg2rad(96.0)
    behind = np.array([[5.0 * np.sin(angle), 0.0, 5.0 * np.cos(angle)]])
    points = np.vstack([points, behind @ expected_T[:3, :3].T + expected_T[:3, 3]])
    pixels, _, valid = camera.project(_camera_points(points, expected_T))
    assert valid.all()
    K, dist, _, _ = _validate_camera(camera)
    _, valid_rays = _pixels_to_rays(pixels, camera, K, dist)
    assert valid_rays.all()
    assert behind[0, 2] < 0.0
    assert behind[0, 0] / behind[0, 2] < 0.0
    expected_inliers = np.ones(len(points), dtype=bool)

    result = estimate_pnp(points, pixels, camera, iterations=180, seed=11)
    _assert_recovered(result, expected_T, expected_inliers, len(points), tolerance=5e-4)


def test_outliers_are_rejected_and_scored_by_count_then_rms():
    camera = Camera(800, 600, [[650.0, 0.0, 400.0], [0.0, 655.0, 300.0], [0.0, 0.0, 1.0]])
    expected_T = _pose((0.05, 0.10, -0.03), (0.20, -0.15, 0.10))
    points = _scene(expected_T, n=32)
    pixels, _, valid = camera.project(_camera_points(points, expected_T))
    assert valid.all()
    outlier_indices = np.array([2, 8, 15, 21, 29])
    pixels[outlier_indices] += np.array([[90.0, -70.0], [-110.0, 50.0], [130.0, 40.0],
                                         [-80.0, -90.0], [60.0, 100.0]])
    expected_inliers = np.ones(len(points), dtype=bool)
    expected_inliers[outlier_indices] = False

    result = estimate_pnp(points, pixels, camera, threshold_px=2.0, iterations=250, seed=13)
    _assert_recovered(result, expected_T, expected_inliers, len(points), tolerance=1e-4)


def test_insufficient_and_degenerate_inputs_are_rejected():
    camera = Camera(640, 480, [[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    expected_T = _pose()
    points = _scene(expected_T, n=5)
    pixels, _, valid = camera.project(_camera_points(points, expected_T))
    assert valid.all()
    with pytest.raises(ValueError, match="at least 6"):
        estimate_pnp(points, pixels, camera)
    with pytest.raises(ValueError, match="at least 10"):
        estimate_pnp(points[:5], pixels[:5], camera, min_points=10)

    planar = np.array([[x, y, 8.0] for x in (-1.0, 0.0, 1.0) for y in (-0.7, 0.0, 0.7)])
    pixels, _, valid = camera.project(planar)
    assert valid.all()
    failed = estimate_pnp(planar, pixels, camera, iterations=30)
    assert not failed["converged"]
    assert failed["inlier_count"] == 0
    assert failed["message"]
    np.testing.assert_array_equal(failed["T_parent_camera"], np.eye(4))
    np.testing.assert_array_equal(failed["inliers"], np.zeros(len(planar), dtype=bool))
    assert np.isinf(failed["residuals_px"]).all()

    collinear = np.array([[x, 0.0, 7.0] for x in (-2.0, -1.0, 0.0, 1.0, 2.0, 3.0)])
    pixels, _, valid = camera.project(collinear)
    assert valid.all()
    failed = estimate_pnp(collinear, pixels, camera, iterations=30)
    assert not failed["converged"]
    assert failed["inlier_count"] == 0

    coincident = np.repeat([[1.0, 0.5, 6.0]], 8, axis=0)
    pixels, _, valid = camera.project(coincident)
    assert valid.all()
    failed = estimate_pnp(coincident, pixels, camera, iterations=30)
    assert not failed["converged"]
    assert failed["inlier_count"] == 0


def test_invalid_inputs_are_rejected():
    camera = Camera(640, 480, [[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    points = _scene(_pose(), n=8)
    pixels, _, _ = camera.project(points)

    with pytest.raises(ValueError, match="shape"):
        estimate_pnp(points[:, :2], pixels, camera)
    with pytest.raises(ValueError, match="shape"):
        estimate_pnp(points, pixels[:, :1], camera)
    with pytest.raises(ValueError, match="same number"):
        estimate_pnp(points, pixels[:-1], camera)
    with pytest.raises(ValueError, match="finite"):
        estimate_pnp(points + np.nan, pixels, camera)
    with pytest.raises(ValueError, match="finite"):
        estimate_pnp(points, pixels + np.inf, camera)
    with pytest.raises(ValueError, match="focal lengths"):
        estimate_pnp(points, pixels, Camera(640, 480, [[0.0, 0, 320], [0, 600, 240], [0, 0, 1]]))
    with pytest.raises(ValueError, match="bottom row"):
        estimate_pnp(points, pixels, Camera(640, 480, [[600, 0, 320], [0, 600, 240], [0, 0, 2]]))
    with pytest.raises(ValueError, match="finite"):
        estimate_pnp(points, pixels, Camera(640, 480, [[600, 0, 320], [0, 600, 240], [0, 0, 1]], "pinhole", [np.nan]))
    with pytest.raises(ValueError, match="finite 3x3"):
        estimate_pnp(points, pixels, Camera(640, 480, [[np.nan, 0, 320], [0, 600, 240], [0, 0, 1]]))
    with pytest.raises(ValueError, match="focal lengths"):
        estimate_pnp(points, pixels, Camera(640, 480, [[600, 0, 320], [0, -600, 240], [0, 0, 1]]))
    with pytest.raises(ValueError, match="T_pre"):
        estimate_pnp(points, pixels, Camera(640, 480, camera.K, T_pre=np.full((4, 4), np.nan)))
    with pytest.raises(ValueError, match="fisheye"):
        estimate_pnp(points, pixels, Camera(640, 480, camera.K, "fisheye", [0.0] * 5))
    with pytest.raises(ValueError, match="min_points"):
        estimate_pnp(points, pixels, camera, min_points=5)
    with pytest.raises(ValueError, match="min_points"):
        estimate_pnp(points, pixels, camera, min_points=6.5)
    with pytest.raises(ValueError, match="iterations"):
        estimate_pnp(points, pixels, camera, iterations=0)
    with pytest.raises(ValueError, match="iterations"):
        estimate_pnp(points, pixels, camera, iterations=True)
    with pytest.raises(ValueError, match="seed"):
        estimate_pnp(points, pixels, camera, seed=-1)
    with pytest.raises(ValueError, match="seed"):
        estimate_pnp(points, pixels, camera, seed=1.5)
    with pytest.raises(ValueError, match="threshold_px"):
        estimate_pnp(points, pixels, camera, threshold_px=0.0)
    with pytest.raises(ValueError, match="threshold_px"):
        estimate_pnp(points, pixels, camera, threshold_px=np.nan)
    with pytest.raises(ValueError, match="camera must"):
        estimate_pnp(points, pixels, object())

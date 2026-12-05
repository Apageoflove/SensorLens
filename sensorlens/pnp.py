"""NumPy-only perspective-n-point estimation for :class:`sensorlens.camera.Camera`.

The estimated transform is ``T_parent_camera`` and follows the same convention as
the rest of SensorLens: it maps a point expressed in camera coordinates into the
camera's parent coordinate system.  Pixel coordinates are the original,
unscaled image coordinates.

The implementation uses deterministic RANSAC with six-point minimal samples, a
linear DLT initialization, and a finite-difference Gauss-Newton refinement of
camera-ray directions.  It deliberately has no OpenCV or SciPy dependency.
"""
from __future__ import annotations

import operator

import numpy as np

from sensorlens.camera import Camera


_MIN_SAMPLE = 6


def _integer_parameter(name: str, value, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}") from exc
    if result < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(result)


def _validate_camera(camera: Camera):
    if not isinstance(camera, Camera):
        raise ValueError("camera must be a sensorlens.camera.Camera instance")
    K = np.asarray(camera.K, dtype=np.float64)
    if K.shape != (3, 3) or not np.all(np.isfinite(K)):
        raise ValueError("camera.K must be a finite 3x3 matrix")
    if not np.allclose(K[2], [0.0, 0.0, 1.0], rtol=0.0, atol=1e-12):
        raise ValueError("camera.K must have bottom row [0, 0, 1]")
    if K[0, 0] <= 0.0 or K[1, 1] <= 0.0:
        raise ValueError("camera focal lengths K[0,0] and K[1,1] must be positive")

    dist = np.asarray(camera.dist, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(dist)):
        raise ValueError("camera.dist must contain only finite values")
    if camera.model not in ("pinhole", "opencv", "fisheye"):
        raise ValueError(f"unsupported camera model {camera.model!r}")
    if camera.model == "fisheye" and dist.size > 4:
        raise ValueError("fisheye camera supports at most four distortion coefficients")
    if camera.model == "opencv" and dist.size > 8:
        raise ValueError("OpenCV camera supports at most eight distortion coefficients")

    R_pre = np.eye(3)
    t_pre = np.zeros(3)
    if camera.T_pre is not None:
        T_pre = np.asarray(camera.T_pre, dtype=np.float64)
        if T_pre.shape != (4, 4) or not np.all(np.isfinite(T_pre)):
            raise ValueError("camera.T_pre must be a finite 4x4 matrix")
        if not np.allclose(T_pre[3], [0.0, 0.0, 0.0, 1.0], rtol=0.0, atol=1e-12):
            raise ValueError("camera.T_pre must have bottom row [0, 0, 0, 1]")
        R_pre = T_pre[:3, :3]
        t_pre = T_pre[:3, 3]
        if not np.allclose(R_pre.T @ R_pre, np.eye(3), rtol=0.0, atol=1e-6):
            raise ValueError("camera.T_pre rotation must be orthonormal")
        if abs(np.linalg.det(R_pre) - 1.0) > 1e-6:
            raise ValueError("camera.T_pre must be a proper rigid transform")
    return K, dist, R_pre, t_pre


def _opencv_forward(x: np.ndarray, y: np.ndarray, coeffs: np.ndarray):
    """OpenCV distortion and its analytic 2x2 Jacobian."""
    k1, k2, p1, p2, k3, k4, k5, k6 = coeffs
    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2
    num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
    den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        radial = num / den
        xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y

        dnum_dx = 2.0 * x * (k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4)
        dnum_dy = 2.0 * y * (k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4)
        dden_dx = 2.0 * x * (k4 + 2.0 * k5 * r2 + 3.0 * k6 * r4)
        dden_dy = 2.0 * y * (k4 + 2.0 * k5 * r2 + 3.0 * k6 * r4)
        drad_dx = (dnum_dx * den - num * dden_dx) / (den * den)
        drad_dy = (dnum_dy * den - num * dden_dy) / (den * den)

        jxx = radial + x * drad_dx + 2.0 * p1 * y + 6.0 * p2 * x
        jxy = x * drad_dy + 2.0 * p1 * x + 2.0 * p2 * y
        jyx = y * drad_dx + 2.0 * p1 * x + 2.0 * p2 * y
        jyy = radial + y * drad_dy + 6.0 * p1 * y + 2.0 * p2 * x
    return xd, yd, jxx, jxy, jyx, jyy


def _invert_opencv(xd: np.ndarray, yd: np.ndarray, camera: Camera, coeffs: np.ndarray):
    """Numerically invert OpenCV distortion with safeguarded Newton steps."""
    x = xd.copy()
    y = yd.copy()
    active = np.ones(x.size, dtype=bool)

    for _ in range(80):
        xh, yh, jxx, jxy, jyx, jyy = _opencv_forward(x, y, coeffs)
        ex = xh - xd
        ey = yh - yd
        cost = ex * ex + ey * ey
        done = np.maximum(np.abs(ex), np.abs(ey)) <= 2e-13
        active &= ~done
        if not np.any(active):
            break

        det = jxx * jyy - jxy * jyx
        safe = np.isfinite(det) & (np.abs(det) > 1e-14)
        dx = np.empty_like(x)
        dy = np.empty_like(y)
        dx[safe] = (-jyy[safe] * ex[safe] + jxy[safe] * ey[safe]) / det[safe]
        dy[safe] = (jyx[safe] * ex[safe] - jxx[safe] * ey[safe]) / det[safe]
        # A gradient step is safer than dividing by a nearly singular Jacobian.
        dx[~safe] = -0.05 * (jxx[~safe] * ex[~safe] + jyx[~safe] * ey[~safe])
        dy[~safe] = -0.05 * (jxy[~safe] * ex[~safe] + jyy[~safe] * ey[~safe])
        bad_step = ~np.isfinite(dx) | ~np.isfinite(dy)
        dx[bad_step] = 0.0
        dy[bad_step] = 0.0
        finite_step = ~bad_step
        active &= finite_step

        # Trust-region cap followed by per-point backtracking.
        step_norm = np.hypot(dx, dy)
        cap = np.minimum(1.0, 1.0 / np.maximum(step_norm, 1e-300))
        dx *= cap
        dy *= cap
        alpha = np.ones_like(x)
        accepted = np.zeros_like(active)
        next_x = x.copy()
        next_y = y.copy()
        for _ in range(14):
            tx = x + alpha * dx
            ty = y + alpha * dy
            txh, tyh, _, _, _, _ = _opencv_forward(tx, ty, coeffs)
            tcost = (txh - xd) ** 2 + (tyh - yd) ** 2
            take = active & ~accepted & np.isfinite(tcost) & (tcost < cost)
            next_x[take] = tx[take]
            next_y[take] = ty[take]
            accepted |= take
            alpha = np.where(accepted, alpha, 0.5 * alpha)
            if np.all(accepted[active]):
                break
        x[accepted] = next_x[accepted]
        y[accepted] = next_y[accepted]
        # No decreasing step means this target is outside the invertible branch.
        active &= accepted

    xh, yh, _, _, _, _ = _opencv_forward(x, y, coeffs)
    error = np.maximum(np.abs(xh - xd), np.abs(yh - yd))
    radius = np.hypot(x, y)
    valid = np.isfinite(error) & (error <= 1e-9) & (radius < camera._valid_limit)
    return x, y, valid


def _invert_fisheye(xd: np.ndarray, yd: np.ndarray, camera: Camera, coeffs: np.ndarray):
    """Invert the monotone Kannala-Brandt polynomial with Newton/bisection."""
    theta_d = np.hypot(xd, yd)
    limit = float(camera._valid_limit)
    if not np.isfinite(limit) or limit <= 0.0:
        return np.zeros_like(xd), np.zeros_like(yd), np.zeros_like(xd), np.zeros_like(xd, dtype=bool)

    def polynomial(theta):
        t2 = theta * theta
        return theta * (1.0 + coeffs[0] * t2 + coeffs[1] * t2**2 + coeffs[2] * t2**3 + coeffs[3] * t2**4)

    def derivative(theta):
        t2 = theta * theta
        return 1.0 + 3.0 * coeffs[0] * t2 + 5.0 * coeffs[1] * t2**2 + 7.0 * coeffs[2] * t2**3 + 9.0 * coeffs[3] * t2**4

    max_target = float(polynomial(np.asarray(limit)))
    # Vectorized per-point Newton with explicit bracket masks.  Keep separate
    # arrays for pending points so a failed Newton step cannot corrupt the
    # bisection bounds of another point.
    valid = np.isfinite(theta_d) & (theta_d <= max_target)
    lo = np.zeros_like(theta_d)
    hi = np.full_like(theta_d, limit)
    theta = np.where(valid & (theta_d > 1e-15), 0.5 * (lo + hi), 0.0)
    pending = valid & (theta_d > 1e-15)
    for _ in range(80):
        error = polynomial(theta) - theta_d
        done = pending & (np.abs(error) <= 2e-14)
        pending &= ~done
        if not np.any(pending):
            break
        above = pending & (error > 0.0)
        below = pending & ~above
        hi[above] = theta[above]
        lo[below] = theta[below]
        deriv = derivative(theta)
        newton = theta - error / np.maximum(deriv, 1e-300)
        usable = pending & np.isfinite(newton) & (newton > lo) & (newton < hi)
        improved = np.abs(polynomial(np.where(usable, newton, theta)) - theta_d) < np.abs(error)
        take_newton = usable & improved
        take_bisect = pending & ~take_newton
        theta[take_newton] = newton[take_newton]
        theta[take_bisect] = 0.5 * (lo[take_bisect] + hi[take_bisect])

    valid &= np.isfinite(theta) & (np.abs(polynomial(theta) - theta_d) <= 1e-10)
    valid |= (theta_d <= 1e-15)
    scale = np.zeros_like(theta_d)
    nonzero = valid & (theta_d > 1e-15)
    scale[nonzero] = np.sin(theta[nonzero]) / theta_d[nonzero]
    x = scale * xd
    y = scale * yd
    z = np.where(valid, np.cos(theta), 0.0)
    x[~valid] = 0.0
    y[~valid] = 0.0
    return x, y, z, valid


def _pixels_to_rays(pixels: np.ndarray, camera: Camera, K: np.ndarray, dist: np.ndarray):
    """Undistort pixels to unit rays in the post-``T_pre`` optical frame."""
    du = pixels[:, 0] - K[0, 2]
    dv = pixels[:, 1] - K[1, 2]
    yd = dv / K[1, 1]
    xd = (du - K[0, 1] * yd) / K[0, 0]

    if camera.model == "pinhole" or dist.size == 0:
        x, y, z = xd, yd, np.ones_like(xd)
        valid = np.isfinite(x) & np.isfinite(y)
    elif camera.model == "opencv":
        coeffs = np.zeros(8)
        coeffs[: dist.size] = dist
        x, y, valid = _invert_opencv(xd, yd, camera, coeffs)
        z = np.ones_like(x)
    else:
        coeffs = np.zeros(4)
        coeffs[: dist.size] = dist
        x, y, z, valid = _invert_fisheye(xd, yd, camera, coeffs)

    rays = np.stack([x, y, z], axis=1)
    norms = np.linalg.norm(rays, axis=1)
    valid &= np.isfinite(norms) & (norms > 1e-15)
    rays[valid] /= norms[valid, None]
    rays[~valid] = 0.0
    return rays, valid


def _project_optical(points_optical: np.ndarray, camera: Camera):
    finite = np.all(np.isfinite(points_optical), axis=1)
    safe = np.where(finite[:, None], points_optical, 0.0)
    X, Y, Z = safe[:, 0], safe[:, 1], safe[:, 2]
    if camera.model == "fisheye":
        radius = np.hypot(X, Y)
        theta = np.arctan2(radius, Z)
        distance = np.linalg.norm(safe, axis=1)
        xd, yd, model_ok = camera._fisheye(X, Y, theta, radius)
        front = distance > 1e-12
    else:
        front = Z > 1e-12
        zs = np.where(front, Z, 1.0)
        xd, yd, model_ok = camera.distort(X / zs, Y / zs)
    fx, fy, s = camera.K[0, 0], camera.K[1, 1], camera.K[0, 1]
    u = fx * xd + s * yd + camera.K[0, 2]
    v = fy * yd + camera.K[1, 2]
    valid = front & model_ok & finite & np.isfinite(u) & np.isfinite(v)
    uv = np.stack([u, v], axis=1)
    uv[~valid] = np.nan
    return uv, valid


def _reproject(points_parent: np.ndarray, camera: Camera, params: np.ndarray, R_pre: np.ndarray, t_pre: np.ndarray):
    R = _rotvec_to_R(params[:3])
    points_camera = (points_parent - params[3:]) @ R
    points_optical = points_camera @ R_pre.T + t_pre
    return _project_optical(points_optical, camera)


def _pixel_residuals(points_parent: np.ndarray, pixels: np.ndarray, camera: Camera, params: np.ndarray,
                     R_pre: np.ndarray, t_pre: np.ndarray):
    uv, valid = _reproject(points_parent, camera, params, R_pre, t_pre)
    residuals = np.linalg.norm(uv - pixels, axis=1)
    residuals[~valid] = np.inf
    return residuals


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _rotvec_to_R(rotvec: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(rotvec))
    if theta < 1e-8:
        theta2 = theta * theta
        a = 1.0 - theta2 / 6.0 + theta2 * theta2 / 120.0
        b = 0.5 - theta2 / 24.0 + theta2 * theta2 / 720.0
    else:
        a = np.sin(theta) / theta
        b = (1.0 - np.cos(theta)) / (theta * theta)
    W = _skew(rotvec)
    return np.eye(3) + a * W + b * (W @ W)


def _R_to_rotvec(R: np.ndarray) -> np.ndarray:
    cos_theta = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    theta = float(np.arccos(cos_theta))
    if theta < 1e-8:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.pi - theta < 1e-6:
        symmetric = R + np.eye(3)
        index = int(np.argmax(np.diag(symmetric)))
        axis = symmetric[:, index].copy()
        axis /= max(float(np.linalg.norm(axis)), 1e-300)
        return theta * axis
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return (theta / (2.0 * np.sin(theta))) * axis


def _matrix_to_params(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.concatenate([_R_to_rotvec(R), np.asarray(t, dtype=np.float64)])


def _geometry_is_3d(points: np.ndarray) -> bool:
    if points.shape[0] < _MIN_SAMPLE:
        return False
    centered = points - np.mean(points, axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    return bool(singular[0] > 0.0 and singular[2] > 1e-8 * singular[0])


def _linear_pose(points: np.ndarray, rays: np.ndarray, normalized_dlt: bool):
    """Return a rigid optical->parent seed, or ``None`` for a bad sample.

    The linear system solves ``P X_parent = homogeneous ray``.  Consequently,
    its rotation maps optical coordinates into parent coordinates, including
    the translation: ``X_parent = R X_optical + t``.
    """
    centroid = np.mean(points, axis=0)
    centered = points - centroid
    world_scale = float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))
    if not np.isfinite(world_scale) or world_scale <= 0.0:
        return None
    pn = centered / world_scale
    p1 = np.concatenate([pn, np.ones((pn.shape[0], 1))], axis=1)

    if normalized_dlt:
        if not np.all(rays[:, 2] > 1e-10):
            return None
        q = rays[:, :2] / rays[:, 2, None]
        A = np.zeros((2 * pn.shape[0], 12), dtype=np.float64)
        A[0::2, :4] = p1
        A[0::2, 8:12] = -q[:, 0, None] * p1
        A[1::2, 4:8] = p1
        A[1::2, 8:12] = -q[:, 1, None] * p1
    else:
        # Ray-direction DLT.  Unlike normalized pinhole DLT this remains valid
        # for fisheye rays behind the camera (negative z).
        A = np.zeros((3 * pn.shape[0], 12), dtype=np.float64)
        for i, ray in enumerate(rays):
            cross = _skew(ray)
            for row in range(3):
                for col in range(3):
                    A[3 * i + row, 4 * col:4 * col + 4] = cross[row, col] * p1[i]

    try:
        _, singular, vh = np.linalg.svd(A, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    if singular.size < 12 or singular[-2] <= 1e-9 * singular[0]:
        return None
    M = vh[-1].reshape(3, 4)
    linear = M[:, :3]
    linear_norm = float(np.linalg.norm(linear, ord="fro"))
    determinant = float(np.linalg.det(linear))
    if linear_norm <= 0.0 or abs(determinant) <= 1e-10 * linear_norm**3:
        return None
    # Fix the arbitrary sign of the projection matrix before extracting R/t.
    if determinant < 0.0:
        M = -M
        linear = -linear
    scale = linear_norm / np.sqrt(3.0)
    R_raw = linear / scale
    U, _, Vt = np.linalg.svd(R_raw)
    correction = np.diag([1.0, 1.0, 1.0 if np.linalg.det(U @ Vt) >= 0.0 else -1.0])
    R_optical_parent = U @ correction @ Vt
    if np.linalg.det(R_optical_parent) < 0.0:
        return None
    t_optical = world_scale * (M[:, 3] / scale) - R_optical_parent @ centroid
    R_parent_optical = R_optical_parent.T
    t_parent_optical = -R_parent_optical @ t_optical
    return R_parent_optical, t_parent_optical


def _ray_residual(points_parent: np.ndarray, rays: np.ndarray, params: np.ndarray,
                  R_pre: np.ndarray, t_pre: np.ndarray) -> np.ndarray:
    R = _rotvec_to_R(params[:3])
    points_camera = (points_parent - params[3:]) @ R
    points_optical = points_camera @ R_pre.T + t_pre
    norms = np.linalg.norm(points_optical, axis=1)
    predicted = points_optical / np.maximum(norms[:, None], 1e-15)
    return (predicted - rays).reshape(-1)


def _refine_pose(points_parent: np.ndarray, rays: np.ndarray, params: np.ndarray,
                 R_pre: np.ndarray, t_pre: np.ndarray, max_iterations: int = 60):
    """Finite-difference Levenberg-Marquardt/Gauss-Newton on ray directions."""
    params = np.asarray(params, dtype=np.float64).copy()
    residual = _ray_residual(points_parent, rays, params, R_pre, t_pre)
    cost = float(residual @ residual)
    damping = 1e-3

    for _ in range(max_iterations):
        jacobian = np.empty((residual.size, 6), dtype=np.float64)
        for column in range(6):
            step = 1e-6 * max(1.0, abs(float(params[column])))
            plus = params.copy()
            minus = params.copy()
            plus[column] += step
            minus[column] -= step
            jacobian[:, column] = (
                _ray_residual(points_parent, rays, plus, R_pre, t_pre)
                - _ray_residual(points_parent, rays, minus, R_pre, t_pre)
            ) / (2.0 * step)
        normal = jacobian.T @ jacobian
        gradient = jacobian.T @ residual
        if not np.all(np.isfinite(normal)) or not np.all(np.isfinite(gradient)):
            break
        if float(np.linalg.norm(gradient)) <= 1e-13:
            break
        diagonal = np.maximum(np.diag(normal), 1e-12)
        accepted = False
        for _ in range(14):
            try:
                delta = np.linalg.solve(normal + damping * np.diag(diagonal), -gradient)
            except np.linalg.LinAlgError:
                delta = np.linalg.lstsq(normal + damping * np.diag(diagonal), -gradient, rcond=None)[0]
            if not np.all(np.isfinite(delta)):
                damping *= 10.0
                continue
            candidate = params + delta
            candidate_residual = _ray_residual(points_parent, rays, candidate, R_pre, t_pre)
            candidate_cost = float(candidate_residual @ candidate_residual)
            if np.isfinite(candidate_cost) and candidate_cost < cost:
                improvement = cost - candidate_cost
                params = candidate
                residual = candidate_residual
                cost = candidate_cost
                damping = max(damping / 3.0, 1e-12)
                accepted = True
                break
            damping *= 10.0
        if not accepted:
            break
        if improvement <= 1e-13 * (1.0 + cost):
            break
        if float(np.linalg.norm(delta)) <= 1e-11 * (1.0 + float(np.linalg.norm(params))):
            break
    return params, True


def _score(residuals: np.ndarray, threshold_px: float):
    inliers = np.isfinite(residuals) & (residuals <= threshold_px)
    count = int(np.count_nonzero(inliers))
    rms = float(np.sqrt(np.mean(residuals[inliers] ** 2))) if count else float("inf")
    return inliers, count, rms


def _failure(n: int, message: str) -> dict:
    return {
        "T_parent_camera": np.eye(4, dtype=np.float64),
        "inliers": np.zeros(n, dtype=bool),
        "residuals_px": np.full(n, np.inf, dtype=np.float64),
        "rms_px": float("inf"),
        "inlier_count": 0,
        "converged": False,
        "message": message,
    }


def estimate_pnp(points3d, pixels, camera: Camera, *, min_points=6, threshold_px=3.0,
                 iterations=200, seed=0) -> dict:
    """Estimate the rigid camera-to-parent transform from 3D/pixel correspondences.

    The returned transform follows SensorLens' usual convention::

        point_parent = T_parent_camera @ [point_camera, 1]

    In particular, ``T_parent_camera[:3, 3]`` is the camera origin expressed in
    the parent frame.  To reproject parent-frame points, invert the transform
    first and pass the resulting camera-frame points to ``camera.project``.

    Parameters
    ----------
    points3d : (N, 3) array_like
        Finite 3D points in the camera's parent coordinate system.
    pixels : (N, 2) array_like
        Finite pixels in the original image coordinate system.
    camera : sensorlens.camera.Camera
        Pinhole, OpenCV-distorted, or fisheye camera.  ``T_pre`` is honored.
    min_points : int, default 6
        Minimum accepted inlier count.  Values below six are invalid.
    threshold_px : float, default 3.0
        Positive pixel reprojection threshold.
    iterations : int, default 200
        Maximum number of deterministic six-point RANSAC hypotheses.
    seed : int, default 0
        Non-negative seed for the local NumPy generator.

    Returns
    -------
    dict
        ``T_parent_camera`` (4x4, camera -> parent), boolean ``inliers``,
        per-point ``residuals_px``, ``rms_px`` over inliers, ``inlier_count``,
        ``converged``, and an English ``message``.

    Raises
    ------
    ValueError
        For malformed/non-finite inputs, invalid intrinsics or parameters, or
        fewer than ``max(6, min_points)`` correspondences.  Valid inputs with
        degenerate geometry or no consensus return ``converged=False`` and an
        identity transform.
    """
    min_points = _integer_parameter("min_points", min_points, _MIN_SAMPLE)
    iterations = _integer_parameter("iterations", iterations, 1)
    if isinstance(seed, (bool, np.bool_)):
        raise ValueError("seed must be a non-negative integer")
    try:
        seed = operator.index(seed)
    except TypeError as exc:
        raise ValueError("seed must be a non-negative integer") from exc
    if seed < 0:
        raise ValueError("seed must be a non-negative integer")
    try:
        threshold_px = float(threshold_px)
    except (TypeError, ValueError) as exc:
        raise ValueError("threshold_px must be a positive finite number") from exc
    if not np.isfinite(threshold_px) or threshold_px <= 0.0:
        raise ValueError("threshold_px must be a positive finite number")

    try:
        points = np.asarray(points3d, dtype=np.float64)
        pixel_array = np.asarray(pixels, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("points3d and pixels must be numeric arrays") from exc
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points3d must have shape (N, 3)")
    if pixel_array.ndim != 2 or pixel_array.shape[1] != 2:
        raise ValueError("pixels must have shape (N, 2)")
    if points.shape[0] != pixel_array.shape[0]:
        raise ValueError("points3d and pixels must contain the same number of correspondences")
    if not np.all(np.isfinite(points)) or not np.all(np.isfinite(pixel_array)):
        raise ValueError("points3d and pixels must contain only finite values")
    n = points.shape[0]
    required = max(_MIN_SAMPLE, min_points)
    if n < required:
        raise ValueError(f"at least {required} corresponding points are required; got {n}")

    K, dist, R_pre, t_pre = _validate_camera(camera)
    rays, ray_valid = _pixels_to_rays(pixel_array, camera, K, dist)
    usable = np.flatnonzero(ray_valid)
    if usable.size < required:
        return _failure(n, f"cannot estimate pose: only {usable.size} pixels have usable camera rays; {required} required")
    if not _geometry_is_3d(points[usable]):
        return _failure(n, "cannot estimate pose: degenerate 3D geometry; points must span three dimensions")

    rng = np.random.default_rng(seed)
    best = None
    best_count = 0
    best_rms = float("inf")
    normalized_dlt = camera.model in ("pinhole", "opencv")

    def consider(candidate_params):
        nonlocal best, best_count, best_rms
        residuals = _pixel_residuals(points, pixel_array, camera, candidate_params, R_pre, t_pre)
        residuals[~ray_valid] = np.inf
        inliers, count, rms = _score(residuals, threshold_px)
        if count < required:
            return False
        if count > best_count or (count == best_count and rms < best_rms):
            best = (candidate_params.copy(), residuals, inliers)
            best_count = count
            best_rms = rms
            return True
        return False

    for _ in range(iterations):
        if usable.size == _MIN_SAMPLE:
            sample = usable
        else:
            sample = rng.choice(usable, size=_MIN_SAMPLE, replace=False)
        if not _geometry_is_3d(points[sample]):
            continue
        seed_pose = _linear_pose(points[sample], rays[sample], normalized_dlt)
        if seed_pose is None:
            continue
        R_parent_optical, t_parent_optical = seed_pose
        # _linear_pose returned a transform for the original parent points.
        R_parent_camera = R_parent_optical @ R_pre
        t_parent_camera = R_parent_optical @ t_pre + t_parent_optical
        params = _matrix_to_params(R_parent_camera, t_parent_camera)

        initial_residuals = _pixel_residuals(points, pixel_array, camera, params, R_pre, t_pre)
        initial_residuals[~ray_valid] = np.inf
        initial_inliers, initial_count, _ = _score(initial_residuals, threshold_px)
        consider(params)
        if initial_count == usable.size:
            break

        if initial_count >= _MIN_SAMPLE:
            refined, _ = _refine_pose(points[initial_inliers], rays[initial_inliers], params,
                                      R_pre, t_pre, max_iterations=25)
            consider(refined)
        elif best is None:
            # A minimal all-inlier sample can be slightly outside the pixel
            # threshold after DLT; fitting the sample first often recovers it.
            refined, _ = _refine_pose(points[sample], rays[sample], params,
                                      R_pre, t_pre, max_iterations=35)
            consider(refined)
        if best_count == usable.size:
            break

    if best is None:
        return _failure(
            n,
            f"cannot estimate pose: no RANSAC hypothesis produced at least {required} inliers within {threshold_px:g} px",
        )

    # Final inlier refits.  Accept only according to the same inlier-count,
    # then-RMS ordering used by RANSAC.
    params, residuals, inliers = best
    for _ in range(4):
        if best_count < required or not np.any(inliers):
            break
        refined, _ = _refine_pose(points[inliers], rays[inliers], params,
                                  R_pre, t_pre, max_iterations=80)
        candidate_residuals = _pixel_residuals(points, pixel_array, camera, refined, R_pre, t_pre)
        candidate_residuals[~ray_valid] = np.inf
        candidate_inliers, candidate_count, candidate_rms = _score(candidate_residuals, threshold_px)
        if candidate_count < best_count or (
            candidate_count == best_count and candidate_rms > best_rms
        ):
            break
        unchanged = (
            candidate_count == best_count
            and np.array_equal(candidate_inliers, inliers)
            and candidate_rms >= best_rms
        )
        params, residuals, inliers = refined, candidate_residuals, candidate_inliers
        best_count, best_rms = candidate_count, candidate_rms
        if unchanged:
            break

    if best_count < required or not np.isfinite(best_rms):
        return _failure(n, f"cannot estimate pose: fewer than {required} final inliers")

    # Undo the centered/scaled parameterization for the public result.
    R = _rotvec_to_R(params[:3])
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = params[3:]
    return {
        "T_parent_camera": T,
        "inliers": inliers,
        "residuals_px": residuals,
        "rms_px": float(best_rms),
        "inlier_count": int(best_count),
        "converged": True,
        "message": f"estimated T_parent_camera with {best_count}/{n} inliers; RMS {best_rms:.6g} px",
    }

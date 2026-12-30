import numpy as np
import torch


def _make_cases(seed):
    rng = np.random.default_rng(seed)
    cases = []
    for case_id, n in enumerate((19, 29)):
        idx = np.arange(n)
        grid = np.stack((idx % 5, (idx // 5) % 4, idx // 20), axis=1).astype(np.float32)
        x = grid * np.array([0.35, 0.34, 0.33], dtype=np.float32)
        x += rng.normal(0.0, 0.012, size=(n, 3)).astype(np.float32)

        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        angle = 0.018 + 0.008 * rng.random()
        skew = np.array(
            [[0.0, -axis[2], axis[1]],
             [axis[2], 0.0, -axis[0]],
             [-axis[1], axis[0], 0.0]],
            dtype=np.float64,
        )
        r = np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)
        r = r.astype(np.float32)
        t = rng.uniform(-0.018, 0.018, size=3).astype(np.float32)
        y = np.asarray(x @ r + t, dtype=np.float32)
        extra = rng.uniform(2.5, 3.5, size=(2 + case_id, 3)).astype(np.float32)
        y = np.concatenate((y, extra), axis=0)
        y = y[rng.permutation(y.shape[0])].copy()
        cases.append((x.copy(), y, r.copy(), t.copy()))
    return cases


def _cpu_icp(x_in, y_in, r_true, t_true):
    x = np.asarray(x_in, dtype=np.float64)
    y = np.asarray(y_in, dtype=np.float64)
    x0 = x.copy()
    current = x0.copy()
    previous_rmse = None
    converged = False
    rmse = float("inf")
    rotation = np.eye(3, dtype=np.float64)
    translation = np.zeros(3, dtype=np.float64)

    for _ in range(20):
        delta = current[:, None, :] - y[None, :, :]
        nearest = y[np.argmin(np.sum(delta * delta, axis=2), axis=1)]
        x_mean = x0.mean(axis=0, keepdims=True)
        y_mean = nearest.mean(axis=0, keepdims=True)
        covariance = (x0 - x_mean).T @ (nearest - y_mean) / x0.shape[0]
        u, _, vh = np.linalg.svd(covariance, full_matrices=False)
        rotation = u @ vh
        if np.linalg.det(rotation) < 0.0:
            u[:, -1] *= -1.0
            rotation = u @ vh
        translation = (y_mean - x_mean @ rotation)[0]
        current = x0 @ rotation + translation
        rmse = float(np.sqrt(np.mean(np.sum((current - nearest) ** 2, axis=1))))
        relative_rmse = 1.0 if previous_rmse is None else (previous_rmse - rmse) / previous_rmse
        if relative_rmse <= 1e-6:
            converged = True
            break
        previous_rmse = rmse

    metrics = np.array(
        [rmse, float(converged),
         np.linalg.norm(rotation - np.asarray(r_true, dtype=np.float64)),
         np.linalg.norm(translation - np.asarray(t_true, dtype=np.float64))],
        dtype=np.float64,
    )
    return np.concatenate((current.reshape(-1), rotation.reshape(-1), translation, metrics))


def reference(seed):
    values = [_cpu_icp(x, y, r, t) for x, y, r, t in _make_cases(seed)]
    return torch.from_numpy(np.concatenate(values).copy()).to(dtype=torch.float64)


def candidate(seed):
    from pytorch3d.ops.points_alignment import iterative_closest_point

    device = torch.device("cuda")
    outputs = []
    for x_np, y_np, r_np, t_np in _make_cases(seed):
        x = torch.as_tensor(x_np, dtype=torch.float32, device=device)[None]
        y = torch.as_tensor(y_np, dtype=torch.float32, device=device)[None]
        r_true = torch.as_tensor(r_np, dtype=torch.float32, device=device)
        t_true = torch.as_tensor(t_np, dtype=torch.float32, device=device)
        solution = iterative_closest_point(
            x,
            y,
            max_iterations=20,
            relative_rmse_thr=1e-6,
            estimate_scale=False,
            allow_reflection=False,
            verbose=False,
        )
        rotation = solution.RTs.R[0]
        translation = solution.RTs.T[0]
        metrics = torch.stack(
            (
                solution.rmse[0],
                torch.as_tensor(float(solution.converged), device=device),
                torch.linalg.norm(rotation - r_true),
                torch.linalg.norm(translation - t_true),
            )
        )
        outputs.append(
            torch.cat(
                (
                    solution.Xt.reshape(-1),
                    rotation.reshape(-1),
                    translation.reshape(-1),
                    metrics,
                )
            )
        )
    return torch.cat(outputs).to(dtype=torch.float64)

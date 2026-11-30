"""Compress three Aalto field maps. Run from any directory with the Aalto cache present."""
import json
from pathlib import Path
from timeit import repeat

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from fetch_data import SENSORS
from models import FieldMap
from run_experiment import evenly_spaced, load_recording, verify_archive

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "aalto_magnetic"
SIZES = (8, 16, 32, 64, 128)
LENGTH = 0.7


def basis(x, centers, widths):
    return np.exp(cdist(x, centers, "sqeuclidean") * (-0.5 / widths**2))


def design(x, centers, widths, slopes):
    values = basis(x, centers, widths)
    if not slopes:
        return values
    # Multiply both sides of each derivative equation by a length (metres).
    gradients = [values * (centers[:, axis] - x[:, axis, None]) / widths**2
                 for axis in range(2)]
    return np.vstack([values, *(0.2 * gradient for gradient in gradients)])


def rmse(pred, target):
    return float(np.sqrt(np.mean(np.sum((pred - target)**2, axis=1))))


def fit_path(matrix, targets, order=None):
    # Shared-support greedy search across all three magnetic components.
    norm = np.linalg.norm(matrix, axis=0).clip(1e-12)
    residual = targets.copy()
    selected = []
    for k in range(max(SIZES)):
        if order is None:
            score = np.linalg.norm(matrix.T @ residual, axis=1) / norm
            score[selected] = -np.inf
            selected.append(int(np.argmax(score)))
        else:
            selected.append(int(order[k]))
        if order is None or k + 1 in SIZES:
            subset = matrix[:, selected]
            weights = np.linalg.lstsq(subset, targets, rcond=1e-8)[0]
            residual = targets - subset @ weights
        if k + 1 in SIZES:
            yield np.array(selected), weights


def benchmark(sensor):
    runs = {i: load_recording(DATA, sensor, i) for i in range(1, 10)}
    def sample(i):
        rec = runs[i]
        idx = evenly_spaced(np.arange(len(rec.x)), 192)
        return rec.x[idx], rec.y[idx]
    x, y = (np.vstack(parts) for parts in zip(sample(1), sample(2)))
    teacher = FieldMap("unrestricted", LENGTH, 0.1).fit(x, y)
    def predictor(centers, widths, weights):
        return lambda query: basis(query, centers, widths) @ weights + teacher.mean
    original = predictor(x, LENGTH, teacher.weights)
    np.testing.assert_allclose(original(x), teacher.predict(x), atol=1e-8)
    vx, vy = runs[3].x, runs[3].y
    reference = original(vx)
    tolerance = 0.25 * rmse(reference, vy)
    # An explicit sum of shifted exponentials; search centers and length scales.
    centers = np.tile(x[::3], (3, 1))
    widths = np.repeat([0.35, 0.7, 1.4], len(x[::3]))
    result = {}
    for method in ("teacher", "values", "taylor", "prune"):
        candidates = []
        if method == "teacher":
            indices = np.arange(len(x))
            candidates.append((indices, x, np.full(len(x), LENGTH), teacher.weights))
        else:
            slopes = method == "taylor"
            c, w = (x, np.full(len(x), LENGTH)) if method == "prune" else (centers, widths)
            order = np.argsort(-np.linalg.norm(teacher.weights, axis=1)) if method == "prune" else None
            matrix = design(x, c, w, slopes)
            target = design(x, x, LENGTH, slopes) @ teacher.weights
            for idx, coef in fit_path(matrix, target, order):
                candidates.append((idx, c[idx], w[idx], coef))
        path = []
        for idx, c, w, coef in candidates:
            pred = predictor(c, w, coef)(vx)
            path.append(dict(terms=len(idx), fidelity=rmse(pred, reference), target=rmse(pred, vy)))
        passing = [i for i,p in enumerate(path) if p["fidelity"] <= tolerance
                   and p["target"] <= 1.05 * rmse(reference, vy)]
        choice = passing[0] if passing else min(range(len(path)), key=lambda i:path[i]["fidelity"])
        idx, c, w, coef = candidates[choice]
        predict = predictor(c, w, coef)
        scores = {}
        for trial in range(4, 10):
            rec = runs[trial]
            prediction = predict(rec.x)
            scores[trial] = dict(target=rmse(prediction, rec.y), fidelity=rmse(prediction, original(rec.x)), rows=len(rec.x))
        latency = {}
        for batch in (1, 128):
            query = runs[4].x[:batch]
            predict(query)
            latency[batch] = 1e6 * np.median(repeat(lambda: predict(query), number=50, repeat=7)) / 50
        result[method] = dict(terms=len(idx), passed=bool(passing), validation=path,
                              runs=scores, microseconds=latency)
    return dict(tolerance=tolerance, methods=result)


if __name__ == "__main__":
    verify_archive(DATA)
    with threadpool_limits(limits=1):
        results = {sensor: benchmark(sensor) for sensor in SENSORS}
    (HERE / "compression_results.json").write_text(json.dumps(results, indent=2) + "\n")

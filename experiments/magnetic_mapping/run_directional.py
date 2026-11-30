"""Fixed-budget sparse Gaussian maps with paired directional Taylor constraints."""
import json
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from run_compression import (DATA, HERE, LENGTH, SENSORS, FieldMap, basis, design,
                             evenly_spaced, load_recording, rmse, verify_archive)

STEP = 0.2
TERMS = 64


def rows(method, x, tangent, centers, widths):
    if method == "nearby":
        return basis(np.vstack((x + STEP*tangent, x - STEP*tangent)), centers, widths)
    if method == "both_axes":
        return design(x, centers, widths, True)
    value = basis(x, centers, widths)
    if method == "values":
        return value
    projection = sum(tangent[:, i, None] * (centers[:, i] - x[:, i, None])
                     for i in range(2)) / widths**2
    slope = STEP * value * projection
    if method == "curvature":
        value = value * (1 + 0.5 * STEP**2 * (projection**2 - 1 / widths**2))
    return np.vstack((value, slope))


def compress(matrix, target):
    scale = np.maximum(np.linalg.norm(matrix, axis=0), 1e-12)
    selected = []
    residual = target
    for _ in range(TERMS):
        scores = np.linalg.norm(matrix.T @ residual, axis=1) / scale
        scores[selected] = -np.inf
        selected.append(int(np.argmax(scores)))
        active = matrix[:, selected]
        weights = np.linalg.lstsq(active, target, rcond=1e-8)[0]
        residual = target - active @ weights
    return selected, weights


def run(sensor):
    recordings = [load_recording(DATA, sensor, i) for i in range(1, 10)]
    positions, fields, directions = [], [], []
    for rec in recordings[:2]:
        idx = evenly_spaced(np.arange(len(rec.x)), 192)
        positions.append(rec.x[idx])
        fields.append(rec.y[idx])
        velocity = np.gradient(rec.x[idx], axis=0)
        speed = np.linalg.norm(velocity, axis=1)
        moving = np.flatnonzero(speed > 0)
        for j in np.flatnonzero(speed == 0):
            neighbor = moving[np.argmin(abs(moving - j))]
            velocity[j], speed[j] = velocity[neighbor], speed[neighbor]
        directions.append(velocity / speed[:, None])
    x, y, tangent = map(np.vstack, (positions, fields, directions))
    teacher = FieldMap("unrestricted", LENGTH, 0.1).fit(x, y)
    centers = np.tile(x[::3], (3, 1))
    widths = np.repeat([0.35, 0.7, 1.4], len(x[::3]))
    references = [teacher.predict(rec.x) for rec in recordings[3:]]
    results = {}
    for method in ("values", "both_axes", "tangent", "curvature", "nearby"):
        start = perf_counter()
        matrix = rows(method, x, tangent, centers, widths)
        targets = rows(method, x, tangent, x, LENGTH) @ teacher.weights
        idx, weights = compress(matrix, targets)
        seconds = perf_counter() - start
        if sensor == "invensense" and method == "nearby":
            formula = dict(sensor=sensor, method="64-term paired-query compression",
                coordinates="supplied planar position in metres",
                output="three supplied magnetic channels in native units",
                intercept=teacher.mean.tolist(),
                terms=[dict(center=c.tolist(), width=float(width), coefficient=coef.tolist())
                       for c, width, coef in zip(centers[idx], widths[idx], weights)])
            destination = HERE/"field_compression"/"invensense_pair64_formula.json"
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps(formula, indent=2)+"\n")
        trials = {}
        for i, (rec, ref) in enumerate(zip(recordings[3:], references), 4):
            pred = basis(rec.x, centers[idx], widths[idx]) @ weights + teacher.mean
            trials[i] = dict(fidelity=rmse(pred, ref), sensor=rmse(pred, rec.y),
                             teacher_sensor=rmse(ref, rec.y))
        results[method] = dict(seconds=seconds, rows=len(matrix), trials=trials)
    return results


if __name__ == "__main__":
    verify_archive(DATA)
    with threadpool_limits(limits=1):
        result = {s: run(s) for s in SENSORS}
    (HERE / "directional_results.json").write_text(json.dumps(result, indent=2) + "\n")

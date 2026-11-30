"""Reproduce the one-dimensional restricted-dictionary pilot from the field-map study."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from numpy.polynomial import Chebyshev


def dictionary(x):
    return np.column_stack([np.ones_like(x), x, x**2, x**3, x**4, np.sin(x),
                            np.cos(x), np.exp(x), np.sin(x*x)*np.cos(x), np.sin(x+x*x)])


def run():
    rng = np.random.default_rng(42)
    x, validation, test = [rng.uniform(-1, 1, n) for n in (256, 128, 1024)]
    anchors = np.array([-.6, 0., .6])
    targets = {"Nguyen-1": lambda z: z+z**2+z**3,
               "Nguyen-5": lambda z: np.sin(z*z)*np.cos(z)-1,
               "Nguyen-6": lambda z: np.sin(z)+np.sin(z+z*z)}
    results = {}
    for name, target in targets.items():
        teacher = Chebyshev.fit(x, target(x)+rng.normal(0, .01, len(x)), 24, domain=[-1, 1])
        results[name] = {}
        for method in ("values", "slopes"):
            matrix, y = dictionary(x), teacher(x)
            if method == "slopes":
                h = 1e-5
                matrix = np.vstack([matrix, (dictionary(anchors+h)-dictionary(anchors-h))/(2*h)])
                y = np.r_[y, teacher.deriv()(anchors)]
            candidates = []
            for size in (1, 2, 3):
                for ix in combinations(range(matrix.shape[1]), size):
                    w = np.linalg.lstsq(matrix[:, ix], y, rcond=None)[0]
                    score = np.mean((dictionary(validation)[:, ix] @ w-teacher(validation))**2)
                    candidates.append((score + 1e-6*size, ix, w))
            _, ix, w = min(candidates, key=lambda row: row[0])
            pred = dictionary(test)[:, ix] @ w
            results[name][method] = dict(terms=ix, coefficients=w.tolist(),
                                         rmse=float(np.sqrt(np.mean((pred-target(test))**2))),
                                         fidelity=float(np.sqrt(np.mean((pred-teacher(test))**2))))
    return results


if __name__ == "__main__":
    Path(__file__).with_name("pilot_results.json").write_text(json.dumps(run(), indent=2)+"\n")

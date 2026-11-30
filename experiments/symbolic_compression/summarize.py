"""Summarize paired task/seed comparisons, preserving both error and cost."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
rows=json.loads((HERE/"results.json").read_text())
settings=sorted({(r["noise"],r["degree"]) for r in rows})
for noise,degree in settings:
    print(f"\nNoise {noise}; teacher degree {degree}")
    subset=[r for r in rows if r["noise"]==noise and r["degree"]==degree]
    for task in dict.fromkeys(r["task"] for r in subset):
        data=[r for r in subset if r["task"]==task]
        print(task, end=" ")
        for method in ["values12","values24","values36","taylor1","taylor2"]:
            group=[r for r in data if r["method"]==method]
            if not group: continue
            print(method, f'{np.median([r["rmse"] for r in group]):.5f}',end="; ")
        print()
    reference={(r["task"],r["seed"]):r for r in subset if r["method"]=="values36"}
    for method in ["values12","values24","values36","taylor1","taylor2"]:
        group=[r for r in subset if r["method"]==method]
        if not group: continue
        ratios=[r["rmse"]/max(reference[r["task"],r["seed"]]["rmse"],1e-300) for r in group]
        print(method,"median RMSE ratio",round(float(np.median(ratios)),3),
              "wins",sum(r<1 for r in ratios),"/",len(ratios),
              "median speedup",round(float(np.median([r["speedup"] for r in group])),2),
              "median terms",float(np.median([len(r["terms"]) for r in group])))

# Field-map compression experiments

[Paper and build instructions](../../../papers/06-compressing-field-maps/README.md)

| Study | Implementation | Retained output |
| --- | --- | --- |
| Three Nguyen targets, one seeded split, exhaustive dictionary search | [Scalar pilot](run_pilot.py) | [Selections and errors](pilot_results.json) |
| Validation-selected budgets, magnitude pruning and derivative matching | [Compression benchmark](../run_compression.py) | [Validation paths, held-out errors and latency](../compression_results.json) |
| Fixed 64-term maps, exact pairs and Taylor approximations | [Directional benchmark](../run_directional.py) | [Per-trial errors and offline timings](../directional_results.json) |

Run from the repository root using the repository Python dependencies:

~~~powershell
python experiments/magnetic_mapping/field_compression/run_pilot.py
python experiments/magnetic_mapping/fetch_data.py
python experiments/magnetic_mapping/run_compression.py
python experiments/magnetic_mapping/run_directional.py
~~~

Both measured benchmarks verify the pinned Aalto archive before fitting. Trials 1 and 2 supply observations for each instrument separately. The budget study selects on trial 3. Both studies evaluate stable trials 4 and 5 and changed trials 6 through 9. Field errors are in each instrument's native units. Timing measurements depend on hardware and numerical libraries. The first timing study includes Gaussian construction and accumulation from supplied spatial coordinates. The second times offline fitting. To regenerate the manuscript tables and refresh their hashes after rerunning the benchmarks, follow the linked paper build instructions.

The expanded [elementary-expression study](../../symbolic_compression/README.md) compares 600 scalar fits, matched value and derivative constraints, teacher smoothing and full expression timing.

The [explicit 64-term Invensense formula](invensense_pair64_formula.json) records the paired-query model's intercept, centers, widths and vector coefficients. The paper displays its first two terms. Coordinates are in metres and outputs retain the instrument's native units.

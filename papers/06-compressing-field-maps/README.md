# Compressing Feature-Sum Models with Paired Queries

[One-page research brief](onepager.pdf) | [Brief source](onepager.tex)

[Paper (PDF)](compressing_field_maps.pdf) Â· [LaTeX source](compressing_field_maps.tex) Â· [Supporting experiments](../../experiments/magnetic_mapping/field_compression/README.md)

The paper develops a general operational algorithm for compressing predictors expressed as weighted feature sums. It formalizes paired queries, sparse multi-output fitting, Taylor approximations, coefficient identifiability and conditional coverage bounds. Three scalar formula-selection benchmarks and three measured magnetic maps evaluate the method.

From this directory, rebuild from saved experiment results:

~~~powershell
python build_assets.py
pdflatex -interaction=batchmode -halt-on-error compressing_field_maps.tex
pdflatex -interaction=batchmode -halt-on-error compressing_field_maps.tex
~~~

The builder generates three numerical tables and three figures and an [input manifest](asset_manifest.json). Raw sensor data are needed only to refit the models.

The figures progress from illustrative residuals and an exact Taylor-loss example to held-out fidelity, sensor accuracy and measured runtime. PDF and PNG exports are rebuilt by build_figures.py from analytic examples and retained experiment outputs.

Build the one-page companion from this directory with two runs of pdflatex -interaction=batchmode -halt-on-error onepager.tex.

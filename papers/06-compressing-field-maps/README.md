# Compressing Feature-Sum Models with Paired Queries

[Paper (PDF)](compressing_field_maps.pdf) | [LaTeX source](compressing_field_maps.tex) | [One-page brief](onepager.pdf) | [Brief source](onepager.tex)

The paper follows a trained feature sum into a shorter expression, develops paired-query and Taylor constraints, and derives a conditional recovery threshold for coefficient-refitted families. Experiments compare 600 scalar fits and measured magnetic maps. Detailed proofs and 32,640 certificate checks appear in the appendix.

## Experiments and theory

- [Elementary-expression search and teacher diagnostics](../../experiments/symbolic_compression/README.md).
- [Magnetic compression, timings and explicit fitted formula](../../experiments/magnetic_mapping/field_compression/README.md).
- [Standalone theorem note](../../experiments/symbolic_compression/derivative_threshold/theorem.pdf) and [source](../../experiments/symbolic_compression/derivative_threshold/theorem.tex).

## Build

From this directory, rebuild the tables, figures and main PDF from retained results:

~~~powershell
python build_assets.py
pdflatex -interaction=batchmode -halt-on-error compressing_field_maps.tex
pdflatex -interaction=batchmode -halt-on-error compressing_field_maps.tex
~~~

Compile onepager.tex twice to rebuild the brief. From the repository root, python scripts/build_papers.py builds the registered papers and also compiles this brief and the standalone theorem note.

The builder generates six numerical tables, five figures and an [input manifest](asset_manifest.json). Raw sensor data are needed only to refit magnetic maps. Figures distinguish analytic illustrations, scalar benchmarks and measured experiments. The reliability guarantee assumes known teacher-error bounds, a represented true family and global candidate selection.

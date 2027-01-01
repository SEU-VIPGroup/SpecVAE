# AAAI-27 camera-ready paper source

Build from this directory with PDFLaTeX and BibTeX:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error SpecVAE_AAAI2027.tex
```

The main paper ends its content on page 7; the complete PDF has 9 pages including acknowledgments and references. Funding is credited in an unnumbered Acknowledgments section on page 8, before References. The first-page star footnote contains only the corresponding-author statement. The abstract contains no URL; the code and supplementary-material repository is listed in the official links environment immediately after the abstract, aligned with the main text. Definitions, model equations, and the training objective remain in the main paper. Gradient derivations and the fixed-variance spectral analysis are in Supplementary Material E.

The main experiments include the nine-dataset comparison, component ablations, frequency localization on synthetic data, alignment with residual spectra, spectral alignment across datasets, qualitative ETTh1 prediction intervals, and inference efficiency. Full auxiliary results and additional qualitative windows remain in the supplementary PDF.

`SpecVAE_AAAI2027_Appendix_labels.aux` is an intentional build dependency containing the supplementary labels imported through `xr`. It is supplied so supplementary references resolve without first building the separate appendix document.

The method figure is supplied as `figs/main/SpecVAE_method_vector.pdf`, with editable TikZ source in `figs/main/SpecVAE_method_vector.tex`. Its caption is shared with the paper through `figs/SpecVAE_method_vector_caption.tex`. To regenerate the vector PDF with the manuscript-compatible LaTeX mathematics:

```bash
cd figs/main
pdflatex -interaction=nonstopmode -halt-on-error SpecVAE_method_vector.tex
```

Figure 1 uses the same blue/orange/green band colors as the method diagram. Its two schematic band-variance allocations share the same aggregate temporal scale under diagonal aggregation. They can be redrawn with NumPy, Matplotlib, and LaTeX:

```bash
python -m pip install numpy matplotlib
python figs/main/plot_spectral_motivation.py
```

The script exports `spectral_motivation.pdf`, `.svg`, and `.png` beside itself; the allocations and common scale curve are illustrative, not experimental measurements.

Figure 5 uses the shared diagram palette, with SpecVAE in red. Its original CRPS/MSE values, benchmark times, and logarithmic bubble-area mapping are preserved; labels use at least 9pt at the embedded size. Regenerate it with NumPy and Matplotlib:

```bash
python figs/main/plot_inference_time_bubble.py
```

Figure 4 is regenerated from the saved ETTh1 window without running inference:

```bash
python figs/main/plot_showcase_etth1.py
```

The original context, targets, predicted means, and 95% interval endpoints are stored in `figs/main/showcase_etth1_data.json`.

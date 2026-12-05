# AAAI-27 camera-ready paper source

Build from this directory with PDFLaTeX and BibTeX:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error SpecVAE_AAAI2027.tex
```

The main paper ends its content on page 7; the complete PDF has 8 pages including references. Definitions, model equations, and the training objective remain in the main paper. Gradient derivations and the fixed-variance spectral analysis are in Supplementary Material E.

The main experiments include the nine-dataset comparison, component ablations, controlled frequency localization, real-checkpoint spectral alignment, and inference efficiency. Full auxiliary results and qualitative prediction intervals remain in the supplementary PDF.

`SpecVAE_AAAI2027_Appendix_labels.aux` is an intentional build dependency containing the supplementary labels imported through `xr`. It is supplied so supplementary references resolve without first building the separate appendix document.

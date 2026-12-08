# Main-paper figures

These assets are rendered at the manuscript's final column widths: 3.3125 inches for Figures 1 and 5, and 7 inches for Figures 2 and 4. Ordinary labels use at least 9pt at the embedded size. Formula subscripts retain standard LaTeX sizing.

- Figure 1 shows two different band-variance allocations that produce the same aggregate temporal scale under diagonal aggregation. The normalized variance fractions and shared time-dependent scale are schematic; they are not experimental results.
- Figure 2 preserves adaptive STFT bands, band-specific variational encoders, gated latent attention, temporal projections, location/scale heads, scale context, aggregation, and forecasting. Its formulas are compiled with PDFLaTeX using the manuscript's text and mathematics fonts.
- Figure 4 redraws the same ETTh1 test window from `showcase_etth1_data.json`. The saved context, ground truth, predictive means, and 95% interval endpoints are unchanged. No model inference is run by the rendering script.
- Figure 5 retains the reported CRPS, MSE, inference latencies, and logarithmic bubble-area mapping. Direct labels identify methods; the size legend reports representative latencies.

Render from this directory with Python 3.10 or newer, NumPy, Matplotlib, and PDFLaTeX:

```bash
python plot_spectral_motivation.py
pdflatex -interaction=nonstopmode -halt-on-error SpecVAE_method_vector.tex
python plot_showcase_etth1.py
python plot_inference_time_bubble.py
```

The paper references this directory. The separate supplementary source package retains its existing figures.

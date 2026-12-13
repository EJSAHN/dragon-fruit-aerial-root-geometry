# Aerial-root geometry in 'Red Jaina' dragon fruit

This archive contains the processed measurements and Python code for the analyses of aerial-root polarity, projected coverage, modeled support, and supplementary spine geometry. Start with `DATA_DICTIONARY.md` for units, identifiers, and the sampling design. The numerical workflow reads only CSV files and needs no network connection after package installation.

## Run the numerical analyses

Unpack the archive and use a clean Python 3.11 environment (reference run: Python 3.11.5 on Windows).

```bash
python -m pip install -r requirements.txt
python run_pipeline.py --check-only
python run_pipeline.py --strict --figures
```

- `--check-only` verifies all input tables, scripts, and documentation against `SHA256SUMS.txt`.
- `--strict --figures` regenerates all 42 CSV summary tables and the deterministic master summary JSON in `results/`, runs three groups of mathematical and numerical invariant tests, checks all 43 output digests against `reference_csv_sha256.txt`, and renders five quantitative figures (Figures 1–4 and Figure S1) in `local_plots/`. Omit `--figures` to skip plotting.
- Regeneration replaces local outputs in `results/` and `local_plots/`, so use a fresh directory for each independent run.

Digests use SHA-256 after normalizing CRLF to LF. Minor platform-dependent floating-point differences can cause digest mismatches; without `--strict`, the runner reports any mismatches and continues after the numerical invariant tests. Inspect any mismatch before relying on the affected outputs.

## What the data represent

- The full inventory identifies 318 camera frames across indoor and greenhouse acquisitions. Primary root analyses use one selected side view per pot across 37 independent 'Red Jaina' pots; the 256-view ensemble tests sensitivity to multi-view selection.
- Root placement and reach are measured in the two-dimensional side-view image plane with the pot axis defining biological down. Modeled contact and bending-moment relief depend on hypothetical stem-to-support clearances; no contact force or flexural load was measured.
- `scripts/analysis.py` computes all 42 summary tables (including the 103-interval global scale sweep across 35.67–42.848 px/mm, root-specific vs common 1.13× elongation comparisons, and post hoc branch-wise flat-line and linear-ramp clearance checks) and calls `scripts/phantom_3d_model.py` for the supplementary spine model. Figure S1b uses the supplied precomputed phantom table (`data/phantom_3d_vs_2d_penetration.csv`). Figure S1c is recalculated.
- `scripts/plots.py` draws Figure 1 with the two specimen examples in panel a represented by measured branch centerlines (`data/example_centerlines.csv`) and root chords (`data/v4_indoor_aerial_roots_master.csv`). Figures 2–4 and S1 are drawn directly from the regenerated numerical tables. Qualitative greenhouse photographs (Figure S2) are presented in the article supplement.
- The processed tables support independent verification and reanalysis of the recorded measurements; they do not independently re-verify image segmentation. No source photographs, segmentation masks, or prebuilt figure files are distributed in this archive.

## Optional acquisition-stage code

The `processing/` directory documents the side-view extraction (`processing/side_view.py`) and photographic plate assembly (`processing/photographic_panels.py`). Both scripts require the original local acquisition JPEGs and additional imaging dependencies (`opencv-python`, `scikit-image`) and are separate from the reproducible numerical workflow.

With access to the acquisition directory, run:
```bash
python processing/side_view.py PATH_TO_JPEGS
python processing/photographic_panels.py PATH_TO_JPEGS
```
to write extracted side-view measurements to `local_measurements/` and photographic panels to `local_plates/`. Numerical verification via `run_pipeline.py` does not run or validate these acquisition-stage scripts.

## Reading the contrasts

For the two vertical-minus-observed contrasts and ideal-prop-minus-observed relief, the model guarantees a nonnegative change. The exact sign-flip field is empty for these rows (`not_applicable_monotonic`). Undefined values are represented by `null` in the JSON summary (strict RFC 8259 JSON, 51 `null` values). For paired placement, central simulation ranges describe variation over assignments, whereas pot bootstrap confidence intervals describe resampling of the observed pots. Rasterized plot pixels can vary slightly across FreeType/font builds even when all 43 numerical outputs match byte-for-byte.

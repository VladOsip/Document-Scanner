# Threshold calibration

The numbers in `Thresholds` (`src/docscan/types.py`) are **placeholders** until this
procedure has been run on the labeled set. Record each run below.

## Method

1. Label every photo in `data/labeled/corners.json` with `"quality": "good"` or `"bad"`,
   judged by eye on the *rectified output*: could you read and trust this scan?
2. Run the harness and keep the per-photo metrics:

   ```
   docscan-eval data/labeled --csv data/labeled/results.csv
   ```

3. For each metric, plot the value per photo, colored by the good/bad label (a strip plot
   is enough). Blur uses a log scale, because the variance of the Laplacian spans orders
   of magnitude.
4. `docscan-eval` prints the cutoff that best separates good from bad
   (`evaluation/calibration.py::separating_threshold`: the midpoint between consecutive
   values that maximizes accuracy, with the stricter cutoff winning ties). Use it for the
   **fail** threshold. Set the **warn** threshold so the borderline photos, the ones you
   hesitated over while labeling, land between warn and fail.
5. Update the defaults in `Thresholds`, add the plot here, and note the date and set size.

## What each metric measures

| Metric | Measured on | Meaning | Direction |
|---|---|---|---|
| `blur_score` | warped document, grayscale | variance of the Laplacian | higher is sharper |
| `glare_ratio` | warped document, grayscale | fraction of pixels >= 250 | lower is better |
| `area_ratio` | quad vs. original frame | how much of the photo is document | lower fails below `min_area_ratio` |

Caveat: blur score depends on content and resolution. A page with little ink, or faint
ink (see the low-contrast synthetic fixture), scores low even when it is in focus. If the
labeled set shows this, calibrate per output size or normalize by edge density.

## Runs

| Date | Photos (good / bad) | blur_fail | blur_warn | glare_warn | glare_fail | Accuracy | Notes |
|---|---|---|---|---|---|---|---|
| (not run yet) | | 40.0 | 100.0 | 0.02 | 0.08 | | placeholder defaults |

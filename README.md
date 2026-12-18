# docscan

A deterministic, geometry-based document and receipt scanner. You give it a photo and get
back a rectified top-down scan, plus a JSON report saying how far to trust that scan.

No deep learning. Every decision is a small piece of geometry you can test.

```
scan photo.jpg --mode bw --out scan.png --report out.json --debug-dir ./debug
```

```json
{
  "blur_score": 197.55,
  "glare_ratio": 0.0,
  "area_ratio": 0.4308,
  "detection_stage": "canny",
  "verdicts": {"blur": "pass", "glare": "pass", "area": "pass"},
  "overall": "pass"
}
```

## Install

```
python -m venv .venv
.venv\Scripts\activate            # Windows  (source .venv/bin/activate elsewhere)
pip install -e ".[dev]"
```

Requires Python 3.11+, `numpy` and `opencv-python-headless`.

## The pipeline

```
 image file
     |
 [1 load + downscale]   image_io.load_image, scanner.downscale     longest side capped (--max-side)
     |
 [2 detect quad]        detection.DetectorChain                    canny -> adaptive -> hull -> whole image
     |                  returns a Detection(quad, stage, is_fallback)
 [3 order + scale up]   geometry.order_corners, Detection.scaled   TL/TR/BR/BL, back to full resolution
     |
 [4 warp]               warp.warp_to_rectangle                     size from the quad's own edges
     |
 [5 enhance]            enhance.{Color,Gray,Binary}Enhancer        --mode color | gray | bw
     |
 [6 assess quality]     quality.assess                             blur, glare, area -> pass/warn/fail
     |
 ScanResult(image, detection, report)  -->  cli writes image + JSON
```

`Scanner.scan` (`src/docscan/scanner.py`) reads line for line like this diagram.

### Where each box lives

| Box | Module | Interface | Tests |
|---|---|---|---|
| load | `image_io.py` | `load_image(path)` | `integration/test_cli.py` |
| downscale | `scanner.py` | `downscale(image, max_side)` | `unit/test_scanner_helpers.py` |
| detect | `detection.py` | `QuadDetector.detect`, `DocumentLocator.detect_quad` | `component/test_detectors.py`, `test_detector_contract.py`, `test_detector_chain.py` |
| order + scale | `geometry.py`, `types.py` | `order_corners`, `Detection.scaled` | `unit/test_geometry.py`, `unit/test_types.py` |
| warp | `warp.py` | `warp_to_rectangle(image, quad)` | `component/test_warp.py` |
| enhance | `enhance.py` | `Enhancer.apply` | `component/test_enhancers.py` |
| assess | `quality.py` | `assess(...)`, metric functions | `unit/test_quality.py` |
| orchestrate | `scanner.py` | `Scanner.scan` | `integration/test_scanner.py` |
| wiring | `factory.py` | `default_scanner()` | `integration/test_scanner.py` |
| CLI | `cli.py` | `main(argv) -> exit code` | `integration/test_cli.py` |

### Layering

```
 cli / factory / image_io / debug     edges: I/O and wiring
      |
 scanner                              orchestration
      |
 detection / warp / enhance / quality pipeline stages (+ imaging helpers)
      |
 geometry + types + errors            pure core, numpy only
```

Imports point downward only. `evaluation/` depends on the pipeline and never the other way
round. `tests/unit/test_architecture.py` enforces all of this, so a wrong-way import fails CI.

### Two seams, everything else is functions

- **`QuadDetector`**: `detect(image) -> Quad | None`. Detectors only *propose* a quad.
  `DetectorChain` alone decides what is acceptable (`geometry.is_plausible`) and records the
  stage name. A detector never raises when it finds nothing; one parametrized contract suite
  runs against every detector to enforce that.
- **`Enhancer`**: `apply(warped) -> image`. One per `--mode`.

To add a detector or a mode, write one class and register it in `factory.py`. `Scanner`
stays untouched.

## CLI

| Flag | Meaning |
|---|---|
| `--mode color\|gray\|bw` | output style (default `color`) |
| `--out PATH` | output image (default `<input>_scan.png`) |
| `--report PATH` | JSON report (default: stdout) |
| `--debug-dir DIR` | writes `1_detection.png` (quad and stage over the photo) and `2_output.png` |
| `--strict` | exit 3 when the overall verdict is `fail` |
| `--max-side N` | longest side used for detection (default 1000) |

| Exit code | Meaning |
|---|---|
| 0 | scan produced (check `overall` in the report) |
| 2 | invalid input: unreadable file, not an image, unknown mode |
| 3 | `--strict` and overall verdict is `fail` |

### Failure is data

| Situation | Behavior |
|---|---|
| No stage finds a plausible quad | whole-image fallback, `is_fallback=True`, overall at best `warn` |
| Document fills little of the frame | `area` verdict fails, and the report says so |
| Blurry or glare-heavy scan | the scan is still produced, and the verdicts say why it is untrustworthy |
| Unreadable file or unknown mode | `InvalidImageError` / `UnknownModeError`, exit code 2 |

There are two area floors, both in `Thresholds`. A candidate quad must cover at least 5% of
the frame to count as a detection (`min_detection_area_ratio`). The scan *passes* quality only
at 15% or more (`min_area_ratio`). The gap means a small but real document is still found and
then reported as too small, instead of being silently swapped for the whole image.

## Which stage rescues which photo

Each fallback detector earned its place through a failing synthetic test
(`tests/component/test_detectors.py`, `test_detector_chain.py`):

| Synthetic case | Canny | Adaptive | Hull | Chain answers with |
|---|---|---|---|---|
| Clean page on a dark table | found (about 1 px) | found | rectangle approximation | `canny` |
| Rotated, blurred, noisy, shadowed | found | found | | `canny` |
| White paper on a white table (contrast 14/255) | **missed** | found (under 1 px) | | `adaptive` |
| Corner folded or covered | **missed** (5 vertices) | **missed** | found (under 1 px) | `hull` |
| Blank frame | none | none | none | `whole_image` (fallback) |

## Evaluation (Tier 2)

```
docscan-eval data/labeled --csv data/labeled/results.csv
pytest -m eval -s
```

The harness (`src/docscan/evaluation/`) runs the **same** `Scanner` the CLI uses over hand-
labeled photos. It reports polygon IoU (not bounding-box IoU), mean corner error as a fraction
of the image diagonal, and the detection stage for each photo. It compares four
configurations:

| Configuration | Success rate (IoU >= 0.9) | Mean corner error |
|---|---|---|
| Canny alone | *to be measured* | *to be measured* |
| + adaptive threshold | *to be measured* | *to be measured* |
| + convex hull | *to be measured* | *to be measured* |
| Full chain | *to be measured* | *to be measured* |

**Status:** the labeled photo set does not exist yet. See `data/labeled/README.md` for the
format and for which hard cases to shoot. Once it is in place, paste the tables that
`docscan-eval` prints into this section, and add the before/after gallery and failure gallery
below.

### Failure gallery

*To be filled from the labeled set: one entry per failure, with the photo, what went wrong,
which stage answered, and why.*

### Calibration

Blur and glare thresholds are placeholders until they are calibrated against eye-labeled
good/bad photos. `docs/calibration.md` covers the method and records each run.

## Development

```
python scripts/check.py      # ruff + mypy --strict + default pytest suite
pytest                       # default suite (unit, component, integration), a few seconds
pytest -m eval -s            # opt-in labeled-set evaluation
```

| Test layer | Directory | What it covers |
|---|---|---|
| Unit | `tests/unit` | pure functions: ordering, sizes, areas, metrics, IoU, calibration, layering |
| Component | `tests/component` | each detector and enhancer on synthetic images, the detector contract |
| Integration | `tests/integration` | Scanner with fakes and with the real chain, CLI via `main(argv)`, eval runner |
| Evaluation | `tests/evaluation` | the real labeled set (`-m eval`, opt-in) |

`tests/factories.py` builds images whose correct answer is known by construction:
`make_document`, `low_contrast_document`, `add_blur`, `add_glare` (an exact pixel fraction),
`add_shadow_gradient`, `add_noise`, `occlude_corner`.

Working rules: write the test first and watch it fail for the right reason. Refactor only
on green. A new fallback detector needs a failing case first. Every bug from the wild gets a
small regression photo in `tests/data/` and a test before the fix.

## Out of scope (Tier 3) and where it would plug in

| Stretch goal | Plug-in point |
|---|---|
| OCR before/after | new `evaluation/ocr.py`; no pipeline change |
| Video / webcam | a `TemporalSmoother` that wraps the locator; the CLI gains a loop; `Scanner` unchanged |
| Manual corners | a new `QuadDetector`, placed last in the chain |

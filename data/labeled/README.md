# Labeled evaluation set

Put 20 to 30 real photos here and list each one in `corners.json`. Start with about 10 so
that every threshold decision is made against data, not one favorite image.

```json
{
  "receipt_01.jpg": {
    "corners": [[412, 233], [1630, 260], [1702, 2890], [380, 2850]],
    "tags": ["shadow", "clutter"],
    "quality": "good"
  }
}
```

- `corners`: the four document corners in **original image pixels**, in any order (they are
  reordered TL, TR, BR, BL on load). An image editor that shows cursor coordinates is enough.
- `tags` (optional): `shadow`, `glare`, `clutter`, `low_contrast`, `crumpled`, ...
- `quality` (optional): `good` or `bad`, judged by eye. Used to calibrate blur and glare
  thresholds (see `docs/calibration.md`).

Cover the hard cases on purpose: white receipt on a white table, strong shadow, glare
from a lamp, busy background, crumpled receipt, steep angle, document partly out of frame.

Run it with:

```
docscan-eval data/labeled --csv data/labeled/results.csv
pytest -m eval -s
```

# Regression fixtures

Rule 7.5.4: every bug gets a regression test first. When a real photo fails in the wild:

1. Downscale it (longest side about 640 px) and save it here, e.g. `shadowed_receipt.jpg`.
2. Write a failing test in `tests/integration/` that loads it and asserts the expected stage,
   corners (within a tolerance) or verdict.
3. Fix the code until it passes.

Keep these files small so the default suite stays at a few seconds.

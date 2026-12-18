"""The layering rule from the design doc, enforced rather than hoped for.

    cli / factory / image_io / debug     (edges: I/O and wiring)
          |
    scanner                              (orchestration)
          |
    detection / warp / enhance / quality (pipeline stages)
          |
    geometry + types (+ errors)          (pure core, numpy only)

evaluation/ sits beside the pipeline and depends on it, never the reverse.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "docscan"

CORE = {"types", "geometry", "errors"}
STAGES = {"detection", "warp", "enhance", "quality", "imaging"}
ORCHESTRATION = {"scanner"}
EDGES = {"cli", "factory", "image_io", "debug", "__init__"}

ALLOWED: dict[str, set[str]] = {
    **{m: CORE for m in CORE},
    **{m: CORE | STAGES for m in STAGES},
    **{m: CORE | STAGES for m in ORCHESTRATION},
}


def _imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def _docscan_modules(path: Path) -> set[str]:
    return {n.split(".")[1] for n in _imports(path) if n.startswith("docscan.")}


PIPELINE_MODULES = sorted(p for p in SRC.glob("*.py"))


def test_every_module_is_assigned_a_layer() -> None:
    known = CORE | STAGES | ORCHESTRATION | EDGES
    assert {p.stem for p in PIPELINE_MODULES} <= known


@pytest.mark.parametrize("path", PIPELINE_MODULES, ids=lambda p: p.stem)
def test_imports_only_point_inward(path: Path) -> None:
    if path.stem in EDGES:
        pytest.skip("edges may import anything in the pipeline")
    imported = _docscan_modules(path) - {path.stem}
    assert imported <= ALLOWED[path.stem], f"{path.stem} imports {imported - ALLOWED[path.stem]}"


@pytest.mark.parametrize("module", sorted(CORE))
def test_pure_core_does_not_import_opencv(module: str) -> None:
    imported = _imports(SRC / f"{module}.py")
    assert not any(name == "cv2" or name.startswith("cv2.") for name in imported)


@pytest.mark.parametrize("path", PIPELINE_MODULES, ids=lambda p: p.stem)
def test_pipeline_never_imports_evaluation(path: Path) -> None:
    assert "evaluation" not in _docscan_modules(path)


def test_only_the_factory_constructs_concrete_detectors_and_enhancers() -> None:
    concrete = {"CannyContourDetector", "AdaptiveThresholdDetector", "ConvexHullDetector",
                "ColorEnhancer", "GrayEnhancer", "BinaryEnhancer"}
    for path in PIPELINE_MODULES:
        if path.stem in {"factory", "detection", "enhance"}:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        calls = {n.func.id for n in ast.walk(tree)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        assert not calls & concrete, f"{path.stem} constructs {calls & concrete}"

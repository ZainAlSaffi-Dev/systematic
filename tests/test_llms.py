"""The files built for language models (scripts/build_llms.py) hold what they should."""

import ast
import importlib
import importlib.util
import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")  # installed with mkdocs (the docs extra)

REPO = Path(__file__).resolve().parent.parent
DIGESTS = REPO / "llms" / "digests"
# Lectures that are in the nav of a working copy but have no digest yet.
PENDING_DIGESTS: set[str] = set()
# The short module names a digest may call, and the package each one lives in.
MODULES = {
    **{name: f"systematic.{name}" for name in ("data", "orderbook", "signals", "stats_tests", "plots", "ou", "strategies", "backtest", "validation", "ml")},
    **{name: f"systematic.advanced.{name}" for name in ("factors", "vecm", "overfitting", "shrinkage", "kalman")},
    "charts": "systematic.backtest.charts",
}
BANNED_PHRASES = ("plain english", "plain words", "in simple terms", "simply put", "so basically", "a mate's explanation")


def load_builder():
    """Import scripts/build_llms.py, which is a script and not part of the package."""
    spec = importlib.util.spec_from_file_location("build_llms", REPO / "scripts" / "build_llms.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def settings():
    return yaml.safe_load((REPO / "mkdocs.yml").read_text())


@pytest.fixture(scope="module")
def built(settings, tmp_path_factory):
    """Build the files once into a temporary folder and return that folder."""
    out_dir = tmp_path_factory.mktemp("llms")
    load_builder().build(settings["nav"], settings["site_url"], settings["site_description"], out_dir)
    return out_dir


def test_index_follows_the_llms_txt_format(built, settings):
    index = (built / "llms.txt").read_text()
    assert index.startswith("# systematic\n\n> ")
    # The spec puts the Optional section last.
    assert index.rindex("\n## ") == index.index("\n## Optional")
    links = re.findall(r"^- \[[^\]]+\]\(([^)]+)\)", index, re.MULTILINE)
    assert len(links) > 30
    for link in links:
        assert link.startswith(settings["site_url"])
        assert (built / link.removeprefix(settings["site_url"])).is_file(), link


def test_small_file_fits_the_budget(built):
    # About 32,000 tokens at four characters a token. Raised from 120,000: the glossary and the
    # cheat sheets, which are copied in whole, were rewritten in fuller sentences, and lecture 06b
    # added a digest. A new lecture adds up to 3,200 characters, so trim a page before raising it again.
    assert len((built / "llms-small.txt").read_text()) < 130_000


def test_every_public_function_is_in_the_small_file(built):
    small = (built / "llms-small.txt").read_text()
    for path in (REPO / "systematic").rglob("*.py"):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                assert f"- {node.name}(" in small, f"{path.name}: {node.name}"


def test_every_lecture_has_a_digest(settings):
    builder = load_builder()
    lectures = {Path(target).stem for _, _, target in builder.nav_pages(settings["nav"]) if target.endswith(".ipynb")}
    missing = sorted(lectures - PENDING_DIGESTS - {path.stem for path in DIGESTS.glob("*.md")})
    assert not missing


def test_functions_named_in_digests_exist():
    call = re.compile(rf"\b({'|'.join(MODULES)})\.(\w+)\(")
    for path in DIGESTS.glob("*.md"):
        for module_name, function_name in call.findall(path.read_text()):
            module = importlib.import_module(MODULES[module_name])
            assert hasattr(module, function_name), f"{path.name}: {module_name}.{function_name}"


def test_digests_and_preamble_follow_the_writing_rules():
    for path in [REPO / "llms" / "preamble.md", *DIGESTS.glob("*.md")]:
        text = path.read_text()
        assert "—" not in text, f"{path.name}: em dash"
        assert "\\$" not in text, f"{path.name}: dollar amounts are written in words"
        for phrase in BANNED_PHRASES:
            assert phrase not in text.lower(), f"{path.name}: {phrase}"


def test_full_file_has_the_lectures_and_source_without_outputs(built):
    full = (built / "llms-full.txt").read_text()
    assert "def run_backtest(" in full  # library source is in
    assert "Start here" in full  # lecture text is in
    assert "image/png" not in full and '"outputs"' not in full  # notebook outputs are not

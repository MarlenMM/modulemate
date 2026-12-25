import pytest

from scripts.audit_dependencies import check_report, uses_image_math


def report(name="pillow", version="13.0.0", **changes):
    issue = {"id": "CVE-2026-137940", "aliases": ["GHSA-rr9w-vmjp-9cg9"], "fix_versions": []}
    issue.update(changes)
    return [{"name": name, "version": version, "vulns": [issue]}]


def check(rows, code=1, used=False):
    return check_report(rows, {(p["name"], p["version"]) for p in rows}, code, image_math=used)


def test_warning_is_visible_and_specific(capsys):
    assert check(report()) == 0
    assert "::warning::pillow 13.0.0 CVE-2026-137940" in capsys.readouterr().out


@pytest.mark.parametrize(
    "change",
    [
        {"name": "other"},
        {"version": "13.0.1"},
        {"id": "new"},
        {"aliases": ["another"]},
        {"fix_versions": ["13.1.0"]},
    ],
)
def test_exception_expires(change):
    assert check(report(**change)) == 1


def test_additional_advisory_fails():
    assert check(report() + report(name="other", id="new")) == 1


@pytest.mark.parametrize(
    "source",
    ["from PIL import ImageMath as math", "import PIL.ImageMath", "import PIL._imagingmath"],
)
def test_direct_references_end_exception(tmp_path, source):
    (tmp_path / "app.py").write_text("")
    (tmp_path / "modulemate").mkdir()
    (tmp_path / "modulemate" / "image.py").write_text(source)
    assert check(report(), used=uses_image_math(tmp_path)) == 1


def test_incomplete_or_failed_scan_cannot_pass():
    with pytest.raises(ValueError):
        check_report([], {("pillow", "13.0.0")}, 0, image_math=False)
    with pytest.raises(ValueError):
        check(report(), code=2)
    rows = report()
    rows[0]["vulns"] = []
    assert check(rows, code=0) == 0
    with pytest.raises(ValueError):
        check(rows)

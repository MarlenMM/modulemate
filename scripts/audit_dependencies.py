"""Audit every uv.lock registry package, including optional and other-platform pins."""

import json
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILLOW = ("pillow", "13.0.0")
ADVISORY = {"CVE-2026-137940", "GHSA-rr9w-vmjp-9cg9"}


def locked_packages():
    packages = tomllib.loads((ROOT / "uv.lock").read_text())["package"]
    pins = set()
    for item in packages:
        if item["name"] == "modulemate" and item["source"] == {"virtual": "."}:
            continue
        if item["source"].get("registry") != "https://pypi.org/simple":
            raise ValueError(f"Unreviewed source for {item['name']}")
        pins.add((item["name"], item["version"]))
    if not pins:
        raise ValueError("Empty dependency list")
    return pins


def uses_image_math(root):
    # Conservative: even a direct reference to the module requires review.
    pattern = re.compile(rb"\b(?:ImageMath|_imagingmath)\b", re.I)
    files = [root / "app.py"]
    for folder in ("modulemate", "scripts"):
        files.extend((root / folder).rglob("*.py"))
    return any(
        pattern.search(p.read_bytes()) for p in files if p.resolve() != Path(__file__).resolve()
    )


def check_report(dependencies, pins, exit_code, *, image_math):
    audited = {(item["name"], item["version"]) for item in dependencies}
    if (
        audited != pins
        or len(dependencies) != len(pins)
        or any(d.get("skip_reason") for d in dependencies)
    ):
        raise ValueError("Incomplete dependency audit")
    issues = [(d, v) for d in dependencies for v in d["vulns"]]
    if exit_code != int(bool(issues)):
        raise ValueError("Unexpected pip-audit status")
    failed = False
    for package, issue in issues:
        pin = (package["name"], package["version"])
        ids = {issue["id"], *issue.get("aliases", [])}
        warning = (
            pin == PILLOW
            and issue["id"] in ADVISORY
            and ids <= ADVISORY
            and issue["fix_versions"] == []
            and not image_math
        )
        label = "warning" if warning else "error"
        detail = (
            "No listed fix. No direct ImageMath references found."
            if warning
            else f"Fix versions: {issue['fix_versions']}"
        )
        print(f"::{label}::{pin[0]} {pin[1]} {issue['id']}. {detail}")
        failed |= not warning
    print(f"Audited {len(audited)} locked dependencies, {len(issues)} known finding(s).")
    return int(failed)


def main():
    pins = locked_packages()
    # Do not resolve or install anything. Environment markers would omit packages
    # for other platforms, so give pip-audit every exact pin from the lock.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pins.txt"
        path.write_text("".join(f"{name}=={version}\n" for name, version in sorted(pins)))
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip_audit",
                "--strict",
                "--no-deps",
                "--disable-pip",
                "--cache-dir",
                str(Path(tmp) / "audit"),
                "--progress-spinner",
                "off",
                "--format",
                "json",
                "--aliases",
                "on",
                "-r",
                str(path),
            ],
            stdout=subprocess.PIPE,
        )
    if not result.stdout:
        raise SystemExit("No audit report produced.")
    return check_report(
        json.loads(result.stdout)["dependencies"],
        pins,
        result.returncode,
        image_math=uses_image_math(ROOT),
    )


if __name__ == "__main__":
    sys.exit(main())

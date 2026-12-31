"""Exercise the local release in Chromium. Use --screenshots to refresh the README."""

import argparse
import csv
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

URL = "http://127.0.0.1:8016"
FIXTURE = Path(__file__).parent / "fixtures" / "screening.csv"
SHOTS = Path(__file__).resolve().parents[1] / "docs" / "screenshots"


def capture(page, name, last):
    """Capture the viewport through the last complete panel, with no image edits."""
    page.mouse.move(1, 1)
    page.evaluate("window.scrollTo(0, 0)")
    page.evaluate("document.fonts.ready")
    page.evaluate("Promise.all(Array.from(document.images, img => img.decode()))")
    bottom = last.evaluate("node => Math.ceil(node.getBoundingClientRect().bottom)")
    assert bottom + 12 <= page.viewport_size["height"], f"{name} capture would be truncated"
    page.screenshot(
        path=SHOTS / f"{name}.png",
        animations="disabled",
        clip={"x": 0, "y": 0, "width": page.viewport_size["width"], "height": bottom + 12},
    )


def rows_from(download):
    with download.path().open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(page, width, screenshots=False):
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.set_default_timeout(10000)
    page.set_viewport_size({"width": width, "height": 1200 if screenshots else 900})
    page.goto(URL)
    expect(page.locator("#status")).to_have_text("Models ready")
    release = page.locator("#version").inner_text().removeprefix("Release ")
    expect(page.locator("#compound")).to_have_text("Caffeine")
    expect(page.locator("canvas")).to_be_visible()
    expect(page.locator("#verdict-label")).to_have_text("Predicted non-inhibitor")
    expect(page.locator("#verdict")).to_have_attribute("data-kind", "negative")
    expect(page.locator(".comparison-decision")).to_have_text("Predicted non-inhibitor")
    assert (
        page.locator("#verdict").bounding_box()["y"] < page.locator("#viewer").bounding_box()["y"]
    )
    caffeine = [page.locator(s).inner_text() for s in ("#score .num", "#score .compare strong")]
    if screenshots:
        capture(page, "predict", page.locator("#predict .note"))
    page.locator("#two").click()
    expect(page.locator("#flat")).to_be_visible()
    page.locator("#spatial").click()
    page.locator("#spin").click()
    page.locator("#reset").click()
    expect(page.locator("#spin")).to_have_attribute("aria-pressed", "false")
    page.locator("#smi").fill("CC.O")
    page.locator("#analyze").click()
    expect(page.locator("#alert")).to_contain_text("Mixtures")
    expect(page.locator("#result")).to_be_hidden()
    page.locator("#smi").fill("OCC")
    page.locator("#analyze").click()
    expect(page.locator("#smi")).to_have_value("CCO")
    expect(page.locator("#score")).to_contain_text("threshold")
    expect(page.locator("#verdict-label")).to_have_text("Predicted non-inhibitor")
    expect(page.locator("#alert")).to_be_hidden()

    # Exercise the positive and uncertain UI states even when the real example
    # is negative. The mock modifies only the local response, never the model.
    def override(route, uncertain):
        original = route.fetch()
        data = original.json()
        row = data["rows"][0]
        primary = row["scores"][data["primary"]]
        primary["score"] = 0.9
        primary["model_call"] = True
        primary["call"] = True
        row["abstained"] = uncertain
        if uncertain:
            for score in row["scores"].values():
                score["call"] = None
        route.fulfill(response=original, json=data)

    def mock_handler(uncertain):
        def handler(route):
            override(route, uncertain)

        return handler

    for uncertain, label, kind in [
        (False, "Predicted HIV inhibitor", "positive"),
        (True, "Tentative: predicted HIV inhibitor", "uncertain"),
    ]:
        handler = mock_handler(uncertain)
        page.route("**/api/lab", handler)
        page.locator("#smi").fill("CCO")
        page.locator("#analyze").click()
        expect(page.locator("#verdict-label")).to_have_text(label)
        expect(page.locator("#verdict")).to_have_attribute("data-kind", kind)
        if uncertain:
            expect(page.locator("#verdict-detail")).to_contain_text("No supported classification")
            expect(page.locator(".comparison-decision")).to_have_text("Tentative non-inhibitor")
        else:
            expect(page.locator(".comparison-decision")).to_have_text("Predicted non-inhibitor")
        assert page.evaluate("document.body.scrollWidth<=innerWidth")
        page.unroute("**/api/lab", handler)

    page.locator("#smi").fill("CCO")
    page.locator("#analyze").click()
    expect(page.locator("#verdict-label")).to_have_text("Predicted non-inhibitor")

    # Real bundled-model prediction on the user-reported unseen input.
    unseen = "C[C@@H]1CCO[C@@H]2N1C(=O)C3=C(C(=O)C(=CN3C2)C(=O)NCC4=C(C=C(C=C4)F)F)O"
    page.locator("#smi").fill(unseen)
    page.locator("#analyze").click()
    expect(page.locator("#verdict-label")).to_have_text("Tentative: predicted non-inhibitor")
    expect(page.locator("#verdict")).to_have_attribute("data-kind", "uncertain")
    expect(page.locator("#verdict-detail")).to_contain_text("Outside model coverage")
    expect(page.locator("#score")).to_contain_text("0.214 / 0.224")
    expect(page.locator(".comparison-decision")).to_have_text("Tentative non-inhibitor")
    assert page.evaluate("document.body.scrollWidth<=innerWidth")

    page.locator('nav a[href="#generate"]').click()
    page.locator("#sample button").click()
    cards = page.locator(".card")
    expect(cards.first).to_be_visible()
    assert 1 <= cards.count() <= 12
    if screenshots:
        capture(page, "generate", cards.first)
    with page.expect_download() as dl:
        page.locator("#draws .outline").click()
    assert dl.value.suggested_filename == "structures-42.csv"
    generated = rows_from(dl.value)
    assert [r["smiles"] for r in generated] == page.locator(".card code").all_text_contents()
    assert all(r["seed"] == "42" and r["release"] == release for r in generated)
    assert page.evaluate("document.body.scrollWidth<=innerWidth")

    page.locator('nav a[href="#batch"]').click()
    upload = page.locator("#file")
    upload.set_input_files(
        {
            "name": "example.csv",
            "mimeType": "text/csv",
            "buffer": b'smiles,label\r\n"CCO","a,b"\r\nbad,invalid\r\n',
        }
    )
    expect(page.locator("#lines")).to_have_value("CCO\nbad")
    upload.set_input_files(FIXTURE)
    with FIXTURE.open(encoding="utf-8", newline="") as f:
        values = [row["smiles"] for row in csv.DictReader(f)]
    expect(page.locator("#lines")).to_have_value("\n".join(values))
    page.locator("#multi .primary").click()
    expect(page.locator("#batch-results")).to_contain_text("5 rows · 2 errors")
    if screenshots:
        capture(page, "batch", page.locator("#batch-results .panel"))
    with page.expect_download() as dl:
        page.locator("#batch-results button").click()
    assert dl.value.suggested_filename == f"screen-{release}.csv"
    batch = rows_from(dl.value)
    assert [r["Row"] for r in batch] == list("12345")
    assert [r["Canonical SMILES"] for r in batch] == [values[0], "CCO", "", "", "CCO"]
    assert [batch[0]["Morgan score"], batch[0]["GNN score"]] == caffeine
    assert page.evaluate("document.body.scrollWidth<=innerWidth")
    for column in ("Morgan score", "GNN score"):
        assert batch[1][column] == batch[4][column] != ""
        assert batch[2][column] == batch[3][column] == ""
    assert batch[0]["Primary decision"] == "Predicted non-inhibitor"
    assert batch[1]["Primary decision"] == batch[4]["Primary decision"]
    assert "Mixtures" in batch[2]["Primary decision"]
    assert batch[3]["Primary decision"] == "Invalid SMILES"
    page.locator("#lines").fill(unseen + "\nCCO")
    page.locator("#multi .primary").click()
    expect(page.locator("#batch-results")).to_contain_text("1 outside coverage")
    with page.expect_download() as dl:
        page.locator("#batch-results button").click()
    unseen_batch = rows_from(dl.value)
    assert unseen_batch[0]["Primary decision"] == "Inconclusive"
    assert unseen_batch[0]["Model estimate"] == "Tentative non-inhibitor"
    assert unseen_batch[0]["Coverage"] == "Outside coverage"
    assert unseen_batch[1]["Primary decision"] == "Predicted non-inhibitor"
    upload.set_input_files(
        {"name": "duplicate.csv", "mimeType": "text/csv", "buffer": b"smiles,smiles\nOCC,CCO\n"}
    )
    expect(page.locator("#alert")).to_contain_text("Expected one smiles column")
    expect(page.locator("#lines")).to_have_value("")
    expect(page.locator("#batch-results button")).to_have_count(0)
    page.locator("#lines").fill("\n".join(["CCO"] * 32))
    page.locator("#multi .primary").click()
    expect(page.locator("#batch-results")).to_contain_text("32 rows · 0 errors")
    page.locator("#lines").fill("\n".join(["CCO"] * 33))
    page.locator("#multi .primary").click()
    expect(page.locator("#alert")).to_contain_text("Use up to 32 rows")
    expect(page.locator("#batch-results button")).to_have_count(0)
    assert page.evaluate("document.body.scrollWidth<=innerWidth")

    page.locator('nav a[href="#benchmark"]').click()
    expect(page.locator(".chart")).to_be_visible()
    expect(page.locator("#benchmark")).to_contain_text("Precision and recall")
    assert page.evaluate("document.body.scrollWidth<=innerWidth")
    if screenshots:
        capture(page, "benchmark", page.locator("#benchmark .columns").first)
    page.locator('nav a[href="#predict"]').click()
    expect(page.locator("#compound")).to_have_text("Custom molecule")
    assert not errors, errors
    print(f"Browser checks passed at {width}px")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--screenshots", action="store_true", help="Write desktop views to docs/screenshots"
    )
    args = cli.parse_args()
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--port", "8016", "--log-level", "warning"]
    )
    try:
        for _ in range(60):
            if server.poll() is not None:
                raise RuntimeError("Local server exited before readiness")
            try:
                with urllib.request.urlopen(URL + "/api/lab", timeout=3):
                    break
            except OSError:
                time.sleep(0.2)
        else:
            raise RuntimeError("Local server did not become ready")
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
            for width in [1440, 390]:
                page = browser.new_page()
                check(page, width, args.screenshots and width == 1440)
                page.close()
            browser.close()
    finally:
        server.terminate()
        server.wait()

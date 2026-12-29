"""Check all four views in Chromium against a local uvicorn process."""

import os
import subprocess
import sys
import time
import urllib.request

from playwright.sync_api import expect, sync_playwright

url = "http://127.0.0.1:8016"


def check(page, width):
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.set_default_timeout(10000)
    page.set_viewport_size({"width": width, "height": 900})
    page.goto(url)
    expect(page.locator("#status")).to_have_text("Models ready")
    page.locator("#two").click()
    expect(page.locator("#flat")).to_be_visible()
    page.locator("#spatial").click()
    page.locator("#spin").click()
    page.locator("#reset").click()
    page.locator("#smi").fill("CC.O")
    page.locator("#analyze").click()
    expect(page.locator("#alert")).to_contain_text("Mixtures")
    page.locator("#smi").fill("OCC")
    page.locator("#analyze").click()
    expect(page.locator("#smi")).to_have_value("CCO")
    expect(page.locator("#score")).to_contain_text("threshold")
    page.locator('nav a[href="#generate"]').click()
    page.locator("#sample button").click()
    expect(page.locator(".card").first).to_be_visible()
    assert page.locator(".card").count() <= 12
    with page.expect_download() as dl:
        page.locator("#draws .outline").click()
    assert dl.value.suggested_filename == "structures-42.csv"
    assert page.evaluate("document.body.scrollWidth<=innerWidth")
    page.locator('nav a[href="#batch"]').click()
    page.locator("#file").set_input_files(
        {
            "name": "example.csv",
            "mimeType": "text/csv",
            "buffer": b'smiles,label\r\n"CCO","a,b"\r\nbad,invalid\r\n',
        }
    )
    expect(page.locator("#lines")).to_have_value("CCO\nbad")
    page.locator("#multi .primary").click()
    expect(page.locator("#batch-results")).to_contain_text("2 rows")
    expect(page.locator("#batch-results")).to_contain_text("Invalid SMILES")
    with page.expect_download() as dl:
        page.locator("#batch-results button").click()
    assert "Invalid SMILES" in dl.value.path().read_text()
    page.locator('nav a[href="#benchmark"]').click()
    expect(page.locator(".chart")).to_be_visible()
    expect(page.locator("#benchmark")).to_contain_text("Precision and recall")
    assert page.evaluate("document.body.scrollWidth<=innerWidth")
    page.locator('nav a[href="#predict"]').click()
    expect(page.locator("#compound")).to_have_text("Custom molecule")
    assert not errors, errors
    print(f"Browser checks passed at {width}px")


if __name__ == "__main__":
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app:app", "--port", "8016", "--log-level", "warning"]
    )
    try:
        for _ in range(60):
            try:
                with urllib.request.urlopen(url + "/api/lab", timeout=3):
                    break
            except OSError:
                time.sleep(0.2)
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
            for width in [1440, 390]:
                check(browser.new_page(), width)
            browser.close()
    finally:
        server.terminate()
        server.wait()

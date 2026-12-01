"""用本机已有 Chromium 为实验报告和 playground 生成运行截图。"""
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "screenshots"
OUT.mkdir(exist_ok=True)
CHROME = Path(r"C:\Users\32604\AppData\Local\ms-playwright\chromium-1067\chrome-win\chrome.exe")
PAGES = [
    ("report.html", "01_report.png"),
    ("missing.html", "02_missing.png"),
    ("evaluation.html", "03_evaluation.png"),
    ("case331_full.html", "04_case331_full.png"),
    ("case331_hide.html", "05_case331_hide.png"),
    ("case_study_331.html", "06_case_study_331.png"),
    ("full_case_study.html", "08_full_case_study.png"),
]

with sync_playwright() as p:
    browser = p.chromium.launch(
        executable_path=str(CHROME), headless=True, args=["--no-sandbox", "--disable-gpu"]
    )
    page = browser.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=1.25)
    for source, target in PAGES:
        page.goto((ROOT / source).resolve().as_uri(), wait_until="load")
        page.screenshot(path=str(OUT / target), full_page=True)
        print("saved", target)
    try:
        page.goto("https://relumeow.top/AIIntroduceCourse/ch4-kr/playground.html",
                  wait_until="domcontentloaded", timeout=30000)
        page.wait_for_timeout(2500)
        page.screenshot(path=str(OUT / "07_playground.png"), full_page=True)
        print("saved 07_playground.png")
    except Exception as exc:
        print("playground screenshot skipped:", type(exc).__name__, str(exc)[:120])
    browser.close()

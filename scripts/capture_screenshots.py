"""Capture automated screenshots of the Streamlit app across viewports and pages."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By


def capture_all(prefix: str = "before", output_dir: Path = Path("docs/ui")) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    options = Options()
    options.add_argument("--headless=new")
    options.add_argument("--user-data-dir=/tmp/chrome_selenium_profile")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-gpu")
    options.add_argument("--window-size=1440,900")

    driver = webdriver.Chrome(options=options)

    try:
        url = "http://localhost:8501"
        print(f"Opening {url}...")
        driver.get(url)
        time.sleep(4)  # Wait for Streamlit JS hydration

        # 1. Desktop Chat (1440x900)
        driver.set_window_size(1440, 900)
        time.sleep(2)
        p1 = output_dir / f"{prefix}_desktop_chat.png"
        driver.save_screenshot(str(p1))
        print(f"Captured: {p1}")

        # Navigate through segmented control options or buttons
        clickable_elements = driver.find_elements(By.XPATH, "//*[text()='How it works' or text()='Evidence' or text()='Sources' or text()='Chat']")
        
        # Click "How it works"
        for el in driver.find_elements(By.XPATH, "//*[text()='How it works']"):
            try:
                el.click()
                time.sleep(2)
                p2 = output_dir / f"{prefix}_desktop_howitworks.png"
                driver.save_screenshot(str(p2))
                print(f"Captured: {p2}")
                break
            except Exception as e:
                print(f"Could not click 'How it works': {e}")

        # Click "Evidence"
        for el in driver.find_elements(By.XPATH, "//*[text()='Evidence']"):
            try:
                el.click()
                time.sleep(2)
                p3 = output_dir / f"{prefix}_desktop_evidence.png"
                driver.save_screenshot(str(p3))
                print(f"Captured: {p3}")
                break
            except Exception as e:
                print(f"Could not click 'Evidence': {e}")

        # Click "Sources"
        for el in driver.find_elements(By.XPATH, "//*[text()='Sources']"):
            try:
                el.click()
                time.sleep(2)
                p4 = output_dir / f"{prefix}_desktop_sources.png"
                driver.save_screenshot(str(p4))
                print(f"Captured: {p4}")
                break
            except Exception as e:
                print(f"Could not click 'Sources': {e}")

        # Return to "Chat"
        for el in driver.find_elements(By.XPATH, "//*[text()='Chat']"):
            try:
                el.click()
                time.sleep(2)
                break
            except Exception:
                pass

        # 2. Tablet Chat (768x1024)
        driver.set_window_size(768, 1024)
        time.sleep(2)
        p_tab = output_dir / f"{prefix}_tablet_chat.png"
        driver.save_screenshot(str(p_tab))
        print(f"Captured: {p_tab}")

        # 3. Mobile Chat (390x844)
        driver.set_window_size(390, 844)
        time.sleep(2)
        p_mob = output_dir / f"{prefix}_mobile_chat.png"
        driver.save_screenshot(str(p_mob))
        print(f"Captured: {p_mob}")

        print(f"All [{prefix}] screenshots captured successfully in {output_dir}!")

    finally:
        driver.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="before", choices=["before", "after"])
    args = parser.parse_args()
    capture_all(prefix=args.prefix)

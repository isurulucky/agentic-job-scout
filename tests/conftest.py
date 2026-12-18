import pytest
from playwright.async_api import async_playwright


@pytest.fixture
async def page():
    """A page in a real headless Chromium; skips if the browser cannot launch."""
    async with async_playwright() as playwright:
        try:
            browser = await playwright.chromium.launch(headless=True)
        except Exception as exc:
            pytest.skip(f"Chromium unavailable: {exc}")

        context = await browser.new_context()
        page = await context.new_page()

        try:
            yield page
        finally:
            await context.close()
            await browser.close()

from playwright.async_api import Browser, BrowserContext


async def new_browser_context(browser: Browser) -> BrowserContext:
    """Create a context whose user agent doesn't advertise headless Chrome.

    Some sites answer 403 to the default ``HeadlessChrome``
    user agent, so headless runs would see an empty page.
    """
    user_agent = (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
        f"Chrome/{browser.version} Safari/537.36"
    )
    return await browser.new_context(user_agent=user_agent)

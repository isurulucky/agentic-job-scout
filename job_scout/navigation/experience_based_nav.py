import re
import unicodedata
from collections.abc import Callable

from playwright.async_api import async_playwright

from job_scout.browser_context import new_browser_context
from job_scout.navigation.nav_result import (
    WebsiteNavigationResult,
    build_result,
    normalize_job_links,
)
from job_scout.navigation.tools import BrowserTools, JobLink

EXTRACT_INTERACTION = "extract vacancy links"
CONTEXT_DESTROYED = "Execution context was destroyed"


def normalize_element_name(name: str) -> str:
    """Normalize element names for reliable comparison."""
    name = name.casefold()

    # Replace Unicode punctuation with spaces.
    name = "".join(
        " " if unicodedata.category(char).startswith("P") else char for char in name
    )

    # Collapse consecutive whitespace and trim.
    return re.sub(r"\s+", " ", name).strip()


def find_matching_elements(
    page_state: dict, element_name: str, element_type: str
) -> list[dict]:
    """Enabled elements matching a stored name and type (exact, then partial)."""
    stored_name = normalize_element_name(element_name)

    normalized_elements = [
        (element, normalize_element_name(element.get("name", "")))
        for element in page_state.get("elements", [])
    ]

    matches = [
        element
        for element, live_name in normalized_elements
        if live_name == stored_name and element.get("type") == element_type
    ]

    # If no exact match exists, try partial name matching.
    if not matches and stored_name:
        matches = [
            element
            for element, live_name in normalized_elements
            if element.get("type") == element_type
            and live_name
            and (stored_name in live_name or live_name in stored_name)
        ]

    return [element for element in matches if not element.get("disabled", False)]


def parse_interaction(interaction: str) -> tuple[str, str] | None:
    """Convert a recorded interaction into (tool action, value)."""
    if interaction == "Click":
        return "click", ""

    if interaction == "Check":
        return "check", ""

    if interaction.startswith("Enter text: "):
        return "fill", interaction[len("Enter text: ") :]

    if interaction.startswith("Select option: "):
        return "select", interaction[len("Select option: ") :]

    return None


def resolve_placeholders(
    value: str, keywords: str, location: str, language: str
) -> str:
    """Replace parameter placeholders with the current search criteria."""
    return (
        value.replace("{{keywords}}", keywords)
        .replace("{{location}}", location)
        .replace("{{language}}", language)
    )


def _step_record(element: str, element_type: str, interaction: str) -> dict:
    return {
        "element": element,
        "type": element_type,
        "interaction": interaction,
        "success": True,
    }


class ExperienceBasedNavigator:
    """Navigate careers websites deterministically and extract candidate vacancy URLs based on previous experience."""

    def __init__(
        self,
        keywords: str,
        location: str,
        language: str,
        navigation_timeout_millis: int = 30_000,
        settle_millis: int = 3000,
        tools_factory: Callable[..., BrowserTools] = BrowserTools,
    ) -> None:
        self.keywords = keywords
        self.location = location
        self.language = language
        self.navigation_timeout_millis = navigation_timeout_millis
        self.settle_millis = settle_millis
        self._tools_factory = tools_factory

    async def run(
        self,
        target_urls: list[str],
        experiences: dict[str, list[dict]],
        headless: bool = False,
    ) -> list[WebsiteNavigationResult]:
        """Navigate target websites by deterministically replaying stored experiences."""

        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(headless=headless)

            try:
                return await self.run_with_browser(browser, target_urls, experiences)
            finally:
                await browser.close()

    async def run_with_browser(
        self,
        browser,
        target_urls: list[str],
        experiences: dict[str, list[dict]],
    ) -> list[WebsiteNavigationResult]:
        """Replay experiences for each URL using an already launched browser."""

        navigation_results: list[WebsiteNavigationResult] = []

        for target_url in target_urls:
            stored_experience = (experiences or {}).get(target_url)

            if not stored_experience:
                navigation_results.append(build_result(target_url, "no_experience"))
                continue

            # Support both a single experience and a list of experiences.
            if isinstance(stored_experience, dict):
                stored_experience = [stored_experience]

            print(f"\n[*] Found {len(stored_experience)} experiences for {target_url}.")

            final_result = None

            # Try experiences in order until one succeeds.
            for experience_index, experience in enumerate(stored_experience):
                print(f"Previous nav experience #{experience_index + 1}: {experience}")
                print(
                    f"\n[*] Replaying experience "
                    f"{experience_index + 1}/{len(stored_experience)}"
                )

                final_result = await self._replay_experience(
                    browser, target_url, experience
                )

                if final_result.termination_reason == "extraction_complete":
                    print(
                        f"\n[*] Deterministic navigation successful. "
                        f"Found {final_result.result_count} vacancy URLs."
                    )
                    break

            navigation_results.append(final_result)

        return navigation_results

    async def _replay_experience(
        self, browser, target_url: str, experience: dict
    ) -> WebsiteNavigationResult:
        """Replay one stored experience in a fresh browser context."""

        context = None
        site_candidates: dict[str, JobLink] = {}
        performed_steps: list[dict] = []
        termination_reason = "replay_failed"
        error: str | None = None

        try:
            # Start from scratch for every experience attempt.
            context = await new_browser_context(browser)
            page = await context.new_page()

            await page.goto(
                target_url,
                wait_until="domcontentloaded",
                timeout=self.navigation_timeout_millis,
            )
            await page.wait_for_timeout(self.settle_millis)

            tools = self._tools_factory(page)

            # Always obtain the initial page state.
            page_state = await tools.get_page_state()

            for step in experience.get("steps", []):
                # Replay only previously successful interactions.
                if not step.get("success", False):
                    continue

                element_name = step.get("element", "")
                stored_type = step.get("type", "")
                interaction = step.get("interaction", "").strip()

                if (
                    interaction.lower() == EXTRACT_INTERACTION
                    or stored_type == "listing"
                ):
                    links = normalize_job_links(await tools.extract_urls())

                    if not links:
                        termination_reason = "extraction_failed"
                        error = "URL extraction produced no results."
                    else:
                        for job_link in links:
                            site_candidates[job_link.url] = job_link

                        performed_steps.append(
                            _step_record(element_name, stored_type, interaction)
                        )
                        termination_reason = "extraction_complete"

                    break

                page_state, failure = await self._replay_interaction(
                    page,
                    tools,
                    page_state,
                    step,
                    performed_steps,
                )

                if failure:
                    termination_reason, error = failure
                    break

            else:
                # An experience must include successful URL extraction.
                termination_reason = "extraction_not_attempted"
                error = "Experience completed without URL extraction."

        except Exception as exc:
            termination_reason = "replay_error"
            error = str(exc)

        finally:
            if context is not None:
                try:
                    await context.close()
                except Exception as exc:
                    print(f"[!] Failed to close context for {target_url}: {exc}")

        if error:
            print(f"\n[!] Experience replay failed: {error}")

        return build_result(
            target_url,
            termination_reason,
            steps=performed_steps,
            links=list(site_candidates.values()),
            error=error or None,
        )

    async def _replay_interaction(
        self,
        page,
        tools: BrowserTools,
        page_state: dict,
        step: dict,
        performed_steps: list[dict],
    ) -> tuple[dict, tuple[str, str] | None]:
        """Replay one stored interaction.

        Returns the latest page state and, on failure, a
        (termination_reason, error_message) pair.
        """

        element_name = step.get("element", "")
        stored_type = step.get("type", "")
        interaction = step.get("interaction", "").strip()

        matching_elements = find_matching_elements(
            page_state, element_name, stored_type
        )

        if not matching_elements:
            return page_state, (
                "element_not_found",
                f"Element not found: {element_name}",
            )

        parsed = parse_interaction(interaction)

        if parsed is None:
            return page_state, (
                "unsupported_interaction",
                f"Unsupported interaction: {interaction}",
            )

        action, value = parsed
        value = resolve_placeholders(value, self.keywords, self.location, self.language)

        page_state, succeeded = await self._interact_with_candidates(
            page,
            tools,
            page_state,
            matching_elements,
            step,
            action,
            value,
            performed_steps,
        )

        if not succeeded:
            return page_state, (
                "interaction_failed",
                f"Interaction failed for all matching elements: {element_name}",
            )

        return page_state, None

    async def _interact_with_candidates(
        self,
        page,
        tools: BrowserTools,
        page_state: dict,
        candidates: list[dict],
        step: dict,
        action: str,
        value: str,
        performed_steps: list[dict],
    ) -> tuple[dict, bool]:
        """Try each matching element in turn until one interaction succeeds.

        After a failure the page state is refreshed and the candidates are
        resolved again; the next not-yet-tried position is used.
        """

        element_name = step.get("element", "")
        stored_type = step.get("type", "")
        interaction = step.get("interaction", "").strip()

        next_index = 0

        while next_index < len(candidates):
            candidate = candidates[next_index]
            next_index += 1
            candidate_name = candidate.get("name", "")

            try:
                tool_result = await tools.interact(
                    state_version=page_state["state_version"],
                    element_id=candidate["element_id"],
                    action=action,
                    value=value,
                )

                if tool_result.get("success", False):
                    performed_steps.append(
                        _step_record(
                            element_name, candidate.get("type", ""), interaction
                        )
                    )
                    await page.wait_for_timeout(self.settle_millis)

                    return await tools.get_page_state(), True

                print(
                    f"\n[!] Interaction failed for '{candidate_name}': "
                    f"{tool_result.get('message', 'Unknown error')}"
                )

            except Exception as exc:
                if CONTEXT_DESTROYED in str(exc):
                    print(
                        f"\n[*] Navigation detected after interacting with "
                        f"'{candidate_name}'."
                    )

                    try:
                        await page.wait_for_load_state(
                            "domcontentloaded", timeout=10000
                        )
                    except Exception as e:
                        print(
                            f"[!] Page re-load failed in after context destroyed: {e}"
                        )

                    # Treat the interaction as successful if navigation occurred.
                    performed_steps.append(
                        _step_record(
                            element_name, candidate.get("type", ""), interaction
                        )
                    )

                    return await tools.get_page_state(), True

                print(f"\n[!] Interaction failed for '{candidate_name}': {exc}")

            # Refresh the state and candidates before trying the next one.
            page_state = await tools.get_page_state()
            candidates = find_matching_elements(page_state, element_name, stored_type)

        return page_state, False

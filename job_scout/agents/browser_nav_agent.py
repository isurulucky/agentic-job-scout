import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from langchain.chat_models import BaseChatModel
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from playwright.async_api import async_playwright
from pydantic import BaseModel

from job_scout.browser_context import new_browser_context
from job_scout.navigation.nav_result import (
    WebsiteNavigationResult,
    build_result,
    normalize_job_links,
    normalize_value,
)
from job_scout.navigation.tools import BrowserTools, JobLink

EXTRACT_STEP_NAME = "Vacancy listing"
EXTRACT_STEP_TYPE = "listing"
EXTRACT_STEP_INTERACTION = "Extract vacancy links"


class PageStateSearch(Protocol):
    """Finds past page states similar to a page state (e.g. the Chroma store)."""

    def retrieve(
        self, page_state: dict, framework: str
    ) -> list[tuple[Document, float]]: ...


class ExperienceLookup(Protocol):
    """Loads a stored navigation experience by UUID (e.g. the SQLite store)."""

    def retrieve_by_uuid(self, experience_uuid: str) -> dict | None: ...


def _serialize_default(obj: object) -> object:
    """Serialize supported objects into JSON-compatible values."""
    if isinstance(obj, BaseModel):
        return obj.model_dump()

    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _step_record(element: str, element_type: str, interaction: str, success: bool):
    return {
        "element": element,
        "type": element_type,
        "interaction": interaction,
        "success": success,
    }


@dataclass
class _SiteState:
    """Mutable bookkeeping for the navigation of a single website."""

    steps: list[dict] = field(default_factory=list)
    # Page states associated with navigation steps (by step_index).
    page_states: list[dict] = field(default_factory=list)
    candidates: dict[str, JobLink] = field(default_factory=dict)
    # The most recently retrieved page state.
    current_page_state: dict = field(default_factory=dict)
    # Guidance retrieved for the current page state.
    guidance: list[dict] = field(default_factory=list)
    extraction_completed: bool = False
    termination_reason: str = "iteration_limit"
    iteration_count: int = 0

    def snapshot_page_state(self) -> dict:
        return {
            "step_index": len(self.steps),
            "page_url": self.current_page_state.get("url"),
            "page_title": self.current_page_state.get("title"),
            "page_state": self.current_page_state,
        }


class BrowserNavigationAgent:
    """Navigate careers websites and extract candidate vacancy URLs.

    The stores are optional: without both of them the agent navigates without
    guidance from previously learned experiences.
    """

    def __init__(
        self,
        keywords: str,
        location: str,
        language: str,
        llm: BaseChatModel,
        nav_vector_store: PageStateSearch | None = None,
        nav_experience_store: ExperienceLookup | None = None,
        max_iterations: int = 20,
        navigation_timeout_millis: int = 30_000,
        settle_millis: int = 3000,
        tools_factory: Callable[..., BrowserTools] = BrowserTools,
    ) -> None:
        self.keywords = keywords
        self.location = location
        self.language = language
        self.nav_vec_store = nav_vector_store
        self.nav_exp_store = nav_experience_store
        self.llm = llm
        self.max_iterations = max_iterations
        self.navigation_timeout_millis = navigation_timeout_millis
        self.settle_millis = settle_millis
        self._tools_factory = tools_factory
        self._page_state_tool = "get_page_state"
        self._interact_tool = "interact"
        self._extract_urls_tool = "extract_urls"

    def _build_system_prompt(self) -> str:
        return f"""
        You are an autonomous browser agent responsible for discovering
        job vacancy URLs on careers websites.

        Filtering criteria:
        - Keywords: "{self.keywords}"
        - Location: "{self.location}"
        - Language: "{self.language}"

        Use the following approach:

        1. OBSERVE: Always call `{self._page_state_tool}` before deciding what to do.
        2. DECIDE: Choose the best action based on the current page state and search criteria.
        3. ACT: Use `{self._interact_tool}` to navigate the website or apply relevant job-search filters. Avoid unrelated inputs and interactions.
        4. VERIFY: After every `{self._interact_tool}` call, call `{self._page_state_tool}` to verify the outcome. Never call `{self._interact_tool}` twice consecutively.

        Navigation guidelines:
        - Always dismiss cookie banners, consent forms, privacy settings forms and any other similar form when they appear.
        If an overlay blocks interaction, resolve it before attempting to interact with underlying page elements.
        - Focus on careers pages, job listings, and vacancy search interfaces.
        - Prefer job-related filters and vacancy links over unnecessary navigation.
        - Avoid unrelated pages, arbitrary clicks, repeated ineffective actions, and navigation loops.
        - Use the search criteria to guide navigation and available filtering.
        - Filling a search field or filter does not necessarily apply its value. 
        After entering a value, inspect the updated page state and click the  associated Search, Submit, Apply, or similar button when required.
        - For dropdowns and autocomplete fields, select the most suitable option.
        - If a dropdown does not contain an exact match for the filtering criteria, choose the most suitable option (e.g. a town or area instead of the country) by clicking on it.
        - If an Apply, Done, Confirm or similar button is available, click it to apply the selection. Verify that searches and filters have actually been applied before proceeding.

        Once navigation and filtering are complete, collect candidate vacancy URLs
        and their visible link text by calling `{self._extract_urls_tool}`.
        """

    def _page_state_with_matching_nav_steps(
        self,
        results: list[tuple[Document, float]],
    ) -> list[dict]:

        experiences = []

        for document, score in results:
            prev_experience = self.nav_exp_store.retrieve_by_uuid(
                document.metadata["experience_uuid"]
            )

            if not prev_experience:
                continue

            step_index = document.metadata["step_index"]
            steps = prev_experience["experiences"].get("steps", [])

            # Vector entries can outlive the steps they point to.
            if not 0 <= step_index < len(steps):
                continue

            navigation_step = steps[step_index]

            if not navigation_step.get("success", False):
                continue

            experiences.append(
                {
                    "relevance": round(score, 3),
                    "page_state": document.page_content,
                    "navigation_step": navigation_step,
                }
            )

        return experiences

    def _retrieve_guidance(self, page_state: dict, framework: str) -> list[dict]:
        """Similar past page states with their navigation steps (if stores exist)."""

        if self.nav_vec_store is None or self.nav_exp_store is None:
            return []

        similar_states = self.nav_vec_store.retrieve(
            page_state=page_state,
            framework=framework,
        )

        if not similar_states:
            return []

        guidance = self._page_state_with_matching_nav_steps(similar_states)

        if guidance:
            print(f"\n[*] Retrieved {len(guidance)} relevant navigation steps.")
            print(f"\n[*] Page state and nav step #1: {guidance[0]}")

        return guidance

    @staticmethod
    def _guidance_message(guidance: list[dict]) -> HumanMessage:
        return HumanMessage(
            content=(
                "Relevant previous navigation experiences:\n"
                + json.dumps(
                    guidance,
                    ensure_ascii=False,
                    default=_serialize_default,
                )
                + "\n\nUse these experiences as guidance when deciding how to navigate the current website. "
                "Look for similar elements, actions, and navigation patterns, but do not assume that element names or page structures are identical. "
                "Adapt the suggested actions to the current page state and navigation context."
            )
        )

    def _stored_value(self, value: str) -> str:
        """Map search parameters to placeholders so experiences are reusable."""

        if not value:
            return value

        normalized_value = normalize_value(value)

        if normalized_value == normalize_value(self.keywords):
            return "{{keywords}}"

        if normalized_value == normalize_value(self.location):
            return "{{location}}"

        if self.language and normalized_value == normalize_value(self.language):
            return "{{language}}"

        return value

    def _describe_interaction(
        self, tool_args: dict, page_state: dict
    ) -> tuple[str, str, str]:
        """Resolve (element name, element type, description) of an interact call."""

        element_id = tool_args.get("element_id")
        action = tool_args.get("action", "")
        stored_value = self._stored_value(tool_args.get("value") or "")

        matched_element = next(
            (
                element
                for element in page_state.get("elements", [])
                if element.get("element_id") == element_id
            ),
            None,
        )

        if matched_element:
            element_name = matched_element.get("name", "")
            element_type = matched_element.get("type", "")
        else:
            element_name = f"Unknown element (element_id={element_id})"
            element_type = ""

        if action == "click":
            description = "Click"
        elif action == "fill":
            description = f"Enter text: {stored_value}"
        elif action == "check":
            description = "Check"
        elif action == "select":
            description = f"Select option: {stored_value}"
        else:
            description = str(action)

        return element_name, element_type, description

    def _build_tools(self, browser_tools: BrowserTools) -> list[StructuredTool]:
        # This agent handles navigation and URL extraction only.
        return [
            StructuredTool.from_function(
                coroutine=browser_tools.get_page_state,
                name=self._page_state_tool,
            ),
            StructuredTool.from_function(
                coroutine=browser_tools.interact,
                name=self._interact_tool,
            ),
            StructuredTool.from_function(
                coroutine=browser_tools.extract_urls,
                name=self._extract_urls_tool,
            ),
        ]

    async def run(
        self,
        target_url_to_framework: dict[str, str],
        headless: bool = False,
    ) -> list[WebsiteNavigationResult]:
        """Navigate target websites and return per-website navigation results."""

        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(headless=headless)

            try:
                return await self.run_with_browser(browser, target_url_to_framework)
            finally:
                await browser.close()

    async def run_with_browser(
        self,
        browser,
        target_url_to_framework: dict[str, str],
    ) -> list[WebsiteNavigationResult]:
        """Navigate each website using an already launched browser."""

        return [
            await self._navigate_site(browser, target_url, framework)
            for target_url, framework in target_url_to_framework.items()
        ]

    async def _navigate_site(
        self, browser, target_url: str, framework: str
    ) -> WebsiteNavigationResult:
        """Navigate one website in a fresh context and always return a result."""

        context = None
        state = _SiteState()

        try:
            context = await new_browser_context(browser)
            page = await context.new_page()

            print(f"\n[*] Navigating to {target_url}...")

            try:
                await page.goto(
                    target_url,
                    wait_until="domcontentloaded",
                    timeout=self.navigation_timeout_millis,
                )
                await page.wait_for_timeout(self.settle_millis)

            except Exception as exc:
                print(f"[!] Page load error for {target_url}: {exc}")

                return build_result(target_url, "navigation_error")

            await self._agent_loop(
                self._tools_factory(page), state, target_url, framework
            )

            print(
                f"\n[*] Finished processing {target_url}: "
                f"{state.termination_reason}; "
                f"found {len(state.candidates)} candidate links."
            )

            return self._site_result(target_url, state)

        except Exception as exc:
            print(f"[!] Failed to process {target_url}: {exc}")

            # Preserve a result even when processing this site fails.
            return self._site_result(target_url, state, "site_error", str(exc))

        finally:
            if context is not None:
                try:
                    await context.close()

                except Exception as exc:
                    print(f"[!] Failed to close context for {target_url}: {exc}")

    @staticmethod
    def _site_result(
        target_url: str,
        state: _SiteState,
        termination_reason: str | None = None,
        error: str | None = None,
    ) -> WebsiteNavigationResult:
        return build_result(
            target_url,
            termination_reason or state.termination_reason,
            steps=state.steps,
            links=list(state.candidates.values()),
            error=error,
            page_states=state.page_states,
            iteration_count=state.iteration_count,
        )

    async def _agent_loop(
        self,
        browser_tools: BrowserTools,
        state: _SiteState,
        target_url: str,
        framework: str,
    ) -> None:
        """Let the LLM drive the tools until extraction, stop, error or the limit."""

        tools = self._build_tools(browser_tools)
        tools_map = {tool.name: tool for tool in tools}
        llm_with_tools = self.llm.bind_tools(tools)

        base_messages = [
            SystemMessage(content=self._build_system_prompt()),
            HumanMessage(content=f"Begin by observing the page state at {target_url}."),
        ]
        messages = base_messages.copy()

        for iteration in range(self.max_iterations):
            print(f"\n--- Iteration {iteration + 1}/{self.max_iterations} ---")
            state.iteration_count = iteration + 1

            # Add retrieved experience guidance only to this invocation.
            # Do not append it to persistent messages.
            llm_messages = messages

            if state.guidance:
                llm_messages = messages + [self._guidance_message(state.guidance)]

            try:
                ai_msg = await llm_with_tools.ainvoke(llm_messages)

            except Exception as exc:
                state.termination_reason = "model_error"
                print(f"[!] Model invocation failed for {target_url}: {exc}")
                break

            if not ai_msg.tool_calls:
                state.termination_reason = "agent_stopped"
                print(f"[*] Agent stopped calling tools. Response: {ai_msg.content}")
                break

            # Keep only the tool responses from this iteration.
            iteration_tool_messages = []

            for tool_call in ai_msg.tool_calls:
                iteration_tool_messages.append(
                    await self._execute_tool_call(
                        tool_call, tools_map, state, target_url, framework
                    )
                )

                if state.extraction_completed:
                    break

            # Keep the base messages and only the latest assistant tool-call
            # message and its responses. This prevents previous page states
            # from accumulating.
            messages = base_messages + [ai_msg] + iteration_tool_messages

            if state.extraction_completed:
                break

    async def _execute_tool_call(
        self,
        tool_call: dict,
        tools_map: dict[str, StructuredTool],
        state: _SiteState,
        target_url: str,
        framework: str,
    ) -> ToolMessage:
        """Run one tool call, update the site state and return its ToolMessage."""

        tool_name = tool_call["name"]
        tool_args = tool_call.get("args", {})
        chosen_tool = tools_map.get(tool_name)

        if chosen_tool is None:
            return self._tool_message(
                tool_call["id"],
                {"success": False, "message": f"Unknown tool: {tool_name}"},
            )

        # Resolve the element name and type using the latest page state
        # before executing an interaction.
        element_name = element_type = interaction_description = ""

        if tool_name == self._interact_tool:
            element_name, element_type, interaction_description = (
                self._describe_interaction(tool_args, state.current_page_state)
            )

        try:
            tool_result = await chosen_tool.ainvoke(tool_args)
            tool_success = True

            if tool_name == self._page_state_tool:
                # Save the latest page state so that element IDs can be
                # mapped to names; reset guidance for every new page state.
                state.current_page_state = tool_result
                state.guidance = []
                state.guidance = self._retrieve_guidance(tool_result, framework)

            elif tool_name == self._interact_tool:
                # Propagate the actual interaction result instead of
                # always reporting success.
                tool_success = bool(tool_result.get("success", False))

                # Capture the page state preceding the interaction only when
                # it succeeds.
                if tool_success:
                    state.page_states.append(state.snapshot_page_state())

                state.steps.append(
                    _step_record(
                        element_name,
                        element_type,
                        interaction_description,
                        tool_success,
                    )
                )

            elif tool_name == self._extract_urls_tool:
                tool_result = self._record_extraction(tool_result, state)

            tool_response = {"success": tool_success, "data": tool_result}

        except Exception as exc:
            print(
                f"[!] Tool invocation failed for {target_url}, tool={tool_name}: {exc}"
            )

            # Record failed interactions and extractions.
            if tool_name == self._interact_tool:
                state.steps.append(
                    _step_record(
                        element_name, element_type, interaction_description, False
                    )
                )

            elif tool_name == self._extract_urls_tool:
                state.steps.append(
                    _step_record(
                        EXTRACT_STEP_NAME,
                        EXTRACT_STEP_TYPE,
                        EXTRACT_STEP_INTERACTION,
                        False,
                    )
                )

            tool_response = {
                "success": False,
                "message": f"Tool invocation failed for {tool_name}: {exc}",
            }

        return self._tool_message(tool_call["id"], tool_response)

    @staticmethod
    def _record_extraction(tool_result: object, state: _SiteState) -> list[JobLink]:
        """Store extracted links and the final listing page state."""

        # Capture the final listing page state before extracting vacancy URLs.
        if state.current_page_state:
            state.page_states.append(state.snapshot_page_state())

        extracted_links = normalize_job_links(tool_result)

        for job_link in extracted_links:
            state.candidates[job_link.url] = job_link

        state.steps.append(
            _step_record(
                EXTRACT_STEP_NAME,
                EXTRACT_STEP_TYPE,
                EXTRACT_STEP_INTERACTION,
                bool(extracted_links),
            )
        )

        state.extraction_completed = True
        state.termination_reason = "extraction_complete"

        return extracted_links

    @staticmethod
    def _tool_message(tool_call_id: str, response: dict) -> ToolMessage:
        return ToolMessage(
            tool_call_id=tool_call_id,
            content=json.dumps(response, default=_serialize_default),
        )

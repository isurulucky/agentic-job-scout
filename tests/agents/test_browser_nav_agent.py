import json

import pytest
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, ToolMessage

from job_scout.agents.browser_nav_agent import BrowserNavigationAgent
from job_scout.navigation.tools import JobLink
from tests.fakes import (
    FakeBrowser,
    FakeLLM,
    FakeTools,
    ai,
    element,
    tool_call,
    tools_factory_for,
)

URL = "https://example.com/careers"
LINKS = [JobLink(url="https://example.com/jobs/1", text="Engineer")]
SEARCH_PAGE = [element(1, "Search"), element(2, "Keywords", "text_input")]


class FakeVectorStore:
    def __init__(self, results=None):
        self.results = results or []
        self.calls: list[tuple[dict, str]] = []

    def retrieve(self, page_state, framework):
        self.calls.append((page_state, framework))
        return self.results


class FakeExperienceStore:
    def __init__(self, experiences: dict):
        self.experiences = experiences

    def retrieve_by_uuid(self, experience_uuid):
        return self.experiences.get(experience_uuid)


def make_agent(llm, tools, **kwargs):
    return BrowserNavigationAgent(
        keywords="python developer",
        location="Berlin",
        language="English",
        llm=llm,
        settle_millis=0,
        tools_factory=tools_factory_for(*tools)
        if isinstance(tools, tuple)
        else tools_factory_for(tools),
        **kwargs,
    )


def observe(call_id):
    return tool_call("get_page_state", call_id)


def interact(call_id, element_id=1, action="click", value="", version=1):
    return tool_call(
        "interact",
        call_id,
        state_version=version,
        element_id=element_id,
        action=action,
        value=value,
    )


def extract(call_id):
    return tool_call("extract_urls", call_id)


async def navigate(agent, browser=None):
    browser = browser or FakeBrowser()
    results = await agent.run_with_browser(browser, {URL: "custom-example.com"})
    return results[0], browser


def tool_messages(messages):
    return [m for m in messages if isinstance(m, ToolMessage)]


# --- helpers -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("Python  Developer", "{{keywords}}"),
        ("berlin", "{{location}}"),
        ("ENGLISH", "{{language}}"),
        ("Remote", "Remote"),
        ("", ""),
    ],
)
def test_stored_value_maps_search_parameters_to_placeholders(value, expected):
    agent = make_agent(FakeLLM([]), FakeTools())

    assert agent._stored_value(value) == expected


def test_describe_interaction():
    agent = make_agent(FakeLLM([]), FakeTools())
    page_state = {"elements": SEARCH_PAGE}

    assert agent._describe_interaction(
        {"element_id": 1, "action": "click"}, page_state
    ) == ("Search", "button", "Click")
    assert agent._describe_interaction(
        {"element_id": 2, "action": "fill", "value": "Berlin"}, page_state
    ) == ("Keywords", "text_input", "Enter text: {{location}}")
    assert (
        agent._describe_interaction(
            {"element_id": 2, "action": "select", "value": "Europe"}, page_state
        )[2]
        == "Select option: Europe"
    )
    assert (
        agent._describe_interaction({"element_id": 2, "action": "check"}, page_state)[2]
        == "Check"
    )
    assert (
        agent._describe_interaction({"element_id": 2, "action": "hover"}, page_state)[2]
        == "hover"
    )
    assert agent._describe_interaction(
        {"element_id": 9, "action": "click"}, page_state
    ) == (
        "Unknown element (element_id=9)",
        "",
        "Click",
    )


def test_describe_interaction_with_null_value_does_not_store_none():
    """Regression: a null value used to be stored as 'Enter text: None'."""
    agent = make_agent(FakeLLM([]), FakeTools())

    description = agent._describe_interaction(
        {"element_id": 2, "action": "fill", "value": None}, {"elements": SEARCH_PAGE}
    )[2]

    assert description == "Enter text: "


# --- navigation loop ---------------------------------------------------------


async def test_full_navigation_records_experience():
    llm = FakeLLM(
        [
            ai(observe("1")),
            ai(interact("2", element_id=2, action="fill", value="Python Developer")),
            ai(observe("3")),
            ai(extract("4")),
        ]
    )
    tools = FakeTools(states=[SEARCH_PAGE, SEARCH_PAGE], links=LINKS)

    result, browser = await navigate(make_agent(llm, tools))

    assert result.termination_reason == "extraction_complete"
    assert result.iteration_count == 4
    assert result.job_links == LINKS
    assert result.result_count == 1
    assert result.experience["steps"] == [
        {
            "element": "Keywords",
            "type": "text_input",
            "interaction": "Enter text: {{keywords}}",
            "success": True,
        },
        {
            "element": "Vacancy listing",
            "type": "listing",
            "interaction": "Extract vacancy links",
            "success": True,
        },
    ]
    assert [(p["step_index"], p["page_url"]) for p in result.page_states] == [
        (0, "https://example.com/careers"),
        (1, "https://example.com/careers"),
    ]
    assert browser.contexts[0].closed


async def test_failed_interaction_is_recorded_without_page_state():
    llm = FakeLLM([ai(observe("1")), ai(interact("2")), ai()])
    tools = FakeTools(
        states=[SEARCH_PAGE],
        interact_results=[{"success": False, "error": "STALE_STATE"}],
    )

    result, _ = await navigate(make_agent(llm, tools))

    assert result.experience["steps"] == [
        {
            "element": "Search",
            "type": "button",
            "interaction": "Click",
            "success": False,
        }
    ]
    assert result.page_states == []
    response = json.loads(tool_messages(llm.received[-1])[0].content)
    assert response["success"] is False
    assert response["data"]["error"] == "STALE_STATE"


async def test_tool_exceptions_are_reported_to_the_model_and_recorded():
    llm = FakeLLM([ai(observe("1")), ai(interact("2")), ai(extract("3")), ai()])
    tools = FakeTools(
        states=[SEARCH_PAGE],
        interact_results=[RuntimeError("click crashed")],
        extract_error=RuntimeError("extract crashed"),
    )

    result, _ = await navigate(make_agent(llm, tools))

    assert result.termination_reason == "agent_stopped"
    assert [(s["element"], s["success"]) for s in result.experience["steps"]] == [
        ("Search", False),
        ("Vacancy listing", False),
    ]
    message = json.loads(tool_messages(llm.received[2])[0].content)
    assert message == {
        "success": False,
        "message": "Tool invocation failed for interact: click crashed",
    }


async def test_zero_extracted_links_still_completes_extraction():
    llm = FakeLLM([ai(observe("1")), ai(extract("2"))])
    tools = FakeTools(states=[SEARCH_PAGE], links=[])

    result, _ = await navigate(make_agent(llm, tools))

    assert result.termination_reason == "extraction_complete"
    assert result.result_count == 0
    assert result.experience["steps"][-1]["success"] is False


async def test_unknown_tool_gets_an_error_response():
    llm = FakeLLM([ai(tool_call("teleport", "1")), ai()])

    result, _ = await navigate(make_agent(llm, FakeTools()))

    assert result.termination_reason == "agent_stopped"
    response = json.loads(tool_messages(llm.received[1])[0].content)
    assert response == {"success": False, "message": "Unknown tool: teleport"}


async def test_model_error_stops_navigation():
    llm = FakeLLM([ai(observe("1")), RuntimeError("rate limited")])

    result, browser = await navigate(make_agent(llm, FakeTools()))

    assert result.termination_reason == "model_error"
    assert result.iteration_count == 2
    assert browser.contexts[0].closed


async def test_iteration_limit():
    llm = FakeLLM([ai(observe("1")), ai(observe("2")), ai(observe("3"))])

    result, _ = await navigate(make_agent(llm, FakeTools(), max_iterations=3))

    assert result.termination_reason == "iteration_limit"
    assert result.iteration_count == 3
    assert result.result_count == 0


async def test_only_latest_tool_exchange_is_kept_between_iterations():
    llm = FakeLLM([ai(observe("1")), ai(observe("2")), ai(observe("3")), ai()])

    await navigate(make_agent(llm, FakeTools(states=[SEARCH_PAGE])))

    # system + human + latest assistant message + its single tool message
    assert [len(messages) for messages in llm.received] == [2, 4, 4, 4]


async def test_navigation_error_skips_the_model_and_closes_context():
    llm = FakeLLM([])
    browser = FakeBrowser(goto_error=TimeoutError("slow"))

    result, _ = await navigate(make_agent(llm, FakeTools()), browser)

    assert result.termination_reason == "navigation_error"
    assert result.experience["steps"] == []
    assert llm.received == []
    assert browser.contexts[0].closed


async def test_unexpected_error_yields_site_error_result():
    class BrokenLLM(FakeLLM):
        def bind_tools(self, tools):
            raise RuntimeError("cannot bind")

    result, browser = await navigate(make_agent(BrokenLLM([]), FakeTools()))

    assert result.termination_reason == "site_error"
    assert result.experience["error"] == "cannot bind"
    assert browser.contexts[0].closed


async def test_context_close_failure_does_not_lose_the_result():
    llm = FakeLLM([ai(observe("1")), ai(extract("2"))])
    browser = FakeBrowser(close_error=RuntimeError("close failed"))
    tools = FakeTools(states=[SEARCH_PAGE], links=LINKS)

    result, _ = await navigate(make_agent(llm, tools), browser)

    assert result.termination_reason == "extraction_complete"


async def test_sites_are_isolated_from_each_other():
    llm = FakeLLM([RuntimeError("down"), ai(observe("1")), ai(extract("2"))])
    tools = FakeTools(states=[SEARCH_PAGE], links=LINKS)
    agent = make_agent(llm, tools)

    results = await agent.run_with_browser(
        FakeBrowser(), {URL: "custom-example.com", "https://b.example.com": "custom-b"}
    )

    assert [r.termination_reason for r in results] == [
        "model_error",
        "extraction_complete",
    ]


async def test_run_launches_browser_and_closes_it(monkeypatch):
    browser = FakeBrowser()
    launched = {}

    class FakeChromium:
        @staticmethod
        async def launch(headless):
            launched["headless"] = headless
            return browser

    class FakePlaywright:
        chromium = FakeChromium

    class FakeManager:
        async def __aenter__(self):
            return FakePlaywright

        async def __aexit__(self, *exc):
            return False

    monkeypatch.setattr(
        "job_scout.agents.browser_nav_agent.async_playwright", FakeManager
    )
    llm = FakeLLM([ai(observe("1")), ai(extract("2"))])
    agent = make_agent(llm, FakeTools(states=[SEARCH_PAGE], links=LINKS))

    [result] = await agent.run({URL: "custom-example.com"}, headless=True)

    assert result.termination_reason == "extraction_complete"
    assert launched == {"headless": True}
    assert browser.closed


# --- guidance from previous experiences ---------------------------------------


def guidance_stores(step_index=0, step=None):
    document = Document(
        page_content="button: Search",
        metadata={"experience_uuid": "exp-1", "step_index": step_index},
    )
    step = step or {
        "element": "Search",
        "type": "button",
        "interaction": "Click",
        "success": True,
    }
    return (
        FakeVectorStore([(document, 0.93456)]),
        FakeExperienceStore({"exp-1": {"experiences": {"steps": [step]}}}),
    )


def guidance_messages(messages):
    return [
        m
        for m in messages
        if isinstance(m, HumanMessage)
        and m.content.startswith("Relevant previous navigation experiences")
    ]


async def test_guidance_is_added_only_to_the_invocation_after_a_page_state():
    vectors, experiences = guidance_stores()
    llm = FakeLLM([ai(observe("1")), ai(extract("2"))])
    tools = FakeTools(states=[SEARCH_PAGE], links=LINKS)
    agent = make_agent(
        llm, tools, nav_vector_store=vectors, nav_experience_store=experiences
    )

    result, _ = await navigate(agent)

    assert result.termination_reason == "extraction_complete"
    assert guidance_messages(llm.received[0]) == []
    [message] = guidance_messages(llm.received[1])
    payload = message.content.split("experiences:\n")[1].split("\n\nUse these")[0]
    assert json.loads(payload) == [
        {
            "relevance": 0.935,
            "page_state": "button: Search",
            "navigation_step": {
                "element": "Search",
                "type": "button",
                "interaction": "Click",
                "success": True,
            },
        }
    ]
    assert vectors.calls[0][1] == "custom-example.com"


@pytest.mark.parametrize(
    "document_kwargs",
    [
        {"step_index": 5},
        {"step_index": -1},
        {"step": {"element": "x", "success": False}},
    ],
)
async def test_unusable_guidance_is_skipped(document_kwargs):
    """Out-of-range step_index used to raise; failed past steps are skipped."""
    vectors, experiences = guidance_stores(**document_kwargs)
    llm = FakeLLM([ai(observe("1")), ai(extract("2"))])
    tools = FakeTools(states=[SEARCH_PAGE], links=LINKS)
    agent = make_agent(
        llm, tools, nav_vector_store=vectors, nav_experience_store=experiences
    )

    result, _ = await navigate(agent)

    assert result.termination_reason == "extraction_complete"
    assert guidance_messages(llm.received[1]) == []
    # The page state tool itself must still succeed.
    response = json.loads(tool_messages(llm.received[1])[0].content)
    assert response["success"] is True


async def test_missing_experience_is_skipped():
    vectors, _ = guidance_stores()
    agent = make_agent(
        FakeLLM([]),
        FakeTools(),
        nav_vector_store=vectors,
        nav_experience_store=FakeExperienceStore({}),
    )

    assert agent._page_state_with_matching_nav_steps(vectors.results) == []


async def test_navigation_works_without_stores():
    llm = FakeLLM([ai(observe("1")), ai(extract("2"))])
    tools = FakeTools(states=[SEARCH_PAGE], links=LINKS)

    result, _ = await navigate(make_agent(llm, tools))

    assert result.termination_reason == "extraction_complete"
    assert all(guidance_messages(messages) == [] for messages in llm.received)


async def test_vector_store_alone_is_not_queried():
    vectors, _ = guidance_stores()
    llm = FakeLLM([ai(observe("1")), ai(extract("2"))])
    tools = FakeTools(states=[SEARCH_PAGE], links=LINKS)
    agent = make_agent(llm, tools, nav_vector_store=vectors)

    result, _ = await navigate(agent)

    assert result.termination_reason == "extraction_complete"
    assert vectors.calls == []

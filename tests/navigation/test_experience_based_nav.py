import pytest

from job_scout.navigation.experience_based_nav import (
    ExperienceBasedNavigator,
    find_matching_elements,
    normalize_element_name,
    parse_interaction,
    resolve_placeholders,
)
from job_scout.navigation.tools import JobLink
from tests.fakes import FakeBrowser, FakeTools, element, tools_factory_for

URL = "https://example.com/careers"
LINKS = [JobLink(url="https://example.com/jobs/1", text="Engineer")]


def navigator(*tools, **kwargs):
    return ExperienceBasedNavigator(
        keywords="python developer",
        location="Berlin",
        language="English",
        settle_millis=0,
        tools_factory=tools_factory_for(*tools),
        **kwargs,
    )


def step(element_name, type_, interaction, success=True):
    return {
        "element": element_name,
        "type": type_,
        "interaction": interaction,
        "success": success,
    }


EXTRACT = step("Vacancy listing", "listing", "Extract vacancy links")


async def replay(nav, experiences, browser=None):
    browser = browser or FakeBrowser()
    return await nav.run_with_browser(browser, [URL], {URL: experiences})


# --- pure helpers ------------------------------------------------------------


def test_normalize_element_name():
    assert normalize_element_name("  Search,   JOBS! ") == "search jobs"
    assert normalize_element_name("Café – Jobs") == "café jobs"


def test_find_matching_elements_exact_then_partial():
    state = {
        "elements": [
            element(1, "Search", "button"),
            element(2, "Search jobs now", "button"),
            element(3, "Search", "link"),
        ]
    }

    assert [
        e["element_id"] for e in find_matching_elements(state, "search", "button")
    ] == [1]
    assert [
        e["element_id"] for e in find_matching_elements(state, "Search jobs", "button")
    ] == [1, 2]  # partial matching works in both directions
    assert find_matching_elements(state, "Apply", "button") == []


def test_find_matching_elements_excludes_disabled_and_empty_names():
    state = {
        "elements": [
            element(1, "Search", "button", disabled=True),
            element(2, "", "button"),
        ]
    }

    assert find_matching_elements(state, "Search", "button") == []
    assert find_matching_elements(state, "", "button") == [state["elements"][1]]


@pytest.mark.parametrize(
    ("interaction", "expected"),
    [
        ("Click", ("click", "")),
        ("Check", ("check", "")),
        ("Enter text: {{keywords}}", ("fill", "{{keywords}}")),
        ("Select option: Europe", ("select", "Europe")),
        ("Hover", None),
        ("", None),
    ],
)
def test_parse_interaction(interaction, expected):
    assert parse_interaction(interaction) == expected


def test_resolve_placeholders():
    assert (
        resolve_placeholders(
            "{{keywords}} in {{location}} ({{language}})", "py", "NL", "EN"
        )
        == "py in NL (EN)"
    )


# --- replay ------------------------------------------------------------------


async def test_replay_fills_placeholders_and_extracts_links():
    tools = FakeTools(
        states=[
            [element(1, "Keywords", "text_input"), element(2, "Search")],
            [element(1, "Keywords", "text_input"), element(2, "Search")],
            [element(2, "Search")],
            [element(2, "Search")],
        ],
        links=LINKS,
    )
    experience = {
        "steps": [
            step("Keywords", "text_input", "Enter text: {{keywords}}"),
            step("Search", "button", "Click"),
            EXTRACT,
        ]
    }

    [result] = await replay(navigator(tools), [experience])

    assert result.termination_reason == "extraction_complete"
    assert result.result_count == 1
    assert result.job_links == LINKS
    assert [c["action"] for c in tools.interact_calls] == ["fill", "click"]
    assert tools.interact_calls[0]["value"] == "python developer"
    assert [s["interaction"] for s in result.experience["steps"]] == [
        "Enter text: {{keywords}}",
        "Click",
        "Extract vacancy links",
    ]
    assert "error" not in result.experience


async def test_replay_uses_state_version_of_latest_state():
    tools = FakeTools(states=[[element(1, "Search")]], links=LINKS)
    experience = {"steps": [step("Search", "button", "Click"), EXTRACT]}

    await replay(navigator(tools), [experience])

    assert tools.interact_calls[0]["state_version"] == 1


async def test_replay_skips_steps_that_failed_when_recorded():
    tools = FakeTools(states=[[element(1, "Search")]], links=LINKS)
    experience = {
        "steps": [
            step("Missing", "button", "Click", success=False),
            step("Search", "button", "Click"),
            EXTRACT,
        ]
    }

    [result] = await replay(navigator(tools), [experience])

    assert result.termination_reason == "extraction_complete"
    assert len(tools.interact_calls) == 1


async def test_single_experience_dict_is_accepted():
    tools = FakeTools(links=LINKS)

    [result] = await replay(navigator(tools), {"steps": [EXTRACT]})

    assert result.termination_reason == "extraction_complete"


async def test_no_experience_result():
    nav = navigator(FakeTools())

    [result] = await nav.run_with_browser(FakeBrowser(), [URL], {})

    assert result.termination_reason == "no_experience"
    assert result.result_count == 0
    assert result.experience["steps"] == []


@pytest.mark.parametrize(
    ("steps", "tools_kwargs", "reason"),
    [
        ([step("Gone", "button", "Click"), EXTRACT], {}, "element_not_found"),
        (
            [step("Search", "button", "Hover"), EXTRACT],
            {"states": [[element(1, "Search")]]},
            "unsupported_interaction",
        ),
        (
            [step("Search", "button", "Click"), EXTRACT],
            {
                "states": [[element(1, "Search")]],
                "interact_results": [{"success": False, "message": "boom"}],
            },
            "interaction_failed",
        ),
        ([EXTRACT], {"links": []}, "extraction_failed"),
        (
            [step("Search", "button", "Click")],
            {"states": [[element(1, "Search")]]},
            "extraction_not_attempted",
        ),
        ([], {}, "extraction_not_attempted"),
    ],
)
async def test_replay_failure_reasons(steps, tools_kwargs, reason):
    tools = FakeTools(**tools_kwargs)

    [result] = await replay(navigator(tools), [{"steps": steps}])

    assert result.termination_reason == reason
    assert result.result_count == 0
    assert result.experience["error"]


async def test_goto_failure_is_replay_error_and_context_closed():
    browser = FakeBrowser(goto_error=TimeoutError("timeout"))

    [result] = await replay(navigator(FakeTools()), [{"steps": [EXTRACT]}], browser)

    assert result.termination_reason == "replay_error"
    assert result.experience["error"] == "timeout"
    assert browser.contexts[0].closed


async def test_second_experience_is_tried_when_first_fails_and_stops_after_success():
    first = FakeTools()  # no matching element
    second = FakeTools(states=[[element(1, "Search")]], links=LINKS)
    third = FakeTools(links=LINKS)
    browser = FakeBrowser()
    experiences = [
        {"steps": [step("Gone", "button", "Click"), EXTRACT]},
        {"steps": [step("Search", "button", "Click"), EXTRACT]},
        {"steps": [EXTRACT]},
    ]

    [result] = await replay(navigator(first, second, third), experiences, browser)

    assert result.termination_reason == "extraction_complete"
    assert len(browser.contexts) == 2
    assert third.extract_calls == 0
    assert all(context.closed for context in browser.contexts)


async def test_last_failure_is_returned_when_all_experiences_fail():
    nav = navigator(FakeTools())
    experiences = [
        {"steps": [step("Gone", "button", "Click")]},
        {"steps": []},
    ]

    [result] = await replay(nav, experiences)

    assert result.termination_reason == "extraction_not_attempted"


async def test_same_name_candidates_are_each_tried_once_in_order():
    """Regression: retries used to re-pick the first same-name element."""
    same_name = [element(1, "Apply"), element(2, "Apply"), element(3, "Apply")]
    tools = FakeTools(
        states=[same_name],
        interact_results=[
            {"success": False, "message": "covered"},
            {"success": False, "message": "covered"},
            {"success": True},
        ],
        links=LINKS,
    )
    experience = {"steps": [step("Apply", "button", "Click"), EXTRACT]}

    [result] = await replay(navigator(tools), [experience])

    assert [c["element_id"] for c in tools.interact_calls] == [1, 2, 3]
    assert result.termination_reason == "extraction_complete"


async def test_interaction_exception_moves_on_to_next_candidate():
    tools = FakeTools(
        states=[[element(1, "Apply"), element(2, "Apply")]],
        interact_results=[RuntimeError("detached"), {"success": True}],
        links=LINKS,
    )
    experience = {"steps": [step("Apply", "button", "Click"), EXTRACT]}

    [result] = await replay(navigator(tools), [experience])

    assert [c["element_id"] for c in tools.interact_calls] == [1, 2]
    assert result.termination_reason == "extraction_complete"


async def test_destroyed_execution_context_counts_as_success():
    tools = FakeTools(
        states=[[element(1, "Search")]],
        interact_results=[RuntimeError("Execution context was destroyed")],
        links=LINKS,
    )
    experience = {"steps": [step("Search", "button", "Click"), EXTRACT]}

    [result] = await replay(navigator(tools), [experience])

    assert result.termination_reason == "extraction_complete"
    assert len(tools.interact_calls) == 1
    assert result.experience["steps"][0]["success"] is True


async def test_context_close_failure_does_not_lose_results():
    """Regression: an exception from context.close() used to abort run()."""
    browser = FakeBrowser(close_error=RuntimeError("close failed"))
    tools = FakeTools(links=LINKS)

    [result] = await replay(navigator(tools), [{"steps": [EXTRACT]}], browser)

    assert result.termination_reason == "extraction_complete"


async def test_each_url_gets_its_own_result():
    other = "https://other.example.com/jobs"
    nav = navigator(FakeTools(links=LINKS), FakeTools())

    results = await nav.run_with_browser(
        FakeBrowser(),
        [URL, other],
        {URL: [{"steps": [EXTRACT]}], other: [{"steps": []}]},
    )

    assert [r.url for r in results] == [URL, other]
    assert [r.termination_reason for r in results] == [
        "extraction_complete",
        "extraction_not_attempted",
    ]


async def test_run_launches_browser_and_closes_it(monkeypatch):
    browser = FakeBrowser()

    class FakePlaywright:
        class chromium:
            launched_with = None

            @staticmethod
            async def launch(headless):
                FakePlaywright.chromium.launched_with = headless
                return browser

    class FakeManager:
        async def __aenter__(self):
            return FakePlaywright

        async def __aexit__(self, *exc):
            return False

    monkeypatch.setattr(
        "job_scout.navigation.experience_based_nav.async_playwright", FakeManager
    )
    nav = navigator(FakeTools(links=LINKS))

    [result] = await nav.run([URL], {URL: [{"steps": [EXTRACT]}]}, headless=True)

    assert result.termination_reason == "extraction_complete"
    assert FakePlaywright.chromium.launched_with is True
    assert browser.closed

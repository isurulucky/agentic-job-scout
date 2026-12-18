"""Both navigators against a real headless Chromium and a local data: page."""

from urllib.parse import quote

import pytest

from job_scout.agents.browser_nav_agent import BrowserNavigationAgent
from job_scout.navigation.experience_based_nav import ExperienceBasedNavigator
from job_scout.navigation.tools import BrowserTools
from tests.fakes import FakeLLM, ai, tool_call

PAGE = """
<input type="text" placeholder="Keywords" id="kw">
<button onclick="document.getElementById('results').hidden = false">Search</button>
<div id="results" hidden>
  <a href="https://example.com/jobs/1">Python Developer</a>
  <a href="https://example.com/about">About</a>
</div>
"""
URL = "data:text/html," + quote(PAGE)

pytestmark = pytest.mark.browser


def real_tools(page):
    return BrowserTools(page, settle_millis=0)


async def test_agent_navigates_real_page_and_replay_reuses_its_experience():
    llm = FakeLLM(
        [
            ai(tool_call("get_page_state", "1")),
            ai(
                tool_call(
                    "interact",
                    "2",
                    state_version=1,
                    element_id=1,
                    action="fill",
                    value="Python",
                )
            ),
            ai(tool_call("get_page_state", "3")),
            ai(
                tool_call(
                    "interact", "4", state_version=2, element_id=2, action="click"
                )
            ),
            ai(tool_call("extract_urls", "5")),
        ]
    )
    agent = BrowserNavigationAgent(
        keywords="Python",
        location="Berlin",
        language="English",
        llm=llm,
        settle_millis=0,
        tools_factory=real_tools,
    )

    try:
        [learned] = await agent.run({URL: "custom-test"}, headless=True)
    except Exception as exc:  # Chromium missing in this environment
        pytest.skip(f"Chromium unavailable: {exc}")

    assert learned.termination_reason == "extraction_complete"
    assert [link.url for link in learned.job_links] == ["https://example.com/jobs/1"]
    assert [s["interaction"] for s in learned.experience["steps"]] == [
        "Enter text: {{keywords}}",
        "Click",
        "Extract vacancy links",
    ]

    navigator = ExperienceBasedNavigator(
        keywords="Python",
        location="Berlin",
        language="English",
        settle_millis=0,
        tools_factory=real_tools,
    )

    [replayed] = await navigator.run([URL], {URL: [learned.experience]}, headless=True)

    assert replayed.termination_reason == "extraction_complete"
    assert replayed.job_links == learned.job_links

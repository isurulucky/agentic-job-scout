import argparse

import pytest

from job_scout import cli
from job_scout.navigation.nav_result import build_result
from job_scout.navigation.tools import JobLink

URL = "https://example.com/careers"
GOOD = JobLink(url="https://example.com/jobs/1", text="Engineer")
NOISE = JobLink(url="https://example.com/about", text="About")


def make_args(urls=URL):
    return argparse.Namespace(
        urls=urls,
        keywords="python",
        location="Berlin",
        language="English",
        headless=True,
    )


def success(url, links, steps=None):
    return build_result(
        url,
        "extraction_complete",
        steps=steps or [{"element": "x", "success": True}],
        links=links,
        page_states=[{"step_index": 0, "page_state": {}}],
    )


class FakeExperienceStore:
    def __init__(self, records=None):
        self.records = records or {}
        self.calls: list[str] = []
        self.deleted: list[list[str]] = []
        self.stored: list[dict] = []

    def retrieve(self, framework, limit):
        self.calls.append(framework)
        return self.records.get(framework, [])

    def delete_by_target_urls(self, urls):
        self.deleted.append(list(urls))
        return len(urls)

    def store(self, framework, result_count, experiences):
        self.stored.append({"framework": framework, "experiences": experiences})
        self.calls.append("store")
        return "exp-1"

    def store_page_states(self, experience_uuid, page_states):
        self.calls.append("store_page_states")
        return [{**state, "uuid": "ps-1"} for state in page_states]


class FakeVectorStore:
    def __init__(self):
        self.added: list[dict] = []

    def add(self, experience_uuid, framework, page_states):
        self.added.append({"experience_uuid": experience_uuid, "states": page_states})


class FakeNavigator:
    def __init__(self, results):
        self.results = results
        self.calls: list[dict] = []

    async def run(self, target_urls, experiences, headless):
        self.calls.append({"urls": target_urls, "experiences": experiences})
        return self.results


class FakeAgent:
    instances: list["FakeAgent"] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.run_calls: list[dict] = []
        self.results: list = FakeAgent.next_results
        FakeAgent.instances.append(self)

    next_results: list = []

    async def run(self, target_url_to_framework, headless):
        self.run_calls.append(target_url_to_framework)
        return self.results


class FakeFilter:
    received: list[JobLink] = []

    def __init__(self, **kwargs):
        pass

    async def run(self, links):
        FakeFilter.received = links
        return links


@pytest.fixture(autouse=True)
def fake_agents(monkeypatch):
    FakeAgent.instances = []
    FakeAgent.next_results = []
    FakeFilter.received = []
    monkeypatch.setattr(cli, "BrowserNavigationAgent", FakeAgent)
    monkeypatch.setattr(cli, "VacancyFilterAgent", FakeFilter)


def test_parse_urls_rejects_empty_input():
    with pytest.raises(SystemExit):
        cli._parse_urls(" , ")

    assert cli._parse_urls("https://a.com, https://b.com ,") == [
        "https://a.com",
        "https://b.com",
    ]


async def test_agent_only_pipeline_without_any_learning_components():
    FakeAgent.next_results = [success(URL, [GOOD, NOISE])]

    job_links = await cli.run_pipeline([URL], make_args(), llm=object())

    [agent] = FakeAgent.instances
    assert agent.kwargs["nav_vector_store"] is None
    assert agent.kwargs["nav_experience_store"] is None
    assert agent.run_calls == [{URL: "custom-example.com"}]
    # URL pattern filtering happens before the vacancy filter agent.
    assert FakeFilter.received == [GOOD]
    assert job_links == [GOOD]


async def test_replayed_urls_skip_the_agent_and_agent_results_are_persisted():
    other = "https://other.example.org/jobs"
    records = {"custom-example.com": [{"experiences": {"steps": []}}]}
    experience_store = FakeExperienceStore(records)
    vec_store = FakeVectorStore()
    navigator = FakeNavigator([success(URL, [GOOD])])
    FakeAgent.next_results = [
        success(other, [JobLink(url="https://other.example.org/jobs/2", text="Dev")])
    ]

    job_links = await cli.run_pipeline(
        [URL, other],
        make_args(),
        llm=object(),
        nav_experience_store=experience_store,
        nav_vec_store=vec_store,
        exp_based_navigator=navigator,
    )

    assert navigator.calls[0]["urls"] == [URL]
    assert FakeAgent.instances[0].run_calls == [{other: "custom-example.org"}]
    assert experience_store.deleted == []
    # Only agent discovered experiences are stored, with their page states.
    assert [s["framework"] for s in experience_store.stored] == ["custom-example.org"]
    assert experience_store.calls[-2:] == ["store", "store_page_states"]
    assert vec_store.added[0]["experience_uuid"] == "exp-1"
    assert vec_store.added[0]["states"][0]["uuid"] == "ps-1"
    assert {link.url for link in job_links} == {
        "https://example.com/jobs/1",
        "https://other.example.org/jobs/2",
    }


async def test_failed_replay_deletes_experience_and_falls_through_to_agent():
    records = {"custom-example.com": [{"experiences": {"steps": []}}]}
    experience_store = FakeExperienceStore(records)
    failed = build_result(URL, "element_not_found", error="gone")
    navigator = FakeNavigator([failed])
    FakeAgent.next_results = [success(URL, [GOOD])]

    job_links = await cli.run_pipeline(
        [URL],
        make_args(),
        llm=object(),
        nav_experience_store=experience_store,
        nav_vec_store=FakeVectorStore(),
        exp_based_navigator=navigator,
    )

    assert experience_store.deleted == [[URL]]
    assert FakeAgent.instances[0].run_calls == [{URL: "custom-example.com"}]
    assert job_links == [GOOD]


async def test_replay_with_zero_results_counts_as_failure():
    records = {"custom-example.com": [{"experiences": {"steps": []}}]}
    experience_store = FakeExperienceStore(records)
    navigator = FakeNavigator([success(URL, [])])

    await cli.run_pipeline(
        [URL],
        make_args(),
        llm=object(),
        nav_experience_store=experience_store,
        exp_based_navigator=navigator,
    )

    assert experience_store.deleted == [[URL]]


async def test_agent_is_not_started_when_every_url_was_replayed():
    records = {"custom-example.com": [{"experiences": {"steps": []}}]}
    navigator = FakeNavigator([success(URL, [GOOD])])

    job_links = await cli.run_pipeline(
        [URL],
        make_args(),
        llm=object(),
        nav_experience_store=FakeExperienceStore(records),
        exp_based_navigator=navigator,
    )

    assert job_links == [GOOD]
    assert [agent.run_calls for agent in FakeAgent.instances] == [[]]


async def test_store_without_navigator_still_persists_but_does_not_replay():
    experience_store = FakeExperienceStore()
    FakeAgent.next_results = [success(URL, [GOOD])]

    await cli.run_pipeline(
        [URL], make_args(), llm=object(), nav_experience_store=experience_store
    )

    assert experience_store.calls == ["store", "store_page_states"]

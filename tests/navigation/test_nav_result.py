import pytest

from job_scout.navigation.nav_result import (
    build_result,
    normalize_job_links,
    normalize_value,
)
from job_scout.navigation.tools import JobLink

LINK = JobLink(url="https://example.com/jobs/1", text="Engineer")


def test_build_result_defaults():
    result = build_result("https://example.com", "no_experience")

    assert result.termination_reason == "no_experience"
    assert result.result_count == 0
    assert result.iteration_count == -1
    assert result.experience == {
        "target_url": "https://example.com",
        "steps": [],
        "termination_reason": "no_experience",
        "result_count": 0,
    }


def test_build_result_with_links_error_and_page_states():
    result = build_result(
        "https://example.com",
        "site_error",
        steps=[{"element": "x"}],
        links=[LINK],
        error="boom",
        page_states=[{"step_index": 0}],
        iteration_count=3,
    )

    assert result.job_links == [LINK]
    assert result.result_count == 1
    assert result.iteration_count == 3
    assert result.page_states == [{"step_index": 0}]
    assert result.experience["error"] == "boom"
    assert result.experience["result_count"] == 1
    assert result.experience["steps"] == [{"element": "x"}]


def test_normalize_job_links_accepts_models_and_dicts():
    links = normalize_job_links([LINK, {"url": "https://a.com/jobs", "text": "A"}])

    assert [link.url for link in links] == [LINK.url, "https://a.com/jobs"]


def test_normalize_job_links_rejects_non_lists():
    with pytest.raises(TypeError):
        normalize_job_links("not a list")


def test_normalize_value():
    assert normalize_value("  Python   DEVELOPER ") == "python developer"

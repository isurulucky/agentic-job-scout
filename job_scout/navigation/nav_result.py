from pydantic import BaseModel, Field

from job_scout.navigation.tools import JobLink


class WebsiteNavigationResult(BaseModel):
    url: str
    job_links: list[JobLink] = Field(default_factory=list)
    experience: dict = Field(default_factory=dict)
    page_states: list[dict] = Field(default_factory=list)
    result_count: int = 0
    iteration_count: int = -1
    termination_reason: str = "unknown"


def build_result(
    url: str,
    termination_reason: str,
    steps: list[dict] | None = None,
    links: list[JobLink] | None = None,
    *,
    error: str | None = None,
    page_states: list[dict] | None = None,
    iteration_count: int = -1,
) -> WebsiteNavigationResult:
    """Build a navigation result together with its storable experience dict."""
    links = list(links or [])
    experience: dict = {
        "target_url": url,
        "steps": steps if steps is not None else [],
        "termination_reason": termination_reason,
        "result_count": len(links),
    }

    if error is not None:
        experience["error"] = error

    return WebsiteNavigationResult(
        url=url,
        job_links=links,
        result_count=len(links),
        termination_reason=termination_reason,
        iteration_count=iteration_count,
        experience=experience,
        page_states=page_states if page_states is not None else [],
    )


def normalize_job_links(result: object) -> list[JobLink]:
    """Validate and normalize a list of job vacancy links."""
    if not isinstance(result, list):
        raise TypeError(
            f"Expected a list of JobLink objects, got {type(result).__name__}"
        )

    return [
        item if isinstance(item, JobLink) else JobLink.model_validate(item)
        for item in result
    ]


def normalize_value(text: str) -> str:
    return " ".join(str(text).casefold().split())

import argparse
import asyncio

from langchain.chat_models import BaseChatModel

from job_scout.agents.browser_nav_agent import BrowserNavigationAgent
from job_scout.agents.vacancy_filter_agent import VacancyFilterAgent
from job_scout.model_factory import create_llm
from job_scout.navigation.experience_based_nav import ExperienceBasedNavigator
from job_scout.navigation.nav_result import WebsiteNavigationResult
from job_scout.navigation.tools import JobLink
from job_scout.storage.nav_experience_store import NavExperienceStore
from job_scout.storage.nav_status_vec_store import NavigationStatusVectorStore
from job_scout.url_finder import find_candidate_urls, identify_framework


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Find matching job vacancies across careers websites."
    )

    parser.add_argument(
        "--urls",
        required=True,
        help="Comma-separated vacancy site URLs.",
    )
    parser.add_argument(
        "--keywords",
        required=True,
        help="Job search keywords.",
    )
    parser.add_argument(
        "--location",
        required=True,
        help="Target job location.",
    )
    parser.add_argument(
        "--language",
        required=True,
        help="Required vacancy language.",
    )
    parser.add_argument(
        "--model",
        default="gpt-5.4-mini",
        help="LLM model (default: gpt-5.4-mini).",
    )
    parser.add_argument(
        "--provider",
        default="openai",
        help="LLM provider (default: openai).",
    )
    parser.add_argument(
        "--headless",
        default=False,
        type=bool,
        help="Run Playwright in headless mode/not.",
    )

    return parser.parse_args()


def _is_successful(result: WebsiteNavigationResult) -> bool:
    return (
        result.termination_reason == "extraction_complete" and result.result_count > 0
    )


def _retrieve_experiences(
    target_urls: list[str],
    nav_experience_store: NavExperienceStore,
) -> tuple[dict[str, list[dict]], list[str], list[str]]:
    """Split URLs by whether previous navigation experiences exist for them."""

    experiences: dict[str, list[dict]] = {}
    target_urls_with_exp = []
    target_urls_without_exp = []

    for target_url in target_urls:
        framework = identify_framework(target_url)

        previous_records = nav_experience_store.retrieve(
            framework=framework,
            limit=10,
        )

        if previous_records:
            experiences[target_url] = [
                record["experiences"] for record in previous_records
            ]
            target_urls_with_exp.append(target_url)
        else:
            target_urls_without_exp.append(target_url)

        print(
            f"\n[*] Retrieved {len(experiences.get(target_url, []))} "
            f"experiences for {target_url} ({framework})."
        )

    return experiences, target_urls_with_exp, target_urls_without_exp


async def _replay_experiences(
    target_urls: list[str],
    nav_experience_store: NavExperienceStore | None,
    exp_based_navigator: ExperienceBasedNavigator | None,
    headless: bool,
) -> tuple[list[WebsiteNavigationResult], list[str]]:
    """Replay stored experiences.

    Returns the successful results and the URLs that still need the agent
    (those without experience and those whose replay failed). Without a store
    or navigator every URL needs the agent.
    """

    if nav_experience_store is None or exp_based_navigator is None:
        return [], list(target_urls)

    experiences, urls_with_exp, urls_without_exp = _retrieve_experiences(
        target_urls, nav_experience_store
    )

    nav_results = []

    if urls_with_exp:
        nav_results = await exp_based_navigator.run(
            target_urls=urls_with_exp,
            experiences=experiences,
            headless=headless,
        )

    failed_urls = [result.url for result in nav_results if not _is_successful(result)]

    if failed_urls:
        deleted_count = nav_experience_store.delete_by_target_urls(failed_urls)

        print(
            f"\n[*] Deleted {deleted_count} failed navigation experiences "
            f"for {len(failed_urls)} URLs."
        )

    successful_results = [result for result in nav_results if _is_successful(result)]

    return successful_results, urls_without_exp + failed_urls


def _persist_experiences(
    results: list[WebsiteNavigationResult],
    nav_experience_store: NavExperienceStore | None,
    nav_vec_store: NavigationStatusVectorStore | None,
) -> None:
    """Store experiences (and their page states) discovered by the agent."""

    if nav_experience_store is None:
        return

    for result in results:
        if not result.experience:
            continue

        framework = identify_framework(result.url)

        experience_id = nav_experience_store.store(
            framework=framework,
            result_count=result.result_count,
            experiences=result.experience,
        )

        stored_states = nav_experience_store.store_page_states(
            experience_uuid=experience_id,
            page_states=result.page_states,
        )

        if nav_vec_store is not None:
            nav_vec_store.add(
                experience_uuid=experience_id,
                framework=framework,
                page_states=stored_states,
            )

        print(f"\n[*] Stored navigation experience for {result.url} ({framework}).")


def _parse_urls(urls: str) -> list[str]:
    target_urls = [url.strip() for url in urls.split(",") if url.strip()]

    if not target_urls:
        raise SystemExit("Error: provide at least one vacancy site URL.")

    return target_urls


async def run_pipeline(
    target_urls: list[str],
    args: argparse.Namespace,
    llm: BaseChatModel,
    nav_experience_store: NavExperienceStore | None = None,
    nav_vec_store: NavigationStatusVectorStore | None = None,
    exp_based_navigator: ExperienceBasedNavigator | None = None,
) -> list[JobLink]:
    """Find matching vacancies for the given arguments.

    The experience store, vector store and experience-based navigator are
    optional. Without them every URL is navigated by the agent and nothing is
    learned or replayed.
    """

    # Attempt deterministic navigation for websites with experiences.
    successful_nav_results, urls_for_agent = await _replay_experiences(
        target_urls, nav_experience_store, exp_based_navigator, args.headless
    )

    # Use the LLM navigator for new websites and failed replays.
    browser_nav_agent = BrowserNavigationAgent(
        keywords=args.keywords,
        location=args.location,
        language=args.language,
        llm=llm,
        nav_vector_store=nav_vec_store,
        nav_experience_store=nav_experience_store,
    )

    target_url_to_framework = {url: identify_framework(url) for url in urls_for_agent}

    successful_agentic_results = []

    if target_url_to_framework:
        agentic_nav_results = await browser_nav_agent.run(
            target_url_to_framework=target_url_to_framework,
            headless=args.headless,
        )
        successful_agentic_results = [
            result for result in agentic_nav_results if _is_successful(result)
        ]

    # Store successful experiences discovered by the agent.
    _persist_experiences(
        successful_agentic_results, nav_experience_store, nav_vec_store
    )

    # Collect vacancy links.
    links: list[JobLink] = []

    for result in successful_agentic_results + successful_nav_results:
        links.extend(result.job_links)

    # Filter candidates deterministically using URL patterns and ATS domains.
    candidate_links = find_candidate_urls(
        [{"url": link.url, "text": link.text} for link in links]
    )

    filtered_links = [
        JobLink(url=link["url"], text=link["text"]) for link in candidate_links
    ]

    print(
        f"\n[*] {len(links)} links discovered; "
        f"{len(filtered_links)} candidates remain after URL filtering."
    )

    # Identify semantically matching vacancies.
    filtering_agent = VacancyFilterAgent(
        llm=llm,
        keywords=args.keywords,
        location=args.location,
        language=args.language,
    )

    return await filtering_agent.run(filtered_links)


async def main() -> None:
    args = parse_args()
    target_urls = _parse_urls(args.urls)

    llm = create_llm(args.provider, args.model)

    # Learning components. Any of these can be removed (set to None) and the
    # pipeline still runs with just the agents.
    nav_experience_store = NavExperienceStore()
    nav_vec_store = NavigationStatusVectorStore()
    exp_based_navigator = ExperienceBasedNavigator(
        keywords=args.keywords,
        location=args.location,
        language=args.language,
    )

    job_links = await run_pipeline(
        target_urls,
        args,
        llm,
        nav_experience_store=nav_experience_store,
        nav_vec_store=nav_vec_store,
        exp_based_navigator=exp_based_navigator,
    )

    if job_links:
        print(f"\n[*] Found {len(job_links)} matching vacancies:")
        for job_link in job_links:
            print(job_link.url)


if __name__ == "__main__":
    asyncio.run(main())

import pytest

from job_scout.navigation.tools import BrowserTools, JobLink

BASIC_HTML = """
<button id="go" onclick="document.title='clicked'">Search</button>
<a href="https://example.com/jobs/1">Job one</a>
<select id="sel">
  <option>Anywhere</option>
  <option value="eu">Europe</option>
</select>
<input type="checkbox" id="remote"><label for="remote">Remote only</label>
<input type="text" placeholder="Keywords">
<input type="text" placeholder="Subscribe to newsletter">
<div style="display:none"><button>Hidden button</button></div>
<div role="tab">Tab one</div>
"""


def by_name(state, name):
    return next(e for e in state["elements"] if e["name"] == name)


# --- no browser needed -------------------------------------------------------


async def test_interact_rejects_stale_state_before_touching_page():
    tools = BrowserTools(page=None)

    result = await tools.interact(state_version=1, element_id=1, action="click")

    assert result["success"] is False
    assert result["error"] == "STALE_STATE"
    assert result["next_step"] == "get_page_state"


# --- real browser ------------------------------------------------------------


@pytest.mark.browser
async def test_get_page_state_lists_visible_elements_with_types(page):
    await page.set_content(BASIC_HTML)
    tools = BrowserTools(page)

    state = await tools.get_page_state()

    assert state["state_version"] == 1
    types = {e["name"]: e["type"] for e in state["elements"]}
    assert types["Search"] == "button"
    assert types["Job one"] == "link"
    assert types["Remote only"] == "checkbox"
    assert types["Keywords"] == "text_input"
    assert types["Tab one"] == "clickable"
    assert "Hidden button" not in types
    assert "Subscribe to newsletter" not in types

    dropdown = next(e for e in state["elements"] if e["type"] == "dropdown")
    assert [o["name"] for o in dropdown["options"]] == ["Anywhere", "Europe"]
    assert by_name(state, "Job one")["href"] == "https://example.com/jobs/1"

    ids = [e["element_id"] for e in state["elements"]]
    assert ids == list(range(1, len(ids) + 1))


@pytest.mark.browser
async def test_state_version_increments(page):
    await page.set_content(BASIC_HTML)
    tools = BrowserTools(page)

    await tools.get_page_state()
    state = await tools.get_page_state()

    assert state["state_version"] == 2


@pytest.mark.browser
async def test_get_page_state_includes_shadow_dom_and_iframes(page):
    await page.set_content(
        """
        <div id="host"></div>
        <iframe srcdoc="<button>In frame</button>"></iframe>
        <script>
          const root = document.getElementById('host').attachShadow({mode: 'open'});
          root.innerHTML = '<button>In shadow</button>';
        </script>
        """
    )
    await page.wait_for_timeout(300)
    tools = BrowserTools(page)

    state = await tools.get_page_state()

    assert by_name(state, "In shadow")["type"] == "button"
    framed = by_name(state, "In frame")
    assert framed["frame"] == "about:srcdoc"
    ids = [e["element_id"] for e in state["elements"]]
    assert len(ids) == len(set(ids))


@pytest.mark.browser
async def test_interact_click_fill_check_select(page):
    await page.set_content(BASIC_HTML)
    tools = BrowserTools(page, settle_millis=0)

    async def act(name, action, value=""):
        state = await tools.get_page_state()
        element = by_name(state, name)
        return await tools.interact(
            state["state_version"], element["element_id"], action, value
        )

    assert (await act("Search", "click"))["success"] is True
    assert await page.title() == "clicked"

    assert (await act("Keywords", "fill", "python"))["success"] is True
    assert await page.input_value("input[placeholder=Keywords]") == "python"

    assert (await act("Remote only", "check"))["success"] is True
    assert await page.is_checked("#remote")

    state = await tools.get_page_state()
    dropdown = next(e for e in state["elements"] if e["type"] == "dropdown")
    result = await tools.interact(
        state["state_version"], dropdown["element_id"], "select", "Europe"
    )
    assert result["success"] is True
    assert await page.input_value("#sel") == "eu"

    # Selecting by option value also works.
    await page.select_option("#sel", label="Anywhere")
    state = await tools.get_page_state()
    dropdown = next(e for e in state["elements"] if e["type"] == "dropdown")
    result = await tools.interact(
        state["state_version"], dropdown["element_id"], "select", "eu"
    )
    assert result["success"] is True
    assert await page.input_value("#sel") == "eu"


@pytest.mark.browser
async def test_interact_reports_navigation_when_url_changes(page):
    await page.set_content("<button onclick=\"location.hash='#next'\">Next</button>")
    tools = BrowserTools(page)

    state = await tools.get_page_state()
    result = await tools.interact(
        state["state_version"], state["elements"][0]["element_id"], "click"
    )

    assert result["success"] is True
    assert result["navigation"]["to"].endswith("#next")


@pytest.mark.browser
async def test_interact_invalidates_state_after_success(page):
    await page.set_content(BASIC_HTML)
    tools = BrowserTools(page)

    state = await tools.get_page_state()
    element_id = by_name(state, "Search")["element_id"]
    await tools.interact(state["state_version"], element_id, "click")

    again = await tools.interact(state["state_version"], element_id, "click")

    assert again["error"] == "STALE_STATE"


@pytest.mark.browser
async def test_interact_error_codes(page):
    await page.set_content(BASIC_HTML)
    tools = BrowserTools(page)

    state = await tools.get_page_state()
    version = state["state_version"]
    button = by_name(state, "Search")["element_id"]

    missing = await tools.interact(version, 999, "click")
    assert missing["error"] == "ELEMENT_NOT_FOUND"

    invalid = await tools.interact(version, button, "hover")
    assert invalid["error"] == "INVALID_ACTION"
    # A rejected action must not invalidate the state.
    assert (await tools.interact(version, button, "click"))["success"] is True

    state = await tools.get_page_state()
    not_select = await tools.interact(
        state["state_version"], by_name(state, "Search")["element_id"], "select", "x"
    )
    assert not_select["error"] == "NOT_NATIVE_SELECT"


@pytest.mark.browser
async def test_interact_failure_invalidates_state(page):
    await page.set_content(BASIC_HTML)
    tools = BrowserTools(page)

    state = await tools.get_page_state()
    version = state["state_version"]
    # Filling a button fails inside Playwright.
    result = await tools.interact(
        version, by_name(state, "Search")["element_id"], "fill", "x"
    )

    assert result["error"] == "INTERACTION_FAILED"
    assert tools.state_valid is False


@pytest.mark.browser
async def test_interact_handles_hidden_checkbox_driven_by_label(page):
    await page.set_content(
        """
        <input type="checkbox" id="c" style="opacity:0;width:20px;height:20px">
        <label for="c">Fancy toggle</label>
        """
    )
    tools = BrowserTools(page)

    state = await tools.get_page_state()
    toggle = by_name(state, "Fancy toggle")
    result = await tools.interact(state["state_version"], toggle["element_id"], "check")

    assert result["success"] is True
    assert await page.is_checked("#c")


@pytest.mark.browser
async def test_get_page_state_failure_does_not_leave_state_valid(page, monkeypatch):
    await page.set_content(BASIC_HTML)
    tools = BrowserTools(page)

    async def boom(*args, **kwargs):
        raise RuntimeError("evaluate failed")

    monkeypatch.setattr(page.main_frame, "evaluate", boom)

    with pytest.raises(RuntimeError):
        await tools.get_page_state()

    assert tools.state_valid is False


@pytest.mark.browser
async def test_extract_urls_dedupes_and_filters(page):
    await page.set_content(
        """
        <a href="https://example.com/jobs/1">Engineer</a>
        <a href="https://example.com/jobs/1">Engineer duplicate</a>
        <a href="https://example.com/about">About us</a>
        <a href="https://example.com/jobs/2"></a>
        <a href="mailto:hr@example.com/jobs">Mail</a>
        <a href="https://boards.greenhouse.io/acme/42">ATS role</a>
        <div id="host"></div>
        <script>
          const root = document.getElementById('host').attachShadow({mode: 'open'});
          root.innerHTML = '<a href="https://example.com/careers/9">Shadow job</a>';
        </script>
        """
    )
    tools = BrowserTools(page, settle_millis=0)

    links = await tools.extract_urls()

    assert all(isinstance(link, JobLink) for link in links)
    assert {(link.url, link.text) for link in links} == {
        ("https://example.com/jobs/1", "Engineer"),
        ("https://boards.greenhouse.io/acme/42", "ATS role"),
        ("https://example.com/careers/9", "Shadow job"),
    }

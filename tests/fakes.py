"""Fakes shared by the navigation and agent tests (no network, no models)."""

from collections.abc import Callable, Iterator

from langchain_core.messages import AIMessage

from job_scout.navigation.tools import JobLink


def element(element_id, name, type_="button", **extra):
    return {"element_id": element_id, "type": type_, "name": name, **extra}


class FakePage:
    url = "about:blank"

    def __init__(self, goto_error: Exception | None = None):
        self.goto_error = goto_error
        self.goto_calls: list[str] = []
        self.load_state_error: Exception | None = None

    async def goto(self, url, **kwargs):
        self.goto_calls.append(url)
        if self.goto_error:
            raise self.goto_error

    async def wait_for_timeout(self, millis):
        pass

    async def wait_for_load_state(self, state, timeout=None):
        if self.load_state_error:
            raise self.load_state_error


class FakeContext:
    def __init__(self, page: FakePage, close_error: Exception | None = None):
        self.page = page
        self.close_error = close_error
        self.closed = False

    async def new_page(self):
        return self.page

    async def close(self):
        self.closed = True
        if self.close_error:
            raise self.close_error


class FakeBrowser:
    def __init__(
        self,
        goto_error: Exception | None = None,
        close_error: Exception | None = None,
    ):
        self.goto_error = goto_error
        self.close_error = close_error
        self.contexts: list[FakeContext] = []
        self.closed = False
        self.version = "1.0.0.0"

    async def new_context(self, **kwargs):
        context = FakeContext(FakePage(self.goto_error), self.close_error)
        self.contexts.append(context)
        return context

    async def close(self):
        self.closed = True


class FakeTools:
    """Scripted stand-in for BrowserTools.

    `states` is a list of element lists; each get_page_state() call returns the
    next one (the last one repeats). `interact_results` entries are dicts
    (returned) or exceptions (raised); an exhausted script succeeds.
    """

    def __init__(
        self,
        states: list[list[dict]] | None = None,
        interact_results: list | None = None,
        links: list[JobLink] | None = None,
        extract_error: Exception | None = None,
        state_error: Exception | None = None,
    ):
        self.states = states or [[]]
        self.interact_results = list(interact_results or [])
        self.links = links if links is not None else []
        self.extract_error = extract_error
        self.state_error = state_error
        self.state_calls = 0
        self.interact_calls: list[dict] = []
        self.extract_calls = 0

    async def get_page_state(self) -> dict:
        """Return the current page state."""
        if self.state_error:
            raise self.state_error
        elements = self.states[min(self.state_calls, len(self.states) - 1)]
        self.state_calls += 1
        return {
            "state_version": self.state_calls,
            "url": "https://example.com/careers",
            "title": "Careers",
            "elements": elements,
        }

    async def interact(
        self, state_version: int, element_id: int, action: str, value: str = ""
    ) -> dict:
        """Interact with an element."""
        self.interact_calls.append(
            {
                "state_version": state_version,
                "element_id": element_id,
                "action": action,
                "value": value,
            }
        )
        outcome = self.interact_results.pop(0) if self.interact_results else {}
        if isinstance(outcome, Exception):
            raise outcome
        return {"success": True, **outcome}

    async def extract_urls(self) -> list[JobLink]:
        """Extract vacancy links."""
        self.extract_calls += 1
        if self.extract_error:
            raise self.extract_error
        return self.links


def tools_factory_for(*tools: FakeTools) -> Callable:
    """A tools_factory handing out the given fakes in order (last one repeats)."""
    iterator: Iterator[FakeTools] = iter(tools)
    last = {"tools": tools[-1]}

    def factory(page):
        try:
            last["tools"] = next(iterator)
        except StopIteration:
            pass
        return last["tools"]

    return factory


class FakeLLM:
    """Chat model stand-in returning scripted AIMessages (or raising)."""

    def __init__(self, script: list):
        self.script = list(script)
        self.received: list[list] = []
        self.bound_tools: list = []

    def bind_tools(self, tools):
        self.bound_tools = tools
        return self

    async def ainvoke(self, messages):
        self.received.append(list(messages))
        outcome = self.script.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def tool_call(name: str, call_id: str, **args) -> dict:
    return {"name": name, "id": call_id, "args": args, "type": "tool_call"}


def ai(*calls: dict, content: str = "") -> AIMessage:
    return AIMessage(content=content, tool_calls=list(calls))

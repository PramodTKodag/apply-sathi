import asyncio
import logging
import re
import traceback
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlparse

import pytest
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Locator, Page, Route, async_playwright

from apply_sathi.portals.base import (
    ApplyStartOutcome,
    ApplyType,
    BlockKind,
    JobCard,
    OffSiteNavigation,
    PageLayoutChanged,
    PortalBlocked,
    Question,
    QuestionChanged,
    QuestionKind,
    SaveCovered,
    TakenOverInBrowser,
    UnsupportedQuestion,
    encode_choices,
)
from apply_sathi.portals.naukri import NaukriPortal

FIXTURES = Path(__file__).parent / "fixtures" / "naukri"
BASE = "https://www.naukri.com"
SAVE_APPLY_PATH = "/myapply/saveApply"


async def no_sleep(_seconds: float) -> None:
    return None


@pytest.fixture
async def page() -> AsyncIterator[Page]:
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch()
        context = await browser.new_context()
        yield await context.new_page()
        await browser.close()


async def serve(page: Page, routes: dict[str, str]) -> None:
    """Serve fixtures by path; a "<path>?<query>" key wins over the bare path."""

    async def handler(route: Route) -> None:
        url = urlparse(route.request.url)
        name = (routes.get(f"{url.path}?{url.query}") if url.query else None) or routes.get(
            url.path
        )
        if name is None:
            await route.fulfill(status=404, body="not found")
            return
        body = (FIXTURES / name).read_text()
        content_type = "application/json" if name.endswith(".json") else "text/html"
        await route.fulfill(status=200, content_type=content_type, body=body)

    await page.route("**/*", handler)


# The results data each search fixture page loads, keyed as the page requests it.
SEARCH_DATA_ROUTES = {
    "/jobapi/v3/search?pageNo=1": "search_data_page_1.json",
    "/jobapi/v3/search?pageNo=2": "search_data_page_2.json",
    "/jobapi/v3/search?pageNo=empty": "search_data_empty.json",
    "/jobapi/v3/search?pageNo=toptier": "search_data_toptier.json",
    "/jobapi/v3/search/suggest": "search_data_lookalike.json",
}


def portal() -> NaukriPortal:
    return NaukriPortal(sleep=no_sleep, wait_timeout_ms=1_000)


def card(path: str) -> JobCard:
    return JobCard(
        portal_job_id="081225000101",
        url=f"{BASE}{path}",
        title="Senior Backend Engineer",
        company="Acme Corp",
        location="Hyderabad",
        experience_text="5-10 Yrs",
        salary_text="",
    )


async def test_search_reads_pages_and_drops_foreign_links(page: Page) -> None:
    await serve(
        page,
        {
            "/python-jobs-in-hyderabad": "search_page_1.html",
            "/python-jobs-in-hyderabad-2": "search_page_2.html",
            "/python-jobs-in-hyderabad-3": "search_no_results.html",
        }
        | SEARCH_DATA_ROUTES,
    )
    cards = await portal().search(page, f"{BASE}/python-jobs-in-hyderabad", max_pages=3)
    assert [c.portal_job_id for c in cards] == ["081225000101", "081225000102", "081225000104"]
    first, second = cards[0], cards[1]
    assert (first.title, first.company, first.experience_text) == (
        "Senior Backend Engineer",
        "Acme Corp",
        "5-10 Yrs",
    )
    assert first.salary_text == "20-30 Lacs P.A."
    assert first.location == "Hyderabad"
    assert second.url.startswith(f"{BASE}/job-listings-lead-python-developer")


async def test_search_reads_toptier_results_from_the_search_data(page: Page) -> None:
    await serve(page, {"/python-jobs-in-pune": "toptier_search.html"} | SEARCH_DATA_ROUTES)
    cards = await portal().search(page, f"{BASE}/python-jobs-in-pune", max_pages=1)
    assert cards == [
        JobCard(
            portal_job_id="171226000201",
            url=f"{BASE}/job-listings-principal-engineer-umbrella-labs-pune-10-to-15-years-171226000201",
            title="Principal Engineer",
            company="Umbrella Labs",
            location="Pune",
            experience_text="10-15 Yrs",
            salary_text="22.5-37.5 Lacs PA",
        ),
        JobCard(
            portal_job_id="171226000202",
            url=f"{BASE}/job-listings-platform-architect-hooli-mumbai-12-to-16-years-171226000202",
            title="Platform Architect",
            company="Hooli",
            location="Mumbai",
            experience_text="12-16 Yrs",
            salary_text="",
        ),
    ]


async def test_search_ignores_a_lookalike_api_response(page: Page) -> None:
    await serve(page, {"/python-jobs": "search_with_lookalike.html"} | SEARCH_DATA_ROUTES)
    cards = await portal().search(page, f"{BASE}/python-jobs", max_pages=1)
    assert [c.portal_job_id for c in cards] == ["081225000101", "081225000102"]


async def test_a_later_page_without_search_data_ends_paging(
    page: Page, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger="apply_sathi.portals.naukri")
    await serve(
        page,
        {"/python-jobs": "search_page_1.html", "/python-jobs-2": "search_empty.html"}
        | SEARCH_DATA_ROUTES,
    )
    cards = await portal().search(page, f"{BASE}/python-jobs", max_pages=2)
    assert [c.portal_job_id for c in cards] == ["081225000101", "081225000102"]
    assert any(
        "search data: none on page 2; paging ends" in record.getMessage()
        for record in caplog.records
    )


async def test_a_first_page_without_search_data_is_a_layout_change(page: Page) -> None:
    await serve(page, {"/python-jobs": "search_empty.html"} | SEARCH_DATA_ROUTES)
    with pytest.raises(PageLayoutChanged, match="search data not found on"):
        await portal().search(page, f"{BASE}/python-jobs", max_pages=2)


async def answer_search_data_with(page: Page, status: int, body: str) -> None:
    """Replace the search data route; Playwright runs the newest matching route first."""

    async def handler(route: Route) -> None:
        await route.fulfill(status=status, content_type="application/json", body=body)

    await page.route(re.compile(r"/jobapi/v3/search\?"), handler)


@pytest.mark.parametrize(
    ("status", "body", "message"),
    [
        (500, "{}", "search data request failed with status 500"),
        (200, "<html>not json</html>", "search data is not readable JSON"),
        (200, '{"jobs": []}', "search data has no job list"),
    ],
)
async def test_unusable_search_data_is_a_layout_change(
    page: Page, status: int, body: str, message: str
) -> None:
    await serve(page, {"/python-jobs": "search_page_1.html"} | SEARCH_DATA_ROUTES)
    await answer_search_data_with(page, status, body)
    with pytest.raises(PageLayoutChanged, match=message):
        await portal().search(page, f"{BASE}/python-jobs", max_pages=1)


async def test_get_job_reads_description_and_apply_type(page: Page) -> None:
    await serve(
        page,
        {
            "/easy": "job_easy.html",
            "/external": "job_external.html",
            "/applied": "job_already_applied.html",
        },
    )
    naukri = portal()
    easy = await naukri.get_job(page, card("/easy"))
    assert easy.apply_type is ApplyType.EASY
    assert "payment APIs" in easy.description
    assert easy.employment_text == "Full Time, Permanent"
    assert (await naukri.get_job(page, card("/external"))).apply_type is ApplyType.EXTERNAL
    assert (await naukri.get_job(page, card("/applied"))).apply_type is ApplyType.ALREADY_APPLIED


async def test_apply_with_questions(page: Page) -> None:
    await serve(page, {"/easy": "job_easy.html"})
    naukri = portal()
    await naukri.get_job(page, card("/easy"))
    assert await naukri.start_apply(page) is ApplyStartOutcome.QUESTIONS

    first = await naukri.read_question(page)
    assert first is not None
    assert first.kind is QuestionKind.SINGLE_CHOICE
    assert first.text == "What is your notice period?"
    assert first.options == ("15 Days or less", "1 Month", "2 Months")
    await naukri.answer_question(page, first, "1 Month")

    second = await naukri.read_question(page)
    assert second is not None
    assert second.kind is QuestionKind.TEXT
    assert second.text == "Describe your Web3 experience in one line."
    await naukri.answer_question(page, second, "Four years building wallets.")

    assert await naukri.confirm_applied(page)
    assert await page.evaluate("window.answers") == ["1 Month", "Four years building wallets."]


FILL_QUESTION_TEXT = """(text) => {
    document.querySelector('.botMsg .msg').textContent = text;
}"""


async def test_read_question_waits_for_the_text_to_paint(page: Page) -> None:
    await serve(page, {"/panel": "job_question_panel.html"})
    await page.goto(f"{BASE}/panel")
    await page.evaluate(f"setTimeout(() => ({FILL_QUESTION_TEXT})('Expected CTC in LPA?'), 300)")
    question = await portal().read_question(page)
    assert question is not None
    assert question.text == "Expected CTC in LPA?"
    assert question.kind is QuestionKind.TEXT


async def test_read_question_follows_a_placeholder_that_is_replaced_by_a_new_node(
    page: Page,
) -> None:
    await serve(page, {"/panel": "job_question_panel.html"})
    await page.goto(f"{BASE}/panel")
    await page.evaluate(
        """setTimeout(() => {
            const messages = document.querySelector('.chatbot_MessageContainer');
            messages.querySelector('.botItem').remove();
            const item = document.createElement('div');
            item.className = 'chatbot_ListItem botItem';
            item.innerHTML = '<div class="botMsg" style="min-height: 20px">'
                + '<span class="msg">Expected CTC in LPA?</span></div>';
            messages.appendChild(item);
        }, 300)"""
    )
    question = await portal().read_question(page)
    assert question is not None
    assert question.text == "Expected CTC in LPA?"


async def test_read_question_raises_when_the_text_never_appears(page: Page) -> None:
    await serve(page, {"/panel": "job_question_panel.html"})
    await page.goto(f"{BASE}/panel")
    with pytest.raises(PageLayoutChanged, match="text never appeared"):
        await NaukriPortal(sleep=no_sleep, wait_timeout_ms=200).read_question(page)


async def test_a_submitted_apply_is_not_a_missing_question_text(page: Page) -> None:
    await serve(page, {"/panel": "job_question_panel.html"})
    await page.goto(f"{BASE}/panel")
    await page.evaluate(
        """() => {
            const notice = document.createElement('div');
            notice.textContent = 'You have successfully applied to this job.';
            document.body.appendChild(notice);
        }"""
    )
    naukri = NaukriPortal(sleep=no_sleep, wait_timeout_ms=200)
    assert await naukri.read_question(page) is None
    assert await naukri.confirm_applied(page)


async def test_answer_raises_when_the_panel_never_moves_on(page: Page) -> None:
    await serve(page, {"/panel": "job_question_panel.html"})
    await page.goto(f"{BASE}/panel")
    await page.evaluate(f"({FILL_QUESTION_TEXT})('Expected CTC in LPA?')")
    naukri = NaukriPortal(sleep=no_sleep, wait_timeout_ms=200)
    question = await naukri.read_question(page)
    assert question is not None
    with pytest.raises(PageLayoutChanged, match="did not move on") as raised:
        await naukri.answer_question(page, question, "secret-answer-text")
    assert "secret-answer-text" not in str(raised.value)


ADD_CHAT_ITEM = """([itemClass, messageClass, text]) => {
    const item = document.createElement('div');
    item.className = `chatbot_ListItem ${itemClass}`;
    item.innerHTML = `<div class="${messageClass}"><span class="msg">${text}</span></div>`;
    document.querySelector('.chatbot_MessageContainer').appendChild(item);
}"""
OWNER_REPLIES = f"() => ({ADD_CHAT_ITEM})(['userItem', 'userMsg', '20'])"
BOT_NUDGES = f"() => ({ADD_CHAT_ITEM})(['botItem', 'botMsg', 'Are you still there?'])"

PAGE_MOVES_ON = {
    "the owner's reply": OWNER_REPLIES,
    "the panel closing": "() => document.querySelector('.chatbot_Drawer').remove()",
    "the success message": """() => {
        const notice = document.createElement('div');
        notice.textContent = 'You have successfully applied to this job.';
        document.body.appendChild(notice);
    }""",
}


@pytest.mark.parametrize("change", PAGE_MOVES_ON)
async def test_the_takeover_watch_returns_once_the_page_moves_on(page: Page, change: str) -> None:
    await serve(page, {"/panel": "job_question_panel.html"})
    await page.goto(f"{BASE}/panel")
    await page.evaluate(f"({FILL_QUESTION_TEXT})('Expected CTC in LPA?')")
    watch = asyncio.create_task(portal().watch_for_takeover(page))
    await asyncio.sleep(0.1)
    assert not watch.done()
    await page.evaluate(f"({PAGE_MOVES_ON[change]})()")
    await asyncio.wait_for(watch, 5)


async def test_a_bot_message_alone_is_not_a_takeover(page: Page) -> None:
    await serve(page, {"/panel": "job_question_panel.html"})
    await page.goto(f"{BASE}/panel")
    await page.evaluate(f"({FILL_QUESTION_TEXT})('Expected CTC in LPA?')")
    naukri = portal()
    assert await naukri.read_question(page) is not None
    watch = asyncio.create_task(naukri.watch_for_takeover(page))
    await asyncio.sleep(0.1)
    await page.evaluate(f"({BOT_NUDGES})()")
    await asyncio.sleep(1.5)  # longer than one takeover poll
    assert not watch.done()
    watch.cancel()
    with pytest.raises(asyncio.CancelledError):
        await watch


async def test_the_takeover_watch_counts_from_when_the_question_was_read(page: Page) -> None:
    await serve(page, {"/panel": "job_question_panel.html"})
    await page.goto(f"{BASE}/panel")
    await page.evaluate(f"({FILL_QUESTION_TEXT})('Expected CTC in LPA?')")
    naukri = portal()
    assert await naukri.read_question(page) is not None
    await page.evaluate(f"({OWNER_REPLIES})()")  # answered before the watch started
    await asyncio.wait_for(naukri.watch_for_takeover(page), 5)


async def test_a_challenge_that_replaces_the_panel_during_the_watch_is_a_block(
    page: Page,
) -> None:
    await serve(page, {"/panel": "job_question_panel.html"})
    await page.goto(f"{BASE}/panel")
    await page.evaluate(f"({FILL_QUESTION_TEXT})('Expected CTC in LPA?')")
    naukri = portal()
    assert await naukri.read_question(page) is not None
    watch = asyncio.create_task(naukri.watch_for_takeover(page))
    await page.evaluate("document.querySelector('.chatbot_Drawer').remove()")
    await page.evaluate(f"({SHOW_LIMIT_NOTICE})()")
    with pytest.raises(PortalBlocked) as blocked:
        await asyncio.wait_for(watch, 5)
    assert blocked.value.kind is BlockKind.LIMIT


RECORD_PAGE_INPUT = """() => {
    window.pageInput = [];
    for (const type of ['click', 'keydown', 'input', 'change']) {
        document.addEventListener(type, () => window.pageInput.push(type), true);
    }
}"""


@pytest.mark.parametrize("change", PAGE_MOVES_ON)
async def test_the_bot_never_acts_once_the_owner_took_over(page: Page, change: str) -> None:
    await serve(page, {"/panel": "job_question_panel.html"})
    await page.goto(f"{BASE}/panel")
    await page.evaluate(f"({FILL_QUESTION_TEXT})('Expected CTC in LPA?')")
    naukri = NaukriPortal(sleep=no_sleep, wait_timeout_ms=200)
    question = await naukri.read_question(page)
    assert question is not None
    await page.evaluate(f"({PAGE_MOVES_ON[change]})()")
    await page.evaluate(f"({RECORD_PAGE_INPUT})()")
    with pytest.raises(TakenOverInBrowser) as raised:
        await naukri.answer_question(page, question, "secret-answer-text")
    assert "secret-answer-text" not in str(raised.value)
    assert await page.evaluate("window.pageInput") == []


async def test_a_bot_message_alone_stops_the_bot_without_acting(page: Page) -> None:
    await serve(page, {"/panel": "job_question_panel.html"})
    await page.goto(f"{BASE}/panel")
    await page.evaluate(f"({FILL_QUESTION_TEXT})('Expected CTC in LPA?')")
    naukri = NaukriPortal(sleep=no_sleep, wait_timeout_ms=200)
    question = await naukri.read_question(page)
    assert question is not None
    await page.evaluate(f"({BOT_NUDGES})()")
    await page.evaluate(f"({RECORD_PAGE_INPUT})()")
    with pytest.raises(QuestionChanged) as raised:
        await naukri.answer_question(page, question, "secret-answer-text")
    assert "secret-answer-text" not in str(raised.value)
    assert await page.evaluate("window.pageInput") == []


EASY_NOTICE_TEXT = "What is your notice period?"
EASY_WEB3_TEXT = "Describe your Web3 experience in one line."


async def owner_picks_in_chrome(page: Page, option: str) -> None:
    await page.locator(".ssrc__label", has_text=option).click()
    await page.locator(".send:not(.disabled) .sendMsg").click()


async def owner_types_in_chrome(page: Page, answer: str) -> None:
    await page.locator(".botMsg", has_text=EASY_WEB3_TEXT).wait_for()
    await page.locator(".textArea_input").press_sequentially(answer)
    await page.locator(".send:not(.disabled) .sendMsg").click()


async def newest_bot_text(page: Page) -> str:
    return await page.locator(".botMsg").last.inner_text()


async def open_easy_apply(page: Page, naukri: NaukriPortal) -> Question:
    await serve(page, {"/easy": "job_easy.html", SAVE_APPLY_PATH: "apply_saved.html"})
    await naukri.get_job(page, card("/easy"))
    assert await naukri.start_apply(page) is ApplyStartOutcome.QUESTIONS
    question = await naukri.read_question(page)
    assert question is not None
    assert question.text == EASY_NOTICE_TEXT
    return question


async def test_the_owners_save_just_before_the_bot_acts_is_a_takeover(page: Page) -> None:
    naukri = portal()
    question = await open_easy_apply(page, naukri)
    await owner_picks_in_chrome(page, "1 Month")
    assert await newest_bot_text(page) == EASY_NOTICE_TEXT  # echoed; next question not yet shown
    with pytest.raises(TakenOverInBrowser):
        await naukri.answer_question(page, question, "2 Months")
    await page.locator(".botMsg", has_text=EASY_WEB3_TEXT).wait_for()
    await asyncio.sleep(0.2)
    assert await page.evaluate("window.answers") == ["1 Month"]
    assert await page.locator(".textArea_input").inner_text() == ""


@pytest.mark.parametrize("success_shown", [True, False])
async def test_after_a_takeover_the_bot_waits_for_the_owner_to_finish(
    page: Page, success_shown: bool
) -> None:
    naukri = portal()
    await open_easy_apply(page, naukri)
    await page.evaluate(f"window.naukriShowsSuccess = {str(success_shown).lower()}")
    watch = asyncio.create_task(naukri.watch_for_takeover(page))
    await owner_picks_in_chrome(page, "1 Month")
    await asyncio.wait_for(watch, 5)
    result = asyncio.create_task(naukri.wait_for_takeover_result(page, 10))
    await owner_types_in_chrome(page, "Four years building wallets.")
    assert await asyncio.wait_for(result, 10) is success_shown
    assert await page.evaluate("window.answers") == ["1 Month", "Four years building wallets."]


async def test_a_takeover_on_the_last_question_waits_for_the_success_message(page: Page) -> None:
    naukri = portal()
    first = await open_easy_apply(page, naukri)
    await naukri.answer_question(page, first, "1 Month")
    last = await naukri.read_question(page)
    assert last is not None
    assert last.text == EASY_WEB3_TEXT
    watch = asyncio.create_task(naukri.watch_for_takeover(page))
    await owner_types_in_chrome(page, "Four years building wallets.")
    await asyncio.wait_for(watch, 5)
    assert await naukri.wait_for_takeover_result(page, 10)
    assert await page.evaluate("window.answers") == ["1 Month", "Four years building wallets."]


async def test_the_wait_after_a_takeover_gives_up_at_the_timeout(page: Page) -> None:
    naukri = portal()
    await open_easy_apply(page, naukri)
    await owner_picks_in_chrome(page, "1 Month")
    assert not await asyncio.wait_for(naukri.wait_for_takeover_result(page, 0.5), 5)
    assert await page.evaluate("window.answers") == ["1 Month"]


async def test_a_challenge_after_a_takeover_is_a_block(page: Page) -> None:
    await serve(page, {"/panel": "job_question_panel.html"})
    await page.goto(f"{BASE}/panel")
    await page.evaluate(f"({FILL_QUESTION_TEXT})('Expected CTC in LPA?')")
    naukri = portal()
    assert await naukri.read_question(page) is not None
    await page.evaluate(f"({OWNER_REPLIES})()")
    await page.evaluate("document.querySelector('.chatbot_Drawer').remove()")
    await page.evaluate(f"({SHOW_LIMIT_NOTICE})()")
    with pytest.raises(PortalBlocked) as blocked:
        await asyncio.wait_for(naukri.wait_for_takeover_result(page, 10), 5)
    assert blocked.value.kind is BlockKind.LIMIT


async def test_a_challenge_in_place_of_the_question_is_a_block_not_a_move_on(page: Page) -> None:
    await serve(page, {"/panel": "job_question_panel.html"})
    await page.goto(f"{BASE}/panel")
    await page.evaluate(f"({FILL_QUESTION_TEXT})('Expected CTC in LPA?')")
    naukri = NaukriPortal(sleep=no_sleep, wait_timeout_ms=200)
    question = await naukri.read_question(page)
    assert question is not None
    await page.evaluate("document.querySelector('.chatbot_Drawer').remove()")
    await page.evaluate(f"({SHOW_LIMIT_NOTICE})()")
    with pytest.raises(PortalBlocked):
        await naukri.answer_question(page, question, "20")


async def test_an_older_enabled_save_in_the_history_does_not_count(page: Page) -> None:
    await serve(page, {"/panel": "job_question_panel.html"})
    await page.goto(f"{BASE}/panel")
    await page.evaluate(f"({FILL_QUESTION_TEXT})('Expected CTC in LPA?')")
    await page.evaluate(
        """window.oldSaveClicks = 0;
        const old = document.createElement('div');
        old.id = 'sendMsg__old';
        old.className = 'send';
        old.innerHTML = '<div class="sendMsg">Save</div>';
        old.firstChild.addEventListener('click', () => { window.oldSaveClicks += 1; });
        document.querySelector('.chatbot_MessageContainer').prepend(old);
        window.naukriAcceptsAnswers = false;"""
    )
    naukri = NaukriPortal(sleep=no_sleep, wait_timeout_ms=200)
    question = await naukri.read_question(page)
    assert question is not None
    with pytest.raises(PageLayoutChanged, match="did not accept the answer"):
        await naukri.answer_question(page, question, "20")
    assert await page.evaluate("window.oldSaveClicks") == 0


SAVE_ADDS_A_BOT_MESSAGE = """() => {
    const save = document.querySelector('.sendMsg');
    save.addEventListener('click', () => {
        if (document.querySelector('.send').classList.contains('disabled')) return;
        const item = document.createElement('div');
        item.className = 'chatbot_ListItem botItem';
        item.innerHTML = '<div class="botMsg"><span class="msg">Thanks.</span></div>';
        document.querySelector('.chatbot_MessageContainer').appendChild(item);
    });
}"""


async def save_is_disabled(page: Page) -> bool:
    return await page.evaluate("document.querySelector('.send').classList.contains('disabled')")


async def test_clicking_an_option_container_leaves_save_disabled(page: Page) -> None:
    await serve(page, {"/choice": "job_choice_panel.html"})
    await page.goto(f"{BASE}/choice")
    await page.locator(".ssrc__radio-btn-container").nth(1).click()
    await page.locator(".sendMsg").click()
    assert await save_is_disabled(page)
    assert not await page.locator("#f2f-no").is_checked()
    assert await page.evaluate("window.answers") == []


async def test_a_choice_answer_checks_the_radio_and_the_panel_moves_on(page: Page) -> None:
    await serve(page, {"/choice": "job_choice_panel.html"})
    await page.goto(f"{BASE}/choice")
    naukri = portal()
    question = await naukri.read_question(page)
    assert question is not None
    assert question.kind is QuestionKind.SINGLE_CHOICE
    assert question.options == ("Yes", "No")
    await naukri.answer_question(page, question, "No")
    assert await page.locator("#f2f-no").is_checked()
    assert await page.evaluate("window.answers") == ["No"]


async def test_a_choice_with_wrapping_labels_is_read_and_answered(page: Page) -> None:
    await serve(page, {"/choice": "job_choice_panel.html"})
    await page.goto(f"{BASE}/choice")
    await page.evaluate(
        """document.querySelectorAll('.ssrc__radio-btn-container').forEach((container) => {
            const label = container.querySelector('label');
            label.removeAttribute('for');
            label.prepend(container.querySelector('input'));
        })"""
    )
    naukri = portal()
    question = await naukri.read_question(page)
    assert question is not None
    assert question.options == ("Yes", "No")
    await naukri.answer_question(page, question, "Yes")
    assert await page.evaluate("window.answers") == ["Yes"]


async def test_a_click_that_does_not_select_the_option_raises(page: Page) -> None:
    await serve(page, {"/choice": "job_choice_panel.html"})
    await page.goto(f"{BASE}/choice")
    await page.evaluate(
        """document.querySelectorAll('label').forEach((label) =>
            label.addEventListener('click', (event) => event.preventDefault()))"""
    )
    naukri = NaukriPortal(sleep=no_sleep, wait_timeout_ms=200)
    question = await naukri.read_question(page)
    assert question is not None
    with pytest.raises(PageLayoutChanged, match="option did not get selected"):
        await naukri.answer_question(page, question, "No")
    assert await save_is_disabled(page)
    assert await page.evaluate("window.answers") == []


async def test_a_choice_naukri_does_not_accept_is_never_sent(page: Page) -> None:
    await serve(page, {"/choice": "job_choice_panel.html"})
    await page.goto(f"{BASE}/choice")
    await page.evaluate("window.naukriAcceptsAnswers = false")
    naukri = NaukriPortal(sleep=no_sleep, wait_timeout_ms=200)
    question = await naukri.read_question(page)
    assert question is not None
    with pytest.raises(PageLayoutChanged, match="Naukri did not accept the answer"):
        await naukri.answer_question(page, question, "No")
    assert await page.evaluate("window.answers") == []


FRAMEWORKS_TEXT = "Which Python frameworks have you used in production?"
FRAMEWORKS = ("FastAPI", "Flask", "Django", "AsyncIO", "None")


async def open_multi_choice(page: Page) -> None:
    await serve(page, {"/multi": "job_multi_choice_panel.html"})
    await page.goto(f"{BASE}/multi")


async def test_hidden_tick_boxes_with_labels_are_a_multi_choice_question(page: Page) -> None:
    await open_multi_choice(page)
    question = await portal().read_question(page)
    assert question == Question(FRAMEWORKS_TEXT, QuestionKind.MULTI_CHOICE, FRAMEWORKS)


async def test_a_multi_choice_answer_ticks_exactly_the_chosen_boxes_and_moves_on(
    page: Page,
) -> None:
    await open_multi_choice(page)
    await page.locator("#fw-none").evaluate("(box) => { box.checked = true; }")
    naukri = portal()
    question = await naukri.read_question(page)
    assert question is not None
    await naukri.answer_question(page, question, encode_choices(["FastAPI", "Django"]))
    assert await page.evaluate("window.answers") == [["FastAPI", "Django"]]
    assert not await page.locator("#fw-none").is_checked()


async def test_a_tick_that_does_not_register_raises_and_nothing_is_sent(page: Page) -> None:
    await open_multi_choice(page)
    await page.evaluate(
        """document.querySelectorAll('label').forEach((label) =>
            label.addEventListener('click', (event) => event.preventDefault()))"""
    )
    naukri = NaukriPortal(sleep=no_sleep, wait_timeout_ms=200)
    question = await naukri.read_question(page)
    assert question is not None
    with pytest.raises(PageLayoutChanged, match="option did not get selected"):
        await naukri.answer_question(page, question, encode_choices(["Flask"]))
    assert await save_is_disabled(page)
    assert await page.evaluate("window.answers") == []


async def test_visible_tick_boxes_without_labels_are_still_unsupported(page: Page) -> None:
    await open_multi_choice(page)
    await page.evaluate(
        """document.querySelectorAll('.mcc__label').forEach((label) => label.remove());
        document.querySelectorAll('.mcc__checkbox').forEach((box) => (box.style.display = ''));"""
    )
    with pytest.raises(UnsupportedQuestion):
        await portal().read_question(page)


async def test_an_older_questions_tick_boxes_are_ignored(page: Page) -> None:
    await open_multi_choice(page)
    await page.evaluate(
        """const older = document.createElement('div');
        older.className = 'chatbot_ListItem botItem';
        older.innerHTML = '<div class="botMsg"><span class="msg">Which databases?</span></div>'
            + '<input type="checkbox" id="db-pg" style="display: none" checked>'
            + '<label for="db-pg">PostgreSQL</label>';
        document.querySelector('.chatbot_MessageContainer').prepend(older);"""
    )
    naukri = portal()
    question = await naukri.read_question(page)
    assert question is not None
    assert question.options == FRAMEWORKS
    await naukri.answer_question(page, question, encode_choices(["Flask"]))
    assert await page.evaluate("window.answers") == [["Flask"]]
    assert await page.locator("#db-pg").is_checked()


HIDE_DRAWER = "document.querySelector('.chatbot_Drawer').style.display = 'none'"


async def test_the_panel_hiding_while_its_tick_boxes_are_read_is_not_a_failure(
    page: Page, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The drawer closing mid-read (the application just went through) is the panel gone."""
    await open_multi_choice(page)
    read_text = NaukriPortal._wait_for_question_text

    async def drawer_hides_once_read(portal: NaukriPortal, page: Page) -> str | None:
        text = await read_text(portal, page)
        await page.evaluate(HIDE_DRAWER)
        return text

    monkeypatch.setattr(NaukriPortal, "_wait_for_question_text", drawer_hides_once_read)
    naukri = NaukriPortal(sleep=no_sleep, wait_timeout_ms=200)
    assert await naukri.read_question(page) is None


@pytest.mark.parametrize("twin", ["FastAPI", " fastapi "])
async def test_tick_boxes_with_the_same_label_are_unsupported(page: Page, twin: str) -> None:
    await open_multi_choice(page)
    await page.evaluate(f"document.querySelector('label[for=fw-flask]').innerText = {twin!r}")
    with pytest.raises(UnsupportedQuestion):
        await portal().read_question(page)


async def test_current_tick_boxes_with_a_missing_label_are_unsupported_not_text(
    page: Page,
) -> None:
    await open_multi_choice(page)
    await page.evaluate(
        """document.querySelector('label[for=fw-django]').remove();
        const field = document.createElement('div');
        field.className = 'textArea_input';
        field.contentEditable = 'true';
        document.querySelector('.chatbot_Inputs').prepend(field);"""
    )
    with pytest.raises(UnsupportedQuestion):
        await portal().read_question(page)


@pytest.mark.parametrize(
    ("change", "stop"),
    [(PAGE_MOVES_ON[change], TakenOverInBrowser) for change in PAGE_MOVES_ON]
    + [(BOT_NUDGES, QuestionChanged)],
    ids=[*PAGE_MOVES_ON, "a new bot message"],
)
async def test_the_bot_never_ticks_once_the_page_moved_on(
    page: Page, change: str, stop: type[Exception]
) -> None:
    await open_multi_choice(page)
    naukri = NaukriPortal(sleep=no_sleep, wait_timeout_ms=200)
    question = await naukri.read_question(page)
    assert question is not None
    await page.evaluate(f"({change})()")
    await page.evaluate(f"({RECORD_PAGE_INPUT})()")
    with pytest.raises(stop):
        await naukri.answer_question(page, question, encode_choices(["Flask"]))
    assert await page.evaluate("window.pageInput") == []
    assert await page.evaluate("window.answers") == []


async def test_a_multi_choice_answer_must_use_offered_options(page: Page) -> None:
    await open_multi_choice(page)
    naukri = portal()
    question = await naukri.read_question(page)
    assert question is not None
    with pytest.raises(ValueError, match="offered options"):
        await naukri.answer_question(page, question, encode_choices(["Flask", "Rails"]))
    assert await page.evaluate("window.answers") == []


async def test_a_typed_text_answer_enables_save_and_the_panel_moves_on(page: Page) -> None:
    await serve(page, {"/panel": "job_question_panel.html"})
    await page.goto(f"{BASE}/panel")
    await page.evaluate(f"({FILL_QUESTION_TEXT})('Expected CTC in LPA?')")
    await page.evaluate(f"({SAVE_ADDS_A_BOT_MESSAGE})()")
    naukri = portal()
    question = await naukri.read_question(page)
    assert question is not None
    await naukri.answer_question(page, question, "20")
    assert not await save_is_disabled(page)
    assert await page.locator(".textArea_input").inner_text() == "20"


async def test_a_text_answer_naukri_does_not_accept_raises_without_the_answer_text(
    page: Page,
) -> None:
    secret = "my-secret-answer-text"
    await serve(page, {"/panel": "job_question_panel.html"})
    await page.goto(f"{BASE}/panel")
    await page.evaluate(f"({FILL_QUESTION_TEXT})('Expected CTC in LPA?')")
    await page.evaluate("window.naukriAcceptsAnswers = false")
    naukri = NaukriPortal(sleep=no_sleep, wait_timeout_ms=200)
    question = await naukri.read_question(page)
    assert question is not None
    with pytest.raises(PageLayoutChanged, match="Naukri did not accept the answer") as raised:
        await naukri.answer_question(page, question, secret)
    assert secret not in "".join(traceback.format_exception(raised.value))


COVER_THE_PAGE = """() => {
    const overlay = document.createElement('div');
    overlay.style.cssText = 'position: fixed; inset: 0; z-index: 10';
    document.body.appendChild(overlay);
}"""


async def test_save_covered_by_an_unknown_overlay_is_never_clicked_and_goes_to_the_owner(
    page: Page,
) -> None:
    await serve(page, {"/panel": "job_question_panel.html"})
    await page.goto(f"{BASE}/panel")
    await page.evaluate(f"({FILL_QUESTION_TEXT})('Expected CTC in LPA?')")
    await page.evaluate(f"({SAVE_ADDS_A_BOT_MESSAGE})()")
    await page.evaluate(f"({COVER_THE_PAGE})()")
    naukri = NaukriPortal(sleep=no_sleep, wait_timeout_ms=200)
    question = await naukri.read_question(page)
    assert question is not None
    with pytest.raises(SaveCovered):
        await naukri.answer_question(page, question, "20")
    assert await page.locator(".botMsg").count() == 1


async def test_save_covered_by_a_challenge_is_never_clicked_through(page: Page) -> None:
    await serve(page, {"/panel": "job_question_panel.html"})
    await page.goto(f"{BASE}/panel")
    await page.evaluate(f"({FILL_QUESTION_TEXT})('Expected CTC in LPA?')")
    await page.evaluate(f"({SAVE_ADDS_A_BOT_MESSAGE})()")
    naukri = NaukriPortal(sleep=no_sleep, wait_timeout_ms=200)
    question = await naukri.read_question(page)
    assert question is not None
    await page.evaluate(f"({COVER_THE_PAGE})()")
    await page.evaluate(f"({SHOW_LIMIT_NOTICE})()")
    with pytest.raises(PortalBlocked) as blocked:
        await naukri.answer_question(page, question, "20")
    assert blocked.value.kind is BlockKind.LIMIT
    assert await page.locator(".botMsg").count() == 1


SHOW_LIMIT_NOTICE = """() => {
    const notice = document.createElement('div');
    notice.textContent = 'You have reached the daily limit for applications';
    document.body.appendChild(notice);
}"""


async def test_a_challenge_while_waiting_for_the_question_text_is_reported_as_a_block(
    page: Page,
) -> None:
    await serve(page, {"/panel": "job_question_panel.html"})
    await page.goto(f"{BASE}/panel")
    await page.evaluate(f"({SHOW_LIMIT_NOTICE})()")
    with pytest.raises(PortalBlocked) as blocked:
        await NaukriPortal(sleep=no_sleep, wait_timeout_ms=200).read_question(page)
    assert blocked.value.kind is BlockKind.LIMIT


async def test_a_challenge_while_the_panel_stays_open_is_reported_as_a_block(page: Page) -> None:
    await serve(page, {"/panel": "job_question_panel.html"})
    await page.goto(f"{BASE}/panel")
    await page.evaluate(f"({FILL_QUESTION_TEXT})('Expected CTC in LPA?')")
    naukri = NaukriPortal(sleep=no_sleep, wait_timeout_ms=200)
    question = await naukri.read_question(page)
    assert question is not None
    await page.evaluate(f"({SHOW_LIMIT_NOTICE})()")
    with pytest.raises(PortalBlocked) as blocked:
        await naukri.answer_question(page, question, "20")
    assert blocked.value.kind is BlockKind.LIMIT


async def test_the_success_message_counts_as_moving_on_even_if_the_panel_stays_open(
    page: Page,
) -> None:
    await serve(page, {"/panel": "job_question_panel.html"})
    await page.goto(f"{BASE}/panel")
    await page.evaluate(f"({FILL_QUESTION_TEXT})('Expected CTC in LPA?')")
    await page.evaluate(
        """document.querySelector('.sendMsg').addEventListener('click', () => {
            const result = document.createElement('div');
            result.textContent = 'You have successfully applied to Senior Backend Engineer';
            document.body.appendChild(result);
        })"""
    )
    naukri = NaukriPortal(sleep=no_sleep, wait_timeout_ms=200)
    question = await naukri.read_question(page)
    assert question is not None
    await naukri.answer_question(page, question, "20")
    assert await naukri.confirm_applied(page)


async def test_a_question_panel_with_an_unsupported_input_is_reported(page: Page) -> None:
    await serve(page, {"/odd": "job_unsupported_question.html"})
    naukri = portal()
    await naukri.get_job(page, card("/odd"))
    assert await naukri.start_apply(page) is ApplyStartOutcome.QUESTIONS
    with pytest.raises(UnsupportedQuestion):
        await naukri.read_question(page)


async def test_a_hidden_unsupported_input_is_ignored(page: Page) -> None:
    await serve(page, {"/odd": "job_unsupported_question.html"})
    naukri = portal()
    await naukri.get_job(page, card("/odd"))
    await naukri.start_apply(page)
    await page.evaluate("document.querySelectorAll('input').forEach((i) => (i.hidden = true))")
    assert await naukri.read_question(page) is None


RESUME_QUESTION = Question("Please upload your resume.", QuestionKind.FILE_UPLOAD)


def fake_resume(tmp_path: Path) -> Path:
    resume = tmp_path / "fake-resume-file.pdf"
    resume.write_bytes(b"%PDF-1.4 fake resume for tests")
    return resume


async def test_a_resume_upload_question_is_a_file_upload_not_text(page: Page) -> None:
    await serve(page, {"/upload": "job_resume_upload.html"})
    await page.goto(f"{BASE}/upload")
    question = await portal().read_question(page)
    assert question is not None
    assert question.kind is QuestionKind.FILE_UPLOAD
    assert question.text == "Please upload your resume."


async def test_upload_file_sends_the_file_and_the_panel_moves_on(
    page: Page, tmp_path: Path
) -> None:
    await serve(page, {"/upload": "job_resume_upload.html"})
    await page.goto(f"{BASE}/upload")
    naukri = portal()
    question = await naukri.read_question(page)
    assert question is not None
    await naukri.upload_file(page, question, fake_resume(tmp_path))
    assert await page.evaluate("window.uploadedFiles") == ["fake-resume-file.pdf"]
    assert await page.locator(".botMsg").count() == 2


@pytest.mark.parametrize("breakage", ["no file input", "missing file"])
async def test_a_failed_upload_raises_without_the_path_or_file_name(
    page: Page, tmp_path: Path, breakage: str
) -> None:
    await serve(page, {"/upload": "job_resume_upload.html"})
    await page.goto(f"{BASE}/upload")
    resume = fake_resume(tmp_path)
    if breakage == "no file input":
        await page.evaluate("document.querySelector('.chatbot_Uploader').remove()")
    else:
        resume.unlink()
    with pytest.raises(PageLayoutChanged) as raised:
        await NaukriPortal(sleep=no_sleep, wait_timeout_ms=200).upload_file(
            page, RESUME_QUESTION, resume
        )
    rendered = "".join(traceback.format_exception(raised.value))
    assert "fake-resume-file" not in rendered
    assert str(tmp_path) not in rendered
    assert raised.value.__cause__ is None
    assert raised.value.__context__ is None


async def test_a_challenge_during_an_upload_is_reported_as_a_block(
    page: Page, tmp_path: Path
) -> None:
    await serve(page, {"/upload": "job_resume_upload.html"})
    await page.goto(f"{BASE}/upload")
    await page.evaluate("document.querySelector('.chatbot_Uploader').remove()")
    await page.evaluate(f"({SHOW_LIMIT_NOTICE})()")
    with pytest.raises(PortalBlocked) as blocked:
        await NaukriPortal(sleep=no_sleep, wait_timeout_ms=200).upload_file(
            page, RESUME_QUESTION, fake_resume(tmp_path)
        )
    assert blocked.value.kind is BlockKind.LIMIT


SET_BOT_TEXT = "(text) => { document.querySelector('.botMsg .msg').textContent = text; }"


@pytest.mark.parametrize(
    "text", ["Please upload your CV", "Attach your Résumé here.", "Upload updated RESUME"]
)
async def test_a_question_naming_a_resume_or_cv_is_a_file_upload(page: Page, text: str) -> None:
    await serve(page, {"/upload": "job_resume_upload.html"})
    await page.goto(f"{BASE}/upload")
    await page.evaluate(f"({SET_BOT_TEXT})({text!r})")
    question = await portal().read_question(page)
    assert question is not None
    assert question.kind is QuestionKind.FILE_UPLOAD


@pytest.mark.parametrize("text", ["Upload your PAN card", "Please attach a cover letter."])
async def test_an_upload_that_is_not_a_resume_with_only_a_file_input_needs_the_owner(
    page: Page, text: str
) -> None:
    await serve(page, {"/upload": "job_resume_upload.html"})
    await page.goto(f"{BASE}/upload")
    await page.evaluate(f"({SET_BOT_TEXT})({text!r})")
    await page.evaluate("document.querySelector('[contenteditable]').remove()")
    with pytest.raises(UnsupportedQuestion):
        await portal().read_question(page)


async def test_a_challenge_beside_an_upload_only_panel_is_a_block(page: Page) -> None:
    await serve(page, {"/upload": "job_resume_upload.html"})
    await page.goto(f"{BASE}/upload")
    await page.evaluate(f"({SET_BOT_TEXT})('Upload your PAN card')")
    await page.evaluate("document.querySelector('[contenteditable]').remove()")
    await page.evaluate(f"({SHOW_LIMIT_NOTICE})()")
    with pytest.raises(PortalBlocked) as blocked:
        await portal().read_question(page)
    assert blocked.value.kind is BlockKind.LIMIT


async def test_an_upload_that_is_not_a_resume_falls_through_to_the_text_box(page: Page) -> None:
    await serve(page, {"/upload": "job_resume_upload.html"})
    await page.goto(f"{BASE}/upload")
    await page.evaluate(f"({SET_BOT_TEXT})('Upload your PAN card')")
    question = await portal().read_question(page)
    assert question is not None
    assert question.kind is QuestionKind.TEXT


async def test_the_verb_resume_is_not_a_resume_upload(page: Page) -> None:
    await serve(page, {"/upload": "job_resume_upload.html"})
    await page.goto(f"{BASE}/upload")
    await page.evaluate(f"({SET_BOT_TEXT})('When can you resume duty?')")
    question = await portal().read_question(page)
    assert question is not None
    assert question.kind is QuestionKind.TEXT
    assert await page.evaluate("document.querySelector('.chatbot_Uploader').files.length") == 0


async def test_a_hidden_uploader_on_a_choice_question_is_ignored(page: Page) -> None:
    await serve(page, {"/choice": "job_choice_panel.html"})
    await page.goto(f"{BASE}/choice")
    await page.evaluate(
        """const uploader = document.createElement('input');
        uploader.type = 'file';
        uploader.className = 'chatbot_Uploader';
        uploader.hidden = true;
        document.querySelector('.chatbot_Inputs').prepend(uploader);"""
    )
    naukri = portal()
    question = await naukri.read_question(page)
    assert question is not None
    assert question.kind is QuestionKind.SINGLE_CHOICE
    await naukri.answer_question(page, question, "Yes")
    assert await page.evaluate("window.answers") == ["Yes"]
    assert await page.evaluate("document.querySelector('.chatbot_Uploader').files.length") == 0


ADD_HIDDEN_UPLOADER = """() => {
    const uploader = document.createElement('input');
    uploader.type = 'file';
    uploader.className = 'chatbot_Uploader';
    uploader.hidden = true;
    document.querySelector('.chatbot_Inputs').prepend(uploader);
}"""


@pytest.mark.parametrize(
    "text",
    [
        "Have you uploaded your updated CV?",
        "Can you share your resume over email?",
        "Please attach your resume if you are not sure.",
    ],
)
async def test_a_choice_question_about_a_cv_is_a_choice_even_beside_a_hidden_uploader(
    page: Page, text: str
) -> None:
    await serve(page, {"/choice": "job_choice_panel.html"})
    await page.goto(f"{BASE}/choice")
    await page.evaluate(f"({SET_BOT_TEXT})({text!r})")
    await page.evaluate(f"({ADD_HIDDEN_UPLOADER})()")
    naukri = portal()
    question = await naukri.read_question(page)
    assert question is not None
    assert question.kind is QuestionKind.SINGLE_CHOICE
    await naukri.answer_question(page, question, "Yes")
    assert await page.evaluate("window.answers") == ["Yes"]
    assert await page.evaluate("document.querySelector('.chatbot_Uploader').files.length") == 0


async def test_a_tick_box_question_about_a_cv_is_a_choice_even_beside_a_hidden_uploader(
    page: Page,
) -> None:
    await serve(page, {"/multi": "job_multi_choice_panel.html"})
    await page.goto(f"{BASE}/multi")
    await page.evaluate(f"({SET_BOT_TEXT})('Which of these have you uploaded in your CV?')")
    await page.evaluate(f"({ADD_HIDDEN_UPLOADER})()")
    question = await portal().read_question(page)
    assert question is not None
    assert question.kind is QuestionKind.MULTI_CHOICE


@pytest.mark.parametrize(
    "text", ["Can you share your CV?", "Is the uploaded resume current?", "Sharing my CV is fine"]
)
async def test_only_whole_upload_or_attach_words_make_a_resume_upload(
    page: Page, text: str
) -> None:
    await serve(page, {"/upload": "job_resume_upload.html"})
    await page.goto(f"{BASE}/upload")
    await page.evaluate(f"({SET_BOT_TEXT})({text!r})")
    question = await portal().read_question(page)
    assert question is not None
    assert question.kind is QuestionKind.TEXT


async def test_choice_answer_must_be_an_offered_option(page: Page) -> None:
    await serve(page, {"/easy": "job_easy.html"})
    naukri = portal()
    await naukri.get_job(page, card("/easy"))
    await naukri.start_apply(page)
    question = await naukri.read_question(page)
    assert question is not None
    with pytest.raises(ValueError, match="offered options"):
        await naukri.answer_question(page, question, "Immediately")


async def test_direct_apply_submits(page: Page) -> None:
    await serve(page, {"/direct": "job_direct.html"})
    naukri = portal()
    await naukri.get_job(page, card("/direct"))
    assert await naukri.start_apply(page) is ApplyStartOutcome.SUBMITTED
    assert await naukri.confirm_applied(page)


async def test_a_direct_apply_that_opens_the_saved_page_submits(page: Page) -> None:
    await serve(
        page, {"/direct": "job_direct_opens_saved_page.html", SAVE_APPLY_PATH: "apply_saved.html"}
    )
    naukri = portal()
    await naukri.get_job(page, card("/direct"))
    assert await naukri.start_apply(page) is ApplyStartOutcome.SUBMITTED
    assert urlparse(page.url).path == SAVE_APPLY_PATH
    assert await naukri.confirm_applied(page)


async def test_a_direct_apply_that_opens_the_saved_page_of_another_job_is_a_layout_change(
    page: Page,
) -> None:
    await serve(
        page, {"/direct": "job_direct_opens_saved_page.html", SAVE_APPLY_PATH: "apply_saved.html"}
    )
    naukri = portal()
    await naukri.get_job(page, replace(card("/direct"), title="Another Job"))
    with pytest.raises(PageLayoutChanged):
        await naukri.start_apply(page)


@pytest.mark.parametrize(
    ("path", "fixture", "kind"),
    [("/nlogin/login", "login.html", BlockKind.LOGIN), ("/x", "captcha.html", BlockKind.CAPTCHA)],
)
async def test_challenges_raise_portal_blocked(
    page: Page, path: str, fixture: str, kind: BlockKind
) -> None:
    await serve(page, {path: fixture})
    with pytest.raises(PortalBlocked) as blocked:
        await portal().get_job(page, card(path))
    assert blocked.value.kind is kind


async def test_job_text_about_challenges_does_not_block(page: Page) -> None:
    await serve(page, {"/tricky": "job_mentions_challenges.html"})
    naukri = portal()
    await page.goto(f"{BASE}/tricky")
    assert await naukri.detect_block(page) is None


@pytest.mark.parametrize(
    ("fixture", "logged_in"),
    [
        ("search_page_1.html", True),
        ("toptier_home.html", True),
        ("login.html", False),
        ("search_empty.html", False),
    ],
    ids=["classic header", "toptier header", "login form", "no header"],
)
async def test_is_logged_in(page: Page, fixture: str, logged_in: bool) -> None:
    await serve(page, {"/mnjuser/homepage": fixture})
    assert await portal().is_logged_in(page) is logged_in


async def test_abandon_apply_leaves_the_page(page: Page) -> None:
    await serve(page, {"/easy": "job_easy.html"})
    naukri = portal()
    await naukri.get_job(page, card("/easy"))
    await naukri.start_apply(page)
    await naukri.abandon_apply(page)
    assert page.url == "about:blank"


@pytest.mark.parametrize(
    "url",
    ["https://evil.example.com/job-listings-x-081225000101", "http://www.naukri.com/x"],
)
async def test_never_navigates_to_a_non_naukri_url(page: Page, url: str) -> None:
    await serve(page, {})
    naukri = portal()
    foreign_card = JobCard("081225000101", url, "t", "c", "", "", "")
    with pytest.raises(OffSiteNavigation):
        await naukri.get_job(page, foreign_card)
    with pytest.raises(OffSiteNavigation):
        await naukri.search(page, url, max_pages=1)
    assert page.url == "about:blank"


def portal_awaiting_redirect(page: Page) -> NaukriPortal:
    """Server redirects are not re-routed by Playwright, so the page redirects itself and the
    portal's pause waits until the foreign host has loaded."""

    async def wait_for_foreign_host(_seconds: float) -> None:
        await page.wait_for_url(re.compile(r"evil\.example\.com"))

    return NaukriPortal(sleep=wait_for_foreign_host, wait_timeout_ms=1_000)


async def test_redirect_off_site_stops_and_resets_the_page(page: Page) -> None:
    await serve(page, {"/redirected": "redirects_off_site.html", "/x": "search_empty.html"})
    with pytest.raises(OffSiteNavigation) as left:
        await portal_awaiting_redirect(page).get_job(page, card("/redirected"))
    assert "evil.example.com" in str(left.value)
    assert "/x" not in str(left.value)
    assert page.url == "about:blank"


async def test_is_logged_in_is_false_after_an_off_site_redirect(page: Page) -> None:
    await serve(page, {"/mnjuser/homepage": "redirects_off_site.html", "/x": "search_empty.html"})
    assert not await portal_awaiting_redirect(page).is_logged_in(page)


async def test_apply_click_that_leaves_naukri_stops(page: Page) -> None:
    await serve(page, {"/leaves": "job_apply_leaves_site.html", "/x": "search_empty.html"})
    naukri = portal()
    await naukri.get_job(page, card("/leaves"))
    with pytest.raises(OffSiteNavigation):
        await naukri.start_apply(page)
    assert page.url == "about:blank"


async def test_confirm_applied_waits_for_a_late_success_message(page: Page) -> None:
    await serve(page, {"/late": "apply_success_late.html"})
    await page.goto(f"{BASE}/late")
    assert await portal().confirm_applied(page)


async def test_a_questionnaire_that_ends_on_the_saved_page_is_applied(page: Page) -> None:
    naukri = portal()
    first = await open_easy_apply(page, naukri)
    await naukri.answer_question(page, first, "1 Month")
    last = await naukri.read_question(page)
    assert last is not None
    await page.evaluate("window.naukriOpensSavedPage = true")
    await naukri.answer_question(page, last, "Four years building wallets.")
    assert await naukri.confirm_applied(page)
    assert urlparse(page.url).path == SAVE_APPLY_PATH


async def open_saved_page_after_applying_to(
    page: Page, title: str, path: str = SAVE_APPLY_PATH
) -> NaukriPortal:
    """Open the job titled `title`, then land on the saved-page fixture served at `path`."""
    await serve(page, {"/easy": "job_easy.html", path: "apply_saved.html"})
    naukri = portal()
    await naukri.get_job(page, replace(card("/easy"), title=title))
    await page.goto(f"{BASE}{path}")
    return naukri


@pytest.mark.parametrize("title", ["Senior Backend Engineer", "senior  BACKEND engineer"])
async def test_the_saved_page_banner_is_matched_ignoring_case_and_spacing(
    page: Page, title: str
) -> None:
    naukri = await open_saved_page_after_applying_to(page, title)
    assert await naukri.confirm_applied(page)


@pytest.mark.parametrize(
    ("path", "title"),
    [
        (SAVE_APPLY_PATH, "Another Job"),  # the banner names a different job
        (SAVE_APPLY_PATH, "Staff Engineer"),  # only a recommended role's card names this one
        ("/somewhere-else", "Senior Backend Engineer"),  # the same banner off the saved page
    ],
)
async def test_the_saved_page_is_not_an_apply_success_for_another_job_or_path(
    page: Page, path: str, title: str
) -> None:
    naukri = await open_saved_page_after_applying_to(page, title, path)
    assert not await naukri.confirm_applied(page)


SET_BANNER_TITLE = """(title) => {
    document.querySelector('.applied-banner h1').textContent = `Applied to "${title}"`;
}"""
QUOTED_TITLES = [
    'Lead "Payments"',
    '"Urgent" Java Lead',
    "Engineer `Lead`",
    "'Quoted'",
    'Lead ""Payments',
    "Women's Tech (C++/.NET) [R&D] $x {y} | * ? ^ \\ # ~",
]


@pytest.mark.parametrize("title", QUOTED_TITLES)
async def test_a_title_with_quotes_or_specials_is_matched_on_the_saved_page(
    page: Page, title: str
) -> None:
    naukri = await open_saved_page_after_applying_to(page, title)
    await page.evaluate(SET_BANNER_TITLE, title)
    assert await naukri.confirm_applied(page)


@pytest.mark.parametrize("title", QUOTED_TITLES)
async def test_a_different_title_with_quotes_is_not_matched_on_the_saved_page(
    page: Page, title: str
) -> None:
    naukri = await open_saved_page_after_applying_to(page, title)
    await page.evaluate(SET_BANNER_TITLE, f"{title} Manager")
    assert not await naukri.confirm_applied(page)


async def test_a_hidden_duplicate_of_the_banner_does_not_hide_the_visible_one(page: Page) -> None:
    naukri = await open_saved_page_after_applying_to(page, "Senior Backend Engineer")
    await page.evaluate(
        """() => {
            const hidden = document.querySelector('.applied-banner').cloneNode(true);
            hidden.style.display = 'none';
            document.body.prepend(hidden);
        }"""
    )
    assert await naukri.confirm_applied(page)


async def test_a_challenge_while_confirming_is_a_block_not_a_failed_apply(page: Page) -> None:
    await serve(page, {"/easy": "job_easy.html"})
    naukri = portal()
    await naukri.get_job(page, card("/easy"))
    await page.evaluate(f"({SHOW_LIMIT_NOTICE})()")
    with pytest.raises(PortalBlocked) as blocked:
        await naukri.confirm_applied(page)
    assert blocked.value.kind is BlockKind.LIMIT


async def test_the_saved_page_ends_a_takeover_as_applied(page: Page) -> None:
    naukri = portal()
    await open_easy_apply(page, naukri)
    watch = asyncio.create_task(naukri.watch_for_takeover(page))
    await owner_picks_in_chrome(page, "1 Month")
    await asyncio.wait_for(watch, 5)
    await page.evaluate("window.naukriOpensSavedPage = true")
    result = asyncio.create_task(naukri.wait_for_takeover_result(page, 10))
    await owner_types_in_chrome(page, "Four years building wallets.")
    assert await asyncio.wait_for(result, 10)
    assert urlparse(page.url).path == SAVE_APPLY_PATH


SHOW_APPLIED_BANNER = """() => {
    const banner = document.createElement('h1');
    banner.textContent = 'Applied to "Senior Backend Engineer"';
    document.body.appendChild(banner);
}"""


async def open_saved_page_with_panel_still_open(page: Page, naukri: NaukriPortal) -> None:
    await serve(page, {"/easy": "job_easy.html", SAVE_APPLY_PATH: "job_question_panel.html"})
    await naukri.get_job(page, card("/easy"))
    await page.goto(f"{BASE}{SAVE_APPLY_PATH}")
    await page.evaluate(f"({FILL_QUESTION_TEXT})('Expected CTC in LPA?')")


async def test_the_saved_page_banner_ends_the_takeover_watch_with_the_panel_open(
    page: Page,
) -> None:
    naukri = portal()
    await open_saved_page_with_panel_still_open(page, naukri)
    watch = asyncio.create_task(naukri.watch_for_takeover(page))
    await asyncio.sleep(0.1)
    assert not watch.done()
    await page.evaluate(f"({SHOW_APPLIED_BANNER})()")
    await asyncio.wait_for(watch, 5)


async def test_the_saved_page_banner_ends_the_wait_after_a_takeover_with_the_panel_open(
    page: Page,
) -> None:
    naukri = portal()
    await open_saved_page_with_panel_still_open(page, naukri)
    await page.evaluate(f"({SHOW_APPLIED_BANNER})()")
    assert await asyncio.wait_for(naukri.wait_for_takeover_result(page, 0.5), 5)


async def test_the_wait_after_a_takeover_lets_the_page_load_before_checking_for_a_block(
    page: Page, monkeypatch: pytest.MonkeyPatch
) -> None:
    naukri = portal()
    await open_saved_page_with_panel_still_open(page, naukri)
    await page.evaluate(f"({SHOW_APPLIED_BANNER})()")
    events: list[str] = []
    real_wait_for_load_state = page.wait_for_load_state
    real_detect_block = naukri.detect_block

    async def wait_for_load_state(state: str, **options: float) -> None:
        events.append(f"load {state} within {options['timeout']:g}ms")
        await real_wait_for_load_state(state, **options)

    async def detect_block(checked: Page) -> BlockKind | None:
        events.append("check for a block")
        return await real_detect_block(checked)

    monkeypatch.setattr(page, "wait_for_load_state", wait_for_load_state)
    monkeypatch.setattr(naukri, "detect_block", detect_block)
    assert await naukri.wait_for_takeover_result(page, 0.5)
    assert events[:2] == ["load domcontentloaded within 1000ms", "check for a block"]


async def test_the_saved_page_banner_counts_as_moving_on_with_the_panel_open(page: Page) -> None:
    naukri = NaukriPortal(sleep=no_sleep, wait_timeout_ms=200)
    await open_saved_page_with_panel_still_open(page, naukri)
    await page.evaluate(
        f"""document.querySelector('.sendMsg').addEventListener('click', {SHOW_APPLIED_BANNER})"""
    )
    question = await naukri.read_question(page)
    assert question is not None
    await naukri.answer_question(page, question, "20")
    assert await naukri.confirm_applied(page)


async def test_description_text_is_not_an_apply_success(page: Page) -> None:
    await serve(page, {"/claims": "job_description_claims_success.html"})
    naukri = portal()
    await naukri.get_job(page, card("/claims"))
    assert not await naukri.confirm_applied(page)
    with pytest.raises(PageLayoutChanged):
        await naukri.start_apply(page)


async def test_answer_on_a_changed_panel_raises_layout_changed(page: Page) -> None:
    await serve(page, {"/easy": "job_easy.html"})
    naukri = portal()
    await naukri.get_job(page, card("/easy"))
    await naukri.start_apply(page)
    question = await naukri.read_question(page)
    assert question is not None
    await page.evaluate("document.querySelector('.sendMsg').remove()")
    with pytest.raises(PageLayoutChanged):
        await naukri.answer_question(page, question, "1 Month")


async def test_answer_text_never_leaks_through_failed_typing(
    page: Page, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    secret = "my-secret-answer-text"
    await serve(page, {"/easy": "job_easy.html"})
    naukri = portal()
    await naukri.get_job(page, card("/easy"))
    await naukri.start_apply(page)
    first = await naukri.read_question(page)
    assert first is not None
    await naukri.answer_question(page, first, "1 Month")
    second = await naukri.read_question(page)
    assert second is not None
    assert second.kind is QuestionKind.TEXT

    async def failing_typing(_locator: Locator, value: str, **_options: object) -> None:
        raise PlaywrightError(f"Locator.press_sequentially: Error\nCall log:\n  - type({value!r})")

    monkeypatch.setattr(Locator, "press_sequentially", failing_typing)
    caplog.set_level(logging.DEBUG)
    with pytest.raises(PageLayoutChanged) as raised:
        await naukri.answer_question(page, second, secret)

    rendered = "".join(traceback.format_exception(raised.value))
    assert secret not in rendered
    assert raised.value.__cause__ is None
    assert raised.value.__context__ is None
    assert secret not in caplog.text


async def test_submit_application_does_nothing_on_naukri(page: Page) -> None:
    await page.set_content('<button id="save" onclick="window.clicked = true">Save</button>')

    await portal().submit_application(page)

    assert await page.evaluate("window.clicked") is None
    assert not NaukriPortal.can_inspect_apply_form
    assert NaukriPortal.apply_form_selectors == {}


@pytest.mark.parametrize(
    ("fixture", "apply_type"),
    [
        ("toptier_job_quick_apply.html", ApplyType.EASY),
        ("toptier_job_applied.html", ApplyType.ALREADY_APPLIED),
        ("toptier_job_quick_apply_disabled.html", ApplyType.UNAVAILABLE),
        ("toptier_job_company_site.html", ApplyType.EXTERNAL),
        ("toptier_job_apply_attempted.html", ApplyType.EXTERNAL),
    ],
)
async def test_toptier_job_page_reads_the_description_and_apply_state(
    page: Page, fixture: str, apply_type: ApplyType
) -> None:
    await serve(page, {"/toptier": fixture})
    detail = await portal().get_job(page, card("/toptier"))
    assert detail.apply_type is apply_type
    assert "payment APIs" in detail.description
    assert "flexible hours" not in detail.description
    assert detail.employment_text == ""


async def test_toptier_quick_apply_is_never_clicked(page: Page) -> None:
    await serve(page, {"/toptier": "toptier_job_quick_apply.html"})
    clicks: list[str] = []

    def record_click(tag: str) -> None:
        clicks.append(tag)

    await page.expose_function("recordClick", record_click)
    await page.add_init_script(
        "document.addEventListener("
        "'click', (event) => window.recordClick(event.target.tagName), true)"
    )
    naukri = portal()
    await naukri.get_job(page, card("/toptier"))
    with pytest.raises(PageLayoutChanged, match="TopTier Quick apply is not supported yet"):
        await naukri.start_apply(page)
    assert clicks == []


SHOW_CHALLENGE_WORDS_IN_JD = """() => {
    document.querySelector('[class*="components_jd__"] div').textContent =
        'Users must complete the captcha and verify you are human. Verify your account (KYC).';
}"""


async def test_toptier_job_text_about_challenges_does_not_block(page: Page) -> None:
    await serve(page, {"/toptier": "toptier_job_quick_apply.html"})
    await page.goto(f"{BASE}/toptier")
    await page.evaluate(SHOW_CHALLENGE_WORDS_IN_JD)
    assert await portal().detect_block(page) is None

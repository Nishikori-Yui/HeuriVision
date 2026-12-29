import asyncio
import os
import socket
import threading
import time

import pytest
import uvicorn
from playwright.sync_api import expect, sync_playwright

from heurivision.api import create_app
from heurivision.provider import Mock
from heurivision.store import Store


@pytest.mark.skipif(
    os.getenv("HV_TEST_BROWSER") != "1", reason="Requires Chromium and web build"
)
def test_dashboard(tmp_path, monkeypatch):
    original = Mock.complete

    async def slow(self, *args):
        await asyncio.sleep(0.28)
        return await original(self, *args)

    monkeypatch.setattr(Mock, "complete", slow)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(
            uvicorn.Config(create_app(Store(tmp_path)), log_level="error")
        )
        thread = threading.Thread(
            target=server.run, kwargs={"sockets": [sock]}, daemon=True
        )
        thread.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                time.sleep(0.02)
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(
                    executable_path=os.getenv("HV_CHROMIUM")
                )
                page = browser.new_page()
                page.set_default_timeout(6000)
                page.goto(f"http://127.0.0.1:{sock.getsockname()[1]}")
                page.get_by_text("Model connections").click()
                page.get_by_placeholder("Profile name").fill("fixture")
                page.get_by_label("JSON configuration").fill('{"kind":"mock"}')
                page.get_by_text("Save connection").click()
                expect(page.get_by_role("dialog")).to_have_count(0)
                page.get_by_text("New experiment", exact=True).first.click()
                expect(page.locator("option").filter(has_text="fixture")).to_have_count(
                    1
                )
                page.get_by_text("Create experiment").click()
                page.get_by_text("Start", exact=True).click()
                page.get_by_text("Pause", exact=True).click()
                expect(page.locator("b")).to_have_text("paused")
                expect(page.locator("tbody").first).to_contain_text("paused")
                page.get_by_text("Resume", exact=True).click()
                expect(page.locator("b")).to_have_text("completed")
                expect(page.locator(".chart circle")).to_have_count(8)
                page.get_by_text("Pareto front").click()
                page.locator(".link").first.click()
                page.get_by_label("Compare source").select_option(index=1)
                expect(page.locator("pre")).to_contain_text("@@")
                page.get_by_text("Lineage", exact=True).click()
                expect(page.get_by_text("Parents", exact=True)).to_be_visible()
                page.get_by_text("Logs", exact=True).click()
                expect(page.locator("pre")).to_contain_text("Registered")
                with page.expect_download() as download:
                    page.get_by_text("Export", exact=True).click()
                assert download.value.suggested_filename.endswith(".zip")
                page.get_by_text("New experiment", exact=True).first.click()
                page.get_by_text("Create experiment").click()
                page.get_by_text("Cancel", exact=True).click()
                expect(page.locator("b")).to_have_text("cancelled")
                browser.close()
        finally:
            server.should_exit = True
            thread.join(5)

"""Tests for the V2 companion: theme tokens, auth client, widgets and app wiring."""

from __future__ import annotations

import json
import os
import threading
import time
from unittest.mock import AsyncMock

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from void_companion import theme
from void_companion.api_client import VoidApiClient
from void_companion.app import CompanionApp
from void_companion.config import (
    CompanionSettings,
    load_companion_settings,
    resolve_api_token,
    token_file_path,
)
from void_companion.widgets import (
    AgentState,
    DashboardWindow,
    LauncherMenu,
    QuickCommandPanel,
    SettingsDialog,
    VoidIcon,
)

app = QApplication.instance() or QApplication([])


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("VOID_COMPANION_CONFIG", str(tmp_path / "companion.json"))
    monkeypatch.delenv("VOID_API_TOKEN", raising=False)
    monkeypatch.setenv("VOID_DATA_DIR", str(tmp_path / "data"))
    return CompanionSettings.load()


class TestCompanionSettingsV2:
    def test_api_token_is_never_persisted(self, settings, tmp_path):
        settings.api_token = "super-secret"
        settings.save()
        raw = json.loads((tmp_path / "companion.json").read_text(encoding="utf-8"))
        assert "api_token" not in raw

    def test_token_resolution_prefers_env_then_settings_then_file(self, settings, tmp_path, monkeypatch):
        assert resolve_api_token(settings) == ""

        token_path = token_file_path()
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text("file-token", encoding="utf-8")
        assert resolve_api_token(settings) == "file-token"

        settings.api_token = "settings-token"
        assert resolve_api_token(settings) == "settings-token"

        monkeypatch.setenv("VOID_API_TOKEN", "env-token")
        assert resolve_api_token(settings) == "env-token"

    def test_load_companion_settings_round_trip(self, settings):
        settings.icon_size = 140
        settings.save()
        loaded = load_companion_settings()
        assert loaded.icon_size == 140
        assert loaded.api_token == ""


class TestApiClientV2:
    @pytest.mark.asyncio
    async def test_bearer_token_header_set_and_cleared(self):
        client = VoidApiClient("http://127.0.0.1:8765", token="abc")
        assert client._client.headers["Authorization"] == "Bearer abc"
        client.set_token("")
        assert "Authorization" not in client._client.headers
        client.set_token("def")
        assert client._client.headers["Authorization"] == "Bearer def"
        await client.close()

    def test_ws_url_scheme_and_token(self):
        client = VoidApiClient("https://example.test/", token="t0k")
        assert client.ws_url() == "wss://example.test/api/v1/ws"
        assert "t0k" not in client.ws_url()
        plain = VoidApiClient("http://127.0.0.1:8765")
        assert plain.ws_url() == "ws://127.0.0.1:8765/api/v1/ws"

    def test_set_base_url_updates_httpx_base(self):
        client = VoidApiClient("http://127.0.0.1:8765")
        client.set_base_url("http://127.0.0.1:9000/")
        assert client.base_url == "http://127.0.0.1:9000"
        assert str(client._client.base_url).rstrip("/") == "http://127.0.0.1:9000"

    @pytest.mark.asyncio
    async def test_ws_status_stream_skips_non_status_messages(self, monkeypatch):
        import websockets

        client = VoidApiClient("http://127.0.0.1:8765", token="tok")
        captured: dict = {}

        class FakeWS:
            def __aiter__(self):
                self._items = iter(
                    [
                        "not-json",
                        json.dumps({"type": "pong", "payload": {}}),
                        json.dumps({"type": "status", "payload": {"state": "idle"}}),
                    ]
                )
                return self

            async def __anext__(self):
                try:
                    return next(self._items)
                except StopIteration as exc:  # pragma: no cover - defensive
                    raise StopAsyncIteration from exc

        class FakeConnect:
            def __init__(self, url, **kwargs):
                captured["url"] = url
                captured["kwargs"] = kwargs

            async def __aenter__(self):
                return FakeWS()

            async def __aexit__(self, *exc):
                return False

        monkeypatch.setattr(websockets, "connect", FakeConnect)
        seen = [payload async for payload in client.ws_status_stream()]
        assert seen == [{"state": "idle"}]
        assert captured["url"].endswith("/api/v1/ws")
        assert "token" not in captured["url"]
        assert captured["kwargs"]["additional_headers"] == {"Authorization": "Bearer tok"}
        await client.close()


class TestTheme:
    def test_state_and_status_colors(self):
        assert theme.state_color("thinking") == theme.ACCENT_TEXT
        assert theme.state_color("awaiting_approval") == theme.WARNING_TEXT
        assert theme.state_color("bogus") == theme.TEXT_MUTED
        assert theme.status_color("completed") == theme.SUCCESS_TEXT
        assert theme.status_color("failed") == theme.DANGER

    def test_stylesheets_include_tokens(self):
        assert theme.ACCENT in theme.panel_qss()
        assert theme.SURFACE in theme.dashboard_qss()
        assert theme.SURFACE in theme.settings_qss()
        assert theme.SURFACE in theme.menu_qss()


class TestVoidIconV2:
    def test_set_icon_size_clamps_and_resizes(self, settings):
        icon = VoidIcon(settings)
        icon.set_icon_size(160)
        assert icon.width() == 160 and icon.height() == 160
        assert settings.icon_size == 160
        icon.set_icon_size(10)
        assert icon.width() == 64
        icon.set_icon_size(999)
        assert icon.width() == 256
        icon.close()

    def test_always_on_top_toggle(self, settings):
        icon = VoidIcon(settings)
        icon.apply_always_on_top(False)
        assert not (icon.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
        icon.apply_always_on_top(True)
        assert bool(icon.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
        icon.close()

    def test_state_label(self):
        assert AgentState.AWAITING_APPROVAL.label == "Awaiting approval"
        assert AgentState.IDLE.label == "Idle"


class TestQuickCommandPanelV2:
    def test_send_button_enables_only_with_text(self, settings):
        panel = QuickCommandPanel(settings)
        assert not panel._send_btn.isEnabled()
        panel._input.setText("hello")
        assert panel._send_btn.isEnabled()
        panel._input.setText("   ")
        assert not panel._send_btn.isEnabled()
        panel.close()

    def test_connection_and_state_labels(self, settings):
        panel = QuickCommandPanel(settings)
        panel.set_connection(False, "connection refused")
        assert panel._connection_label.isVisibleTo(panel)
        assert "offline" in panel._connection_label.text().lower()
        panel.set_connection(True)
        assert not panel._connection_label.isVisibleTo(panel)
        panel.set_state_text("awaiting_approval")
        assert panel._state_label.text() == "Awaiting approval"
        panel.close()


class TestDashboardWindowV2:
    def test_command_and_approval_signals(self, settings):
        dashboard = DashboardWindow(settings, api_client=None)
        commands: list[str] = []
        approvals: list[tuple[str, bool]] = []
        dashboard.command_submitted.connect(commands.append)
        dashboard.approval_requested.connect(lambda tid, ok: approvals.append((tid, ok)))

        dashboard._dash_input.setText("open notepad")
        dashboard._on_dash_send()
        assert commands == ["open notepad"]
        assert dashboard._dash_input.text() == ""

        dashboard.update_status(
            {
                "state": "awaiting_approval",
                "recent_tasks": [
                    {"id": "t1", "text": "open setup.exe", "status": "awaiting_approval"},
                    {"id": "t2", "text": "open notepad", "status": "completed"},
                ],
            }
        )
        assert dashboard._state_label.text() == "Awaiting approval"
        assert not dashboard._empty_label.isVisibleTo(dashboard)
        assert dashboard._tasks_list.count() == 2

        from PySide6.QtWidgets import QPushButton

        buttons = dashboard.findChildren(QPushButton)
        approve = next(b for b in buttons if b.objectName() == "taskApproveButton")
        deny = next(b for b in buttons if b.objectName() == "taskDenyButton")
        approve.click()
        deny.click()
        assert approvals == [("t1", True), ("t1", False)]
        dashboard.close()

    def test_offline_banner(self, settings):
        dashboard = DashboardWindow(settings, api_client=None)
        dashboard.set_connection(False, "boom")
        assert dashboard._offline_label.isVisibleTo(dashboard)
        assert "offline" in dashboard._offline_label.text().lower()
        dashboard.set_connection(True)
        assert not dashboard._offline_label.isVisibleTo(dashboard)
        dashboard.close()


class TestSettingsDialogV2:
    def test_size_and_url_changes_emit_signals(self, settings):
        dialog = SettingsDialog(settings)
        sizes: list[int] = []
        urls: list[str] = []
        dialog.icon_size_changed.connect(sizes.append)
        dialog.api_url_changed.connect(urls.append)

        dialog._size_input.setValue(144)
        assert sizes and sizes[-1] == 144
        assert settings.icon_size == 144

        dialog._url_input.setText("not-a-url")
        dialog._on_url_edited()
        assert dialog._url_input.text() == settings.api_url
        assert urls == []

        dialog._url_input.setText("http://127.0.0.1:9000/")
        dialog._on_url_edited()
        assert urls == ["http://127.0.0.1:9000"]
        dialog.close()

    def test_always_on_top_toggle_updates_settings(self, settings):
        dialog = SettingsDialog(settings)
        states: list[bool] = []
        dialog.always_on_top_changed.connect(states.append)
        dialog._always_top.setChecked(False)
        assert settings.always_on_top is False
        assert states == [False]
        dialog.close()

    def test_speak_responses_toggle_updates_settings(self, settings):
        dialog = SettingsDialog(settings)
        states: list[bool] = []
        dialog.speak_responses_changed.connect(states.append)
        assert settings.speak_responses is False
        dialog._speak.setChecked(True)
        assert settings.speak_responses is True
        assert dialog._speak.text() == "Speak Replies: ON"
        assert states == [True]
        dialog.close()


class TestCompanionAppV2:
    def test_status_update_propagates_to_icon_panel_and_dashboard(self, settings):
        companion = CompanionApp(settings)
        companion._icon = VoidIcon(settings)
        companion._panel = QuickCommandPanel(settings)
        companion._dashboard = DashboardWindow(settings, api_client=None)

        companion._on_status_updated(
            {
                "state": "executing",
                "current_task": {"text": "open notepad"},
                "recent_tasks": [],
            }
        )
        assert companion._icon.state() == AgentState.EXECUTING
        assert companion._panel._state_label.text() == "Executing"
        assert "open notepad" in companion._panel._task_label.text()
        assert companion._dashboard._state_label.text() == "Executing"

        companion._on_status_updated({"state": "idle", "current_task": None, "recent_tasks": []})
        assert companion._icon.state() == AgentState.IDLE
        assert companion._panel._task_label.text() == "Ready"

        companion._icon.close()
        companion._panel.close()
        companion._dashboard.close()

    def test_apply_settings_updates_icon(self, settings):
        companion = CompanionApp(settings)
        companion._icon = VoidIcon(settings)
        companion._apply_icon_size(150)
        assert companion._icon.width() == 150
        companion._apply_always_on_top(False)
        assert not (companion._icon.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
        companion._icon.close()

    def test_background_loop_runs_commands_off_the_ui_thread(self, settings):
        companion = CompanionApp(settings)
        done = threading.Event()
        sent: list[str] = []

        async def fake_send(text, source="companion", **kwargs):
            sent.append(text)
            done.set()
            return {"id": "t1", "status": "queued"}

        companion._api.send_command = AsyncMock(side_effect=fake_send)  # type: ignore[method-assign]
        companion._api.get_status = AsyncMock(return_value={"state": "idle"})  # type: ignore[method-assign]
        companion._start_background_loop()
        try:
            companion._on_panel_command("open notepad")
            deadline = time.time() + 5.0
            while not done.is_set() and time.time() < deadline:
                app.processEvents()
                time.sleep(0.02)
            assert sent == ["open notepad"]
            assert companion._last_status is None or isinstance(companion._last_status, dict)
        finally:
            companion.shutdown()

    def test_completion_speaks_summary_when_enabled(self, settings):
        companion = CompanionApp(settings)
        companion._icon = VoidIcon(settings)
        companion._panel = QuickCommandPanel(settings)
        companion._settings.speak_responses = True
        spoken: list[str] = []
        done = threading.Event()

        async def fake_speak(text):
            spoken.append(text)
            done.set()
            return {"ok": True}

        companion._api.speak = AsyncMock(side_effect=fake_speak)  # type: ignore[method-assign]
        companion._start_background_loop()
        try:
            companion._on_status_updated(
                {
                    "state": "completed",
                    "current_task": None,
                    "recent_tasks": [{"id": "t1", "text": "open notepad", "summary": "Opened notepad."}],
                }
            )
            assert done.wait(timeout=5.0)
            assert spoken == ["Opened notepad."]
        finally:
            companion.shutdown()
            companion._icon.close()
            companion._panel.close()

    def test_completion_silent_when_disabled(self, settings):
        companion = CompanionApp(settings)
        companion._icon = VoidIcon(settings)
        companion._panel = QuickCommandPanel(settings)
        companion._api.speak = AsyncMock()  # type: ignore[method-assign]
        companion._on_status_updated(
            {
                "state": "completed",
                "current_task": None,
                "recent_tasks": [{"id": "t1", "text": "open notepad", "summary": "Opened."}],
            }
        )
        companion._api.speak.assert_not_called()
        companion._icon.close()
        companion._panel.close()

    def test_approval_calls_api(self, settings):
        companion = CompanionApp(settings)
        called = threading.Event()

        async def fake_approve(task_id, approved, note=""):
            assert (task_id, approved) == ("t9", True)
            called.set()
            return {"ok": True}

        companion._api.approve_task = AsyncMock(side_effect=fake_approve)  # type: ignore[method-assign]
        companion._start_background_loop()
        try:
            companion._on_approval_requested("t9", True)
            assert called.wait(timeout=5.0)
        finally:
            companion.shutdown()


class TestCompanionIdleOnlyUX:
    """The companion must rest as a single floating mark.

    Regression coverage for the "it opens every screen on launch" complaint:
    startup shows only the icon, single click opens nothing, and double click
    reveals the compact launcher rather than the full dashboard.
    """

    def test_initialize_creates_no_panel_dashboard_or_launcher(self, settings):
        companion = CompanionApp(settings)
        companion._api.health = AsyncMock(return_value={"status": "ok"})  # type: ignore[method-assign]
        companion.initialize()
        try:
            assert companion._icon is not None
            assert companion._panel is None
            assert companion._dashboard is None
            assert companion._launcher is None
            assert companion._icon.isVisible()
        finally:
            companion.shutdown()

    def test_single_click_opens_no_window(self, settings):
        companion = CompanionApp(settings)
        companion._icon = VoidIcon(settings)
        try:
            companion._on_icon_click()
            assert companion._panel is None
            assert companion._dashboard is None
            assert companion._launcher is None
            # The icon briefly pulses to acknowledge the click.
            assert companion._icon.state() == AgentState.LISTENING
        finally:
            companion._icon.close()

    def test_double_click_creates_launcher_not_dashboard(self, settings):
        companion = CompanionApp(settings)
        companion._icon = VoidIcon(settings)
        try:
            companion._on_icon_double_click()
            assert companion._launcher is not None
            assert companion._dashboard is None
            assert companion._panel is None
        finally:
            companion._icon.close()

    def test_launcher_actions_emit_expected_signals(self, settings):
        launcher = LauncherMenu(settings)
        seen: list[str] = []
        launcher.quick_command_requested.connect(lambda: seen.append("quick"))
        launcher.voice_requested.connect(lambda: seen.append("voice"))
        launcher.open_dashboard_requested.connect(lambda: seen.append("dashboard"))
        launcher.open_settings_requested.connect(lambda: seen.append("settings"))
        launcher.hide_requested.connect(lambda: seen.append("hide"))

        by_label = {action.text(): action for action in launcher.actions() if action.text()}
        assert set(by_label) == {
            "Quick Command",
            "Voice Command",
            "Dashboard",
            "Settings",
            "Hide Companion",
        }

        by_label["Quick Command"].trigger()
        by_label["Voice Command"].trigger()
        by_label["Dashboard"].trigger()
        by_label["Settings"].trigger()
        by_label["Hide Companion"].trigger()

        assert seen == ["quick", "voice", "dashboard", "settings", "hide"]
        launcher.close()

    def test_panel_is_created_lazily_on_demand(self, settings):
        companion = CompanionApp(settings)
        companion._icon = VoidIcon(settings)
        try:
            assert companion._panel is None
            companion._show_panel()
            assert companion._panel is not None
            assert companion._panel.isVisibleTo(companion._panel)
        finally:
            companion._icon.close()
            if companion._panel:
                companion._panel.close()

    def test_icon_hint_runs_only_while_idle(self, settings):
        icon = VoidIcon(settings)
        try:
            icon.set_state(AgentState.IDLE)
            assert icon._hint_timer is not None and icon._hint_timer.isActive()

            icon.set_state(AgentState.THINKING)
            assert not icon._hint_timer.isActive()

            icon.set_state(AgentState.IDLE)
            assert icon._hint_timer.isActive()
        finally:
            icon.close()

    def test_tooltip_prompts_double_click(self, settings):
        icon = VoidIcon(settings)
        try:
            assert "double-click" in icon.toolTip().lower()
        finally:
            icon.close()

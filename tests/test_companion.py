"""Tests for the VOID companion positioning and API client."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Set up offscreen Qt before importing companion modules
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QApplication
from void_companion.api_client import VoidApiClient
from void_companion.config import CompanionSettings, load_companion_settings
from void_companion.widgets import QuickCommandPanel, VoidIcon

app = QApplication.instance() or QApplication([])


class TestCompanionConfig:
    @pytest.fixture
    def temp_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "companion.json"
            original = os.environ.get("VOID_COMPANION_CONFIG")
            os.environ["VOID_COMPANION_CONFIG"] = str(path)
            yield path
            if original is not None:
                os.environ["VOID_COMPANION_CONFIG"] = original
            else:
                os.environ.pop("VOID_COMPANION_CONFIG", None)

    def test_default_settings(self, temp_config):
        settings = CompanionSettings.load()
        assert settings.api_url == "http://127.0.0.1:8765"
        assert settings.always_on_top is True
        assert settings.icon_size == 113
        assert settings.position == {"x": 50, "y": 50}
        assert temp_config.is_file()

    def test_settings_persistence(self, temp_config):
        settings = CompanionSettings.load()
        settings.api_url = "http://custom:9999"
        settings.icon_size = 128
        settings.position = {"x": 100, "y": 200}
        settings.save()

        # Reload
        settings2 = CompanionSettings.load()
        assert settings2.api_url == "http://custom:9999"
        assert settings2.icon_size == 128
        assert settings2.position == {"x": 100, "y": 200}

    def test_load_companion_settings_convenience(self, temp_config):
        settings = load_companion_settings()
        assert isinstance(settings, CompanionSettings)


class TestVoidIconPositioning:
    @pytest.fixture
    def icon(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["VOID_COMPANION_CONFIG"] = str(Path(tmp) / "companion.json")
            settings = CompanionSettings.load()
            icon = VoidIcon(settings)
            yield icon
            icon.close()

    def test_initial_size(self, icon):
        assert icon.width() == 113
        assert icon.height() == 113

    def test_state_transitions(self, icon):
        from void_companion.widgets import AgentState

        for state in AgentState:
            icon.set_state(state)
            assert icon.state() == state

    def test_clamp_to_screens_single(self, icon):
        # With one virtual screen at 1536x864 (our test env)
        screens = app.screens()
        assert len(screens) >= 1
        avail = screens[0].availableGeometry()

        # Try to move outside
        icon._clamp_to_screens(QPoint(-100, -100))
        assert icon.x() >= avail.left()
        assert icon.y() >= avail.top()

        icon._clamp_to_screens(QPoint(avail.right() + 100, avail.bottom() + 100))
        assert icon.x() + icon.width() <= avail.right()
        assert icon.y() + icon.height() <= avail.bottom()

    def test_settings_position_save_on_drag(self, icon):
        from PySide6.QtCore import QPointF
        from void_companion.widgets import Qt

        # Move icon to a known position first
        icon.move(200, 200)
        start_global = QPoint(200, 200)
        icon._drag_start = start_global - icon.frameGeometry().topLeft()

        # Create a proper mock that returns a QPointF with toPoint()
        mock_event = MagicMock()
        mock_event.globalPosition.return_value = QPointF(300, 300)
        mock_event.buttons.return_value = Qt.MouseButton.LeftButton
        mock_event.accept = MagicMock()

        icon.mouseMoveEvent(mock_event)
        # Settings should be updated to the new position (300, 300)
        settings = icon._settings
        assert settings.position["x"] == 300
        assert settings.position["y"] == 300


class TestQuickCommandPanel:
    @pytest.fixture
    def panel(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["VOID_COMPANION_CONFIG"] = str(Path(tmp) / "companion.json")
            settings = CompanionSettings.load()
            panel = QuickCommandPanel(settings)
            yield panel
            panel.close()

    def test_default_size(self, panel):
        assert panel.width() == 340

    def test_signal_emission(self, panel):
        commands = []
        panel.command_submitted.connect(lambda t: commands.append(t))
        panel._input.setText("test command")
        panel._on_send()
        assert commands == ["test command"]

    def test_expand_signal(self, panel):
        expanded = []
        panel.expand_requested.connect(lambda: expanded.append(True))
        panel._expand_btn.click()
        assert expanded == [True]


class TestApiClient:
    @pytest.mark.asyncio
    async def test_health_check(self):
        client = VoidApiClient("http://localhost:8765")
        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json = MagicMock(return_value={"status": "ok"})
        mock_resp.headers = {"content-type": "application/json"}

        with patch.object(client._client, "get", AsyncMock(return_value=mock_resp)):
            result = await client.health()
            assert result == {"status": "ok"}
        await client.close()

    @pytest.mark.asyncio
    async def test_send_command(self):
        client = VoidApiClient("http://localhost:8765")
        mock_resp = MagicMock()
        mock_resp.raise_for_status = MagicMock()
        mock_resp.json = MagicMock(return_value={"id": "abc", "status": "queued"})
        mock_resp.headers = {"content-type": "application/json"}

        with patch.object(client._client, "post", AsyncMock(return_value=mock_resp)):
            result = await client.send_command("test")
            assert result["id"] == "abc"
        await client.close()

    @pytest.mark.asyncio
    async def test_api_error_handling(self):
        client = VoidApiClient("http://localhost:8765")
        import httpx

        # Create a real httpx.Response that will raise on raise_for_status
        mock_resp = httpx.Response(
            status_code=400,
            json={"detail": "Invalid input"},
            request=httpx.Request("POST", "http://localhost:8765/api/v1/command"),
        )

        async def mock_post(*args, **kwargs):
            # Calling raise_for_status on this response will raise
            mock_resp.raise_for_status()
            return mock_resp

        with patch.object(client._client, "post", mock_post):
            with pytest.raises(Exception) as exc_info:
                await client.send_command("test")
            assert "400" in str(exc_info.value) or "Invalid input" in str(exc_info.value)
        await client.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

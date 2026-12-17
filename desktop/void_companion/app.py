"""VOID floating desktop companion application entry point."""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import sys
import threading
import wave

from PySide6.QtCore import QCoreApplication, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QSystemTrayIcon

from .api_client import ApiError, VoidApiClient
from .config import COMPANION_VERSION, CompanionSettings, load_companion_settings, resolve_api_token
from .widgets import (
    AgentState,
    DashboardWindow,
    LauncherMenu,
    QuickCommandPanel,
    SettingsDialog,
    TrayMenu,
    VoidIcon,
)

logger = logging.getLogger("void.companion")


class CompanionApp(QObject):
    """Main application controller coordinating all companion components."""

    status_updated = Signal(dict)
    connection_changed = Signal(bool, str)
    icon_state_requested = Signal(object)

    def __init__(self, settings: CompanionSettings) -> None:
        super().__init__()
        self._settings = settings
        self._api = VoidApiClient(settings.api_url, token=resolve_api_token(settings))

        # Core UI components. Only the icon exists at startup; every other
        # surface is created lazily when the user asks for it.
        self._icon: VoidIcon | None = None
        self._panel: QuickCommandPanel | None = None
        self._dashboard: DashboardWindow | None = None
        self._launcher: LauncherMenu | None = None
        self._tray: QSystemTrayIcon | None = None
        self._tray_menu: TrayMenu | None = None

        # State
        self._visible = True
        self._last_status: dict | None = None
        self._last_state: AgentState = AgentState.IDLE
        self._online: bool | None = None

        # Background asyncio event loop for VoidApiClient calls (single long-lived loop)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread: threading.Thread | None = None

        # Timers
        self._status_timer = QTimer(self)
        self._status_timer.setInterval(1000)
        self._status_timer.timeout.connect(self._poll_status)

        self._reconnect_timer = QTimer(self)
        self._reconnect_timer.setInterval(5000)
        self._reconnect_timer.timeout.connect(self._try_connect)
        self._reconnect_timer.setSingleShot(False)

        self._completion_timer: QTimer | None = None

    # -------------------------------------------------------------------- init
    def initialize(self) -> None:
        """Create the floating icon and start the background services.

        Nothing else is shown. The companion rests as a single floating mark
        on the desktop until the user double-clicks it.
        """
        self._create_icon()
        self._create_tray()
        self._connect_signals()

        # Position and show
        pos = self._settings.position
        self._icon.move(pos.get("x", 50), pos.get("y", 50))
        self._icon.show()
        self._icon.start_hint()

        # Start background asyncio loop for API calls
        self._start_background_loop()

        # Start polling
        self._try_connect()
        self._status_timer.start()

    def shutdown(self) -> None:
        """Clean shutdown of all components."""
        self._status_timer.stop()
        self._reconnect_timer.stop()
        if self._completion_timer:
            self._completion_timer.stop()
        if self._api and self._loop and self._loop.is_running():
            with contextlib.suppress(Exception):
                self.run_async(self._api.close()).result(timeout=2.0)
        if self._icon:
            self._icon.close()
        if self._panel:
            self._panel.close()
        if self._dashboard:
            self._dashboard.close()
        if self._launcher:
            self._launcher.close()
        if self._tray:
            self._tray.hide()

        # Stop background asyncio loop
        if self._loop:
            with contextlib.suppress(RuntimeError):
                self._loop.call_soon_threadsafe(self._loop.stop)
        if self._loop_thread and self._loop_thread.is_alive():
            self._loop_thread.join(timeout=3.0)

    def _start_background_loop(self) -> None:
        """Start a single long-lived asyncio event loop on a background thread."""

        def _run():
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            self._loop.run_forever()

        self._loop_thread = threading.Thread(target=_run, name="void-api-loop", daemon=True)
        self._loop_thread.start()

        for _ in range(100):
            if self._loop is not None and self._loop.is_running():
                break
            threading.Event().wait(0.01)

    def run_async(self, coro) -> asyncio.Future:
        """Schedule a coroutine on the background event loop and return its future."""
        if self._loop is None or not self._loop.is_running():
            raise RuntimeError("Background event loop is not running")
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    # ---------------------------------------------------------------- creation
    def _create_icon(self) -> None:
        self._icon = VoidIcon(self._settings)

    def _ensure_panel(self) -> QuickCommandPanel:
        """Create the quick command panel on first use."""
        if self._panel is None:
            self._panel = QuickCommandPanel(self._settings)
            self._panel.command_submitted.connect(self._on_panel_command)
            self._panel.expand_requested.connect(self._show_dashboard)
            self._panel.voice_requested.connect(self._on_voice_request)
        return self._panel

    def _ensure_launcher(self) -> LauncherMenu:
        """Create the double-click launcher on first use."""
        if self._launcher is None:
            self._launcher = LauncherMenu(self._settings)
            self._launcher.quick_command_requested.connect(self._show_panel)
            self._launcher.voice_requested.connect(self._on_voice_request)
            self._launcher.open_dashboard_requested.connect(self._show_dashboard)
            self._launcher.open_settings_requested.connect(self._show_settings)
            self._launcher.hide_requested.connect(self._hide_companion)
        return self._launcher

    def _create_tray(self) -> None:
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return

        self._tray_menu = TrayMenu()
        self._tray = QSystemTrayIcon(self._make_tray_icon())
        self._tray.setContextMenu(self._tray_menu)
        self._tray.setToolTip("VOID — Autonomous Intelligence")
        self._tray.activated.connect(self._on_tray_activated)

        # Build menu
        self._tray_menu.add_action("Quick Command", self._show_panel)
        self._tray_menu.add_action("Voice Command", self._on_voice_request)
        self._tray_menu.add_action("Dashboard", self._show_dashboard)
        self._tray_menu.addSeparator()
        self._tray_menu.add_action("Show Companion", self._show_companion)
        self._tray_menu.add_action("Hide Companion", self._hide_companion)
        self._tray_menu.addSeparator()
        self._tray_menu.add_action("Settings", self._show_settings)
        self._tray_menu.addSeparator()
        self._tray_menu.add_action("Exit VOID", self._exit_application)

        self._tray.show()

    def _make_tray_icon(self) -> QIcon:
        """Create a tray icon from the logo."""
        size = 32
        pix = QPixmap(size, size)
        pix.fill(Qt.GlobalColor.transparent)

        painter = QPainter(pix)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QBrush(QColor("#121214")))
        painter.setPen(QPen(QColor("#c92a1e"), 1.5))
        painter.drawEllipse(2, 2, size - 4, size - 4)
        font = painter.font()
        font.setPointSize(max(8, size // 3))
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor("#ff7b70"))
        painter.drawText(pix.rect(), Qt.AlignmentFlag.AlignCenter, "V")
        painter.end()
        return QIcon(pix)

    # ---------------------------------------------------------------- signals
    def _connect_signals(self) -> None:
        assert self._icon

        self._icon.clicked.connect(self._on_icon_click)
        self._icon.double_clicked.connect(self._on_icon_double_click)
        self._icon.right_clicked.connect(self._on_icon_right_click)

        self.status_updated.connect(self._on_status_updated)
        self.connection_changed.connect(self._on_connection_changed)
        self.icon_state_requested.connect(self._on_icon_state_requested)

    # ---------------------------------------------------------------- api polling
    def _try_connect(self) -> None:
        async def _check():
            try:
                await self._api.health()
                self.connection_changed.emit(True, "")
                self._poll_status()
            except Exception as exc:  # noqa: BLE001 - offline state is reported to the UI
                self.connection_changed.emit(False, str(exc))

        with contextlib.suppress(RuntimeError):
            self.run_async(_check())

    def _poll_status(self) -> None:
        async def _fetch():
            try:
                status = await self._api.get_status()
                self.connection_changed.emit(True, "")
                self.status_updated.emit(status)
            except Exception as exc:  # noqa: BLE001 - offline state is reported to the UI
                self.connection_changed.emit(False, str(exc))

        with contextlib.suppress(RuntimeError):
            self.run_async(_fetch())

    def _on_connection_changed(self, online: bool, detail: str) -> None:
        self._online = bool(online)
        if online:
            if self._reconnect_timer.isActive():
                self._reconnect_timer.stop()
        elif not self._reconnect_timer.isActive():
            self._reconnect_timer.start()
        if self._panel:
            self._panel.set_connection(online, detail)
        if self._dashboard:
            self._dashboard.set_connection(online, detail)

    # ---------------------------------------------------------------- icon handlers
    def _on_icon_state_requested(self, state: object) -> None:
        if self._icon and isinstance(state, AgentState):
            self._icon.set_state(state)

    def _on_icon_click(self) -> None:
        """Single click → brief visual pulse on the icon (no panel).

        This gives immediate feedback that the icon is alive and the
        companion is responsive, without opening any window.
        """
        if self._icon:
            # A gentle "I'm here" pulse without leaving the idle state.
            self._icon.set_state(AgentState.LISTENING)
            QTimer.singleShot(180, lambda: self._icon.set_state(AgentState.IDLE))

    def _on_icon_double_click(self) -> None:
        """Double click → open the launcher menu at the icon position."""
        self._show_launcher()

    def _on_icon_right_click(self, global_pos) -> None:
        """Right click → context menu at cursor."""
        menu = TrayMenu(self._icon)
        menu.add_action("Quick Command", self._show_panel)
        menu.add_action("Voice Command", self._on_voice_request)
        menu.addSeparator()
        menu.add_action("Dashboard", self._show_dashboard)
        menu.addSeparator()
        menu.add_action("Settings", self._show_settings)
        menu.add_action("Hide Companion", self._hide_companion)
        menu.addSeparator()
        menu.add_action("Exit VOID", self._exit_application)
        menu.exec(global_pos)

    # ---------------------------------------------------------------- panel handlers
    def _on_panel_command(self, text: str) -> None:
        if text == "__quick_command__":
            self._show_panel()
            return
        if text == "__hide_companion__":
            self._hide_companion()
            return

        async def _send():
            try:
                await self._api.send_command(text)
                self._poll_status()
            except ApiError as exc:
                self.connection_changed.emit(False, str(exc))
            except Exception as exc:  # noqa: BLE001
                self.connection_changed.emit(False, str(exc))

        with contextlib.suppress(RuntimeError):
            self.run_async(_send())

    def _on_approval_requested(self, task_id: str, approved: bool) -> None:
        async def _decide():
            try:
                await self._api.approve_task(task_id, approved)
            except Exception as exc:  # noqa: BLE001
                self.connection_changed.emit(False, str(exc))

        with contextlib.suppress(RuntimeError):
            self.run_async(_decide())

    def _on_voice_request(self) -> None:
        """Capture microphone audio and transcribe it via the backend voice API."""

        async def _voice_flow():
            try:
                await self._api.set_listening(True)
                self.icon_state_requested.emit(AgentState.LISTENING)
                audio_bytes = await asyncio.to_thread(self._record_audio)
                if not audio_bytes:
                    return
                result = await self._api.transcribe(audio_bytes)
                text = result.get("text", "").strip()
                if text:
                    await self._api.send_command(text, source="voice")
            except Exception as exc:  # noqa: BLE001
                logger.warning("Voice request failed: %s", exc)
                self.connection_changed.emit(False, str(exc))
            finally:
                with contextlib.suppress(Exception):
                    await self._api.set_listening(False)
                self.icon_state_requested.emit(AgentState.IDLE)

        with contextlib.suppress(RuntimeError):
            self.run_async(_voice_flow())

    def _record_audio(self, duration_seconds: float = 5.0, sample_rate: int = 16000) -> bytes:
        """Record mono WAV audio from the default microphone."""
        try:
            import sounddevice as sd
        except ImportError:
            logger.warning("sounddevice not available; voice capture disabled")
            return b""

        recording = sd.rec(
            int(duration_seconds * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype="int16",
        )
        sd.wait()

        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(recording.tobytes())
        return buffer.getvalue()

    # ---------------------------------------------------------------- tray handlers
    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            self._show_dashboard()

    def _show_companion(self) -> None:
        if self._icon and not self._visible:
            self._icon.show()
            self._visible = True

    def _hide_companion(self) -> None:
        if self._icon and self._visible:
            self._icon.hide()
            self._visible = False

    # ---------------------------------------------------------------- panel / launcher
    def _show_panel(self) -> None:
        if self._panel is None:
            self._ensure_panel()
        if self._icon:
            self._panel.show_at(self._icon.mapToGlobal(self._icon.rect().center()))

    def _show_launcher(self) -> None:
        """Show the launcher menu at the icon position.

        Uses ``popup()`` rather than ``exec()`` so the call returns
        immediately and the menu does not block the event loop.
        """
        launcher = self._ensure_launcher()
        if self._icon:
            pos = self._icon.mapToGlobal(self._icon.rect().bottomLeft())
            launcher.popup(pos)

    def _check_agent_status(self) -> None:
        """Fetch and log the current agent status from the backend."""

        async def _fetch():
            try:
                status = await self._api.get_status()
                logger.info("Agent status: %s", status.get("state"))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not check agent status: %s", exc)

        with contextlib.suppress(RuntimeError):
            self.run_async(_fetch())

    def _show_dashboard(self) -> None:
        if not self._dashboard:
            self._dashboard = DashboardWindow(self._settings, self._api)
            self._dashboard.finished.connect(self._on_dashboard_closed)
            self._dashboard.command_submitted.connect(self._on_panel_command)
            self._dashboard.approval_requested.connect(self._on_approval_requested)
            if self._online is not None:
                self._dashboard.set_connection(self._online, "")
        self._dashboard.show()
        self._dashboard.raise_()
        self._dashboard.activateWindow()
        if self._last_status:
            self._dashboard.update_status(self._last_status)

    def _on_dashboard_closed(self) -> None:
        self._dashboard = None

    def _show_settings(self) -> None:
        dlg = SettingsDialog(self._settings)
        dlg.icon_size_changed.connect(self._apply_icon_size)
        dlg.always_on_top_changed.connect(self._apply_always_on_top)
        dlg.api_url_changed.connect(self._apply_api_url)
        dlg.exec()

    def _apply_icon_size(self, size: int) -> None:
        if self._icon:
            self._icon.set_icon_size(size)

    def _apply_always_on_top(self, enabled: bool) -> None:
        if self._icon:
            self._icon.apply_always_on_top(enabled)

    def _apply_api_url(self, url: str) -> None:
        self._api.set_base_url(url)
        self._online = None
        self._try_connect()

    def _pause_agent(self) -> None:
        with contextlib.suppress(RuntimeError):
            self.run_async(self._api.pause_agent())

    def _resume_agent(self) -> None:
        with contextlib.suppress(RuntimeError):
            self.run_async(self._api.resume_agent())

    def _exit_application(self) -> None:
        QCoreApplication.instance().quit()

    # ---------------------------------------------------------------- status sync
    def _on_status_updated(self, data: dict) -> None:
        self._last_status = data
        state_str = str(data.get("state", "idle"))
        try:
            state = AgentState(state_str)
        except ValueError:
            state = AgentState.IDLE

        # Update icon state
        if self._icon:
            self._icon.set_state(state)

            # Show the completion check briefly once, not on every poll.
            if state == AgentState.COMPLETED and self._last_state != AgentState.COMPLETED:
                if self._settings.speak_responses:
                    self._speak_completion(data)
                if self._completion_timer:
                    self._completion_timer.stop()
                self._completion_timer = QTimer(self._icon)
                self._completion_timer.setSingleShot(True)
                self._completion_timer.setInterval(int(self._settings.completion_display_seconds * 1000))
                self._completion_timer.timeout.connect(lambda: self._icon.set_state(AgentState.IDLE))
                self._completion_timer.start()
        self._last_state = state

        # Update panel
        if self._panel:
            self._panel.set_state_text(state_str)
            task = data.get("current_task")
            if state == AgentState.AWAITING_APPROVAL:
                self._panel.set_task_text("Waiting for your approval in the dashboard")
            elif task:
                self._panel.set_task_text(f"Running: {task['text'][:60]}")
            elif state == AgentState.IDLE:
                self._panel.set_task_text("Ready")
            else:
                self._panel.set_task_text(state.label)

        # Update dashboard
        if self._dashboard:
            self._dashboard.update_status(data)

    def _speak_completion(self, data: dict) -> None:
        """Read the latest completed task summary aloud through the backend."""
        recent = data.get("recent_tasks") or []
        summary = ""
        if recent and isinstance(recent[0], dict):
            summary = str(recent[0].get("summary") or recent[0].get("text") or "").strip()
        if not summary:
            summary = "Task completed"

        async def _speak() -> None:
            try:
                await self._api.speak(summary[:2000])
            except Exception as exc:  # noqa: BLE001 - TTS failures are non-fatal
                logger.debug("Text-to-speech request failed: %s", exc)

        with contextlib.suppress(RuntimeError):
            self.run_async(_speak())


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    QCoreApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QCoreApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    app.setApplicationName("VOID Companion")
    app.setApplicationVersion(COMPANION_VERSION)
    app.setOrganizationName("VOID")

    settings = load_companion_settings()

    companion = CompanionApp(settings)
    companion.initialize()

    ret = app.exec()

    companion.shutdown()
    return ret


if __name__ == "__main__":
    sys.exit(main())

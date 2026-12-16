"""VOID floating desktop companion application entry point."""

from __future__ import annotations

import asyncio
import contextlib
import io
import sys
import threading
import wave

from PySide6.QtCore import QCoreApplication, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import QApplication, QSystemTrayIcon

from .api_client import VoidApiClient
from .config import CompanionSettings, load_companion_settings
from .widgets import (
    AgentState,
    DashboardWindow,
    QuickCommandPanel,
    SettingsDialog,
    TrayMenu,
    VoidIcon,
)


class CompanionApp(QObject):
    """Main application controller coordinating all companion components."""

    status_updated = Signal(dict)

    def __init__(self, settings: CompanionSettings) -> None:
        super().__init__()
        self._settings = settings
        self._api = VoidApiClient(settings.api_url)

        # Core UI components
        self._icon: VoidIcon | None = None
        self._panel: QuickCommandPanel | None = None
        self._dashboard: DashboardWindow | None = None
        self._tray: QSystemTrayIcon | None = None
        self._tray_menu: TrayMenu | None = None

        # State
        self._visible = True
        self._last_status: dict | None = None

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
        """Create all UI components and show the icon."""
        self._create_icon()
        self._create_panel()
        self._create_tray()
        self._connect_signals()

        # Position and show
        pos = self._settings.position
        self._icon.move(pos.get("x", 50), pos.get("y", 50))
        self._icon.show()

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
            self.run_async(self._api.close())
        if self._icon:
            self._icon.close()
        if self._panel:
            self._panel.close()
        if self._dashboard:
            self._dashboard.close()
        if self._tray:
            self._tray.hide()

        # Stop background asyncio loop
        if self._loop:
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

        # Wait until the loop is running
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

    def _create_panel(self) -> None:
        self._panel = QuickCommandPanel(self._settings)
        # Position initially off-screen; will be repositioned on show
        self._panel.hide()

    def _create_tray(self) -> None:
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return

        self._tray_menu = TrayMenu()
        self._tray = QSystemTrayIcon(self._make_tray_icon())
        self._tray.setContextMenu(self._tray_menu)
        self._tray.setToolTip("VOID — Autonomous Intelligence")
        self._tray.activated.connect(self._on_tray_activated)

        # Build menu
        self._tray_menu.add_action("Open VOID", self._show_dashboard)
        self._tray_menu.add_action("Quick Command", self._show_panel)
        self._tray_menu.add_action("Voice Command", self._on_voice_request)
        self._tray_menu.add_action("Check Agent Status", self._check_agent_status)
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
        painter = QPixmap.Painter(pix)  # type: ignore
        painter.setRenderHint(QPixmap.Painter.RenderHint.Antialiasing)  # type: ignore
        painter.end()
        # Fallback: draw a simple VOID mark
        pix = QPixmap(size, size)
        pix.fill(Qt.GlobalColor.transparent)
        from PySide6.QtGui import QBrush, QColor, QPainter, QPen

        painter = QPainter(pix)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QBrush(QColor("#0a0303")))
        painter.setPen(QPen(QColor("#cc1100"), 1.5))
        painter.drawEllipse(2, 2, size - 4, size - 4)
        font = painter.font()
        font.setPointSize(max(8, size // 3))
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor("#cc1100"))
        painter.drawText(pix.rect(), Qt.AlignmentFlag.AlignCenter, "V")
        painter.end()
        return QIcon(pix)

    # ---------------------------------------------------------------- signals
    def _connect_signals(self) -> None:
        assert self._icon
        assert self._panel

        self._icon.clicked.connect(self._on_icon_click)
        self._icon.double_clicked.connect(self._on_icon_double_click)
        self._icon.right_clicked.connect(self._on_icon_right_click)

        self._panel.command_submitted.connect(self._on_panel_command)
        self._panel.expand_requested.connect(self._show_dashboard)
        self._panel.voice_requested.connect(self._on_voice_request)

        self.status_updated.connect(self._on_status_updated)

    # ---------------------------------------------------------------- api polling
    def _try_connect(self) -> None:
        async def _check():
            try:
                await self._api.health()
                self._reconnect_timer.stop()
                self._poll_status()
            except Exception:
                pass

        self.run_async(_check())

    def _poll_status(self) -> None:
        async def _fetch():
            try:
                status = await self._api.get_status()
                self.status_updated.emit(status)
            except Exception:
                if not self._reconnect_timer.isActive():
                    self._reconnect_timer.start()

        self.run_async(_fetch())

    # ---------------------------------------------------------------- icon handlers
    def _on_icon_click(self) -> None:
        """Single click → show quick command panel."""
        if self._panel and self._icon:
            self._panel.show_at(self._icon.mapToGlobal(self._icon.rect().center()))

    def _on_icon_double_click(self) -> None:
        """Double click → open full dashboard."""
        self._show_dashboard()

    def _on_icon_right_click(self, global_pos) -> None:
        """Right click → context menu at cursor."""
        menu = TrayMenu(self._icon)
        menu.add_action("Open VOID", self._show_dashboard)
        menu.add_action("Quick Command", self._show_panel)
        menu.addSeparator()
        menu.add_action("Pause Agent", self._pause_agent)
        menu.add_action("Resume Agent", self._resume_agent)
        menu.addSeparator()
        menu.add_action("Settings", self._show_settings)
        menu.add_action("Hide Companion", self._hide_companion)
        menu.addSeparator()
        menu.add_action("Exit VOID", self._exit_application)
        menu.exec(global_pos)

    # ---------------------------------------------------------------- panel handlers
    def _on_panel_command(self, text: str) -> None:
        async def _send():
            try:
                await self._api.send_command(text)
            except Exception as exc:
                print(f"Command failed: {exc}")

        self.run_async(_send())

    def _on_voice_request(self) -> None:
        """Capture microphone audio and transcribe it via the backend voice API."""

        async def _voice_flow():
            try:
                await self._api.set_listening(True)
                if self._icon:
                    self._icon.set_state(AgentState.LISTENING)
                audio_bytes = self._record_audio()
                result = await self._api.transcribe(audio_bytes)
                text = result.get("text", "").strip()
                if text:
                    await self._api.send_command(text, source="voice")
            except Exception as exc:
                print(f"Voice request failed: {exc}")
            finally:
                with contextlib.suppress(Exception):
                    await self._api.set_listening(False)
                if self._icon:
                    self._icon.set_state(AgentState.IDLE)

        self.run_async(_voice_flow())

    def _record_audio(self, duration_seconds: float = 5.0, sample_rate: int = 16000) -> bytes:
        """Record mono WAV audio from the default microphone."""
        try:
            import sounddevice as sd
        except ImportError:
            print("sounddevice not available; voice capture disabled")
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

    def _show_panel(self) -> None:
        if self._panel and self._icon:
            self._panel.show_at(self._icon.mapToGlobal(self._icon.rect().center()))

    def _check_agent_status(self) -> None:
        """Fetch and log the current agent status from the backend."""

        async def _fetch():
            try:
                status = await self._api.get_status()
                print(f"Agent status: {status.get('state')} — {status.get('current_task') or 'idle'}")
            except Exception as exc:
                print(f"Could not check agent status: {exc}")

        self.run_async(_fetch())

    def _show_dashboard(self) -> None:
        if not self._dashboard:
            self._dashboard = DashboardWindow(self._settings, self._api)
            self._dashboard.finished.connect(self._on_dashboard_closed)
        self._dashboard.show()
        self._dashboard.raise_()
        self._dashboard.activateWindow()

    def _on_dashboard_closed(self) -> None:
        self._dashboard = None

    def _show_settings(self) -> None:
        dlg = SettingsDialog(self._settings, self._icon)
        dlg.exec()

    def _pause_agent(self) -> None:
        self.run_async(self._api.pause_agent())

    def _resume_agent(self) -> None:
        self.run_async(self._api.resume_agent())

    def _exit_application(self) -> None:
        QCoreApplication.instance().quit()

    # ---------------------------------------------------------------- status sync
    def _on_status_updated(self, data: dict) -> None:
        self._last_status = data
        state_str = data.get("state", "idle")
        try:
            state = AgentState(state_str)
        except ValueError:
            state = AgentState.IDLE

        # Update icon state
        if self._icon:
            self._icon.set_state(state)

            # Handle completion animation
            if state == AgentState.COMPLETED:
                if self._completion_timer:
                    self._completion_timer.stop()
                self._completion_timer = QTimer(self._icon)
                self._completion_timer.setSingleShot(True)
                self._completion_timer.setInterval(int(self._settings.completion_display_seconds * 1000))
                self._completion_timer.timeout.connect(lambda: self._icon.set_state(AgentState.IDLE))
                self._completion_timer.start()

        # Update panel
        if self._panel:
            task = data.get("current_task")
            if task:
                self._panel.set_task_text(f"Running: {task['text'][:60]}")
            else:
                self._panel.set_task_text("Idle")

        # Update dashboard
        if self._dashboard:
            self._dashboard.update_status(data)


def main() -> int:
    # Enable high DPI scaling
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    QCoreApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QCoreApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    app.setApplicationName("VOID Companion")
    app.setApplicationVersion("0.1.0")
    app.setOrganizationName("VOID")

    # Load settings
    settings = load_companion_settings()

    # Create and initialize companion
    companion = CompanionApp(settings)
    companion.initialize()

    # Run event loop
    ret = app.exec()

    # Cleanup
    companion.shutdown()
    return ret


if __name__ == "__main__":
    sys.exit(main())

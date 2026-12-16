"""VOID floating desktop companion application entry point."""

from __future__ import annotations

import sys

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

        # Start polling
        self._try_connect()
        self._status_timer.start()

    def shutdown(self) -> None:
        """Clean shutdown of all components."""
        self._status_timer.stop()
        self._reconnect_timer.stop()
        if self._completion_timer:
            self._completion_timer.stop()
        if self._api:
            import asyncio

            asyncio.run_coroutine_threadsafe(self._api.close(), asyncio.new_event_loop())
        if self._icon:
            self._icon.close()
        if self._panel:
            self._panel.close()
        if self._dashboard:
            self._dashboard.close()
        if self._tray:
            self._tray.hide()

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
        import asyncio

        async def _check():
            try:
                await self._api.health()
                self._reconnect_timer.stop()
                self._poll_status()
            except Exception:
                pass

        asyncio.run_coroutine_threadsafe(_check(), asyncio.new_event_loop())

    def _poll_status(self) -> None:
        import asyncio

        async def _fetch():
            try:
                status = await self._api.get_status()
                self.status_updated.emit(status)
            except Exception:
                if not self._reconnect_timer.isActive():
                    self._reconnect_timer.start()

        asyncio.run_coroutine_threadsafe(_fetch(), asyncio.new_event_loop())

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
        import asyncio

        async def _send():
            try:
                await self._api.send_command(text)
            except Exception as exc:
                print(f"Command failed: {exc}")

        asyncio.run_coroutine_threadsafe(_send(), asyncio.new_event_loop())

    def _on_voice_request(self) -> None:
        # TODO: implement microphone capture and send to /api/v1/voice/transcribe
        print("Voice request - not yet implemented")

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
        import asyncio

        asyncio.run_coroutine_threadsafe(self._api.pause_agent(), asyncio.new_event_loop())

    def _resume_agent(self) -> None:
        import asyncio

        asyncio.run_coroutine_threadsafe(self._api.resume_agent(), asyncio.new_event_loop())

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
                self._completion_timer.setInterval(
                    int(self._settings.get("completion_display_seconds", 2) * 1000)
                )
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

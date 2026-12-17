"""VOID companion design tokens and shared Qt stylesheets.

One neutral dark palette plus a single brand accent (VOID red). Every widget
pulls colours, radii, spacing and type sizes from here so the companion looks
consistent and can be restyled from a single file.
"""

from __future__ import annotations

# ----------------------------------------------------------------- palette
BG = "#0b0b0c"
SURFACE = "#121214"
SURFACE_RAISED = "#1a1a1d"
SURFACE_INPUT = "#161619"
BORDER = "#2a2a2f"
BORDER_STRONG = "#3d3d45"

TEXT = "#f4f4f5"
TEXT_MUTED = "#a1a1aa"
TEXT_FAINT = "#71717a"

ACCENT = "#c92a1e"
ACCENT_HOVER = "#dc3426"
ACCENT_PRESSED = "#a82217"
ACCENT_TEXT = "#ff7b70"
ACCENT_SOFT = "#2a1310"

SUCCESS = "#3fb950"
SUCCESS_TEXT = "#56d364"
WARNING = "#d29922"
WARNING_TEXT = "#e3b341"
DANGER = "#f85149"
DANGER_SOFT = "#2b1413"

# ------------------------------------------------------------------- type
FONT_FAMILY = '"Segoe UI Variable Text", "Segoe UI", sans-serif'
FONT_MONO = '"Cascadia Mono", "Consolas", monospace'
SIZE_XS = "11px"
SIZE_SM = "12px"
SIZE_MD = "14px"
SIZE_LG = "16px"
SIZE_XL = "20px"

# ---------------------------------------------------------------- spacing
SPACE_1 = 4
SPACE_2 = 8
SPACE_3 = 12
SPACE_4 = 16
SPACE_6 = 24

RADIUS_SM = 6
RADIUS_MD = 10
RADIUS_LG = 14

# Status colors used by panels, dashboards and the icon.
STATE_COLORS: dict[str, str] = {
    "idle": TEXT_MUTED,
    "listening": ACCENT_TEXT,
    "thinking": ACCENT_TEXT,
    "planning": ACCENT_TEXT,
    "observing": ACCENT_TEXT,
    "executing": WARNING_TEXT,
    "verifying": WARNING_TEXT,
    "awaiting_approval": WARNING_TEXT,
    "paused": TEXT_FAINT,
    "completed": SUCCESS_TEXT,
    "failed": DANGER,
    "error": DANGER,
}

STATUS_COLORS: dict[str, str] = {
    "queued": TEXT_MUTED,
    "running": WARNING_TEXT,
    "awaiting_approval": WARNING_TEXT,
    "paused": TEXT_FAINT,
    "completed": SUCCESS_TEXT,
    "failed": DANGER,
    "cancelled": TEXT_FAINT,
}


def state_color(state: str) -> str:
    return STATE_COLORS.get((state or "").lower(), TEXT_MUTED)


def status_color(status: str) -> str:
    return STATUS_COLORS.get((status or "").lower(), TEXT_MUTED)


def _base() -> str:
    return f"""
    * {{
        font-family: {FONT_FAMILY};
        color: {TEXT};
        outline: none;
    }}
    QToolTip {{
        background: {SURFACE_RAISED};
        color: {TEXT};
        border: 1px solid {BORDER_STRONG};
        padding: 6px 8px;
        font-size: {SIZE_SM};
    }}
    """


def menu_qss() -> str:
    return (
        _base()
        + f"""
    QMenu {{
        background: {SURFACE};
        border: 1px solid {BORDER_STRONG};
        border-radius: {RADIUS_MD}px;
        padding: {SPACE_1 + 2}px;
    }}
    QMenu::item {{
        padding: 8px 20px;
        color: {TEXT};
        border-radius: {RADIUS_SM}px;
        font-size: {SIZE_MD};
    }}
    QMenu::item:selected {{
        background: {SURFACE_RAISED};
        color: {TEXT};
    }}
    QMenu::item:disabled {{
        color: {TEXT_FAINT};
    }}
    QMenu::separator {{
        height: 1px;
        background: {BORDER};
        margin: 6px 12px;
    }}
    """
    )


def panel_qss() -> str:
    return (
        _base()
        + f"""
    QFrame#panelContainer {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: {RADIUS_LG}px;
    }}
    QLabel#panelTitle {{
        color: {TEXT};
        font-size: {SIZE_MD};
        font-weight: 700;
        letter-spacing: 2px;
    }}
    QLabel#panelStatus {{
        color: {TEXT_MUTED};
        font-size: {SIZE_XS};
    }}
    QLabel#panelTask {{
        color: {TEXT_MUTED};
        font-size: {SIZE_SM};
    }}
    QLabel#panelConnection {{
        color: {WARNING_TEXT};
        font-size: {SIZE_XS};
    }}
    QPushButton#panelGhostButton {{
        background: transparent;
        color: {TEXT_MUTED};
        border: 1px solid {BORDER};
        border-radius: {RADIUS_SM}px;
        padding: 5px 10px;
        font-size: {SIZE_XS};
        min-height: 18px;
    }}
    QPushButton#panelGhostButton:hover {{
        color: {TEXT};
        border-color: {BORDER_STRONG};
        background: {SURFACE_RAISED};
    }}
    QPushButton#panelGhostButton:pressed {{
        background: {SURFACE_INPUT};
    }}
    QPushButton#panelGhostButton:focus {{
        border-color: {ACCENT_TEXT};
    }}
    QLineEdit#panelInput {{
        background: {SURFACE_INPUT};
        border: 1px solid {BORDER};
        border-radius: {RADIUS_MD - 2}px;
        padding: 9px 12px;
        color: {TEXT};
        font-size: {SIZE_MD};
        selection-background-color: {ACCENT};
        min-height: 20px;
    }}
    QLineEdit#panelInput:focus {{
        border-color: {ACCENT_TEXT};
    }}
    QLineEdit#panelInput:disabled {{
        color: {TEXT_FAINT};
    }}
    QPushButton#panelIconButton {{
        background: {SURFACE_RAISED};
        border: 1px solid {BORDER};
        border-radius: {RADIUS_MD - 2}px;
        padding: 0;
        min-width: 38px;
        min-height: 38px;
    }}
    QPushButton#panelIconButton:hover {{
        border-color: {ACCENT_TEXT};
        background: {ACCENT_SOFT};
    }}
    QPushButton#panelIconButton:pressed {{
        background: {ACCENT};
    }}
    QPushButton#panelIconButton:focus {{
        border-color: {ACCENT_TEXT};
    }}
    QPushButton#panelSendButton {{
        background: {ACCENT};
        color: #ffffff;
        border: none;
        border-radius: {RADIUS_MD - 2}px;
        font-weight: 600;
        font-size: {SIZE_MD};
        padding: 0 14px;
        min-width: 64px;
        min-height: 38px;
    }}
    QPushButton#panelSendButton:hover {{
        background: {ACCENT_HOVER};
    }}
    QPushButton#panelSendButton:pressed {{
        background: {ACCENT_PRESSED};
    }}
    QPushButton#panelSendButton:focus {{
        border: 1px solid {ACCENT_TEXT};
    }}
    QPushButton#panelSendButton:disabled {{
        background: {SURFACE_RAISED};
        color: {TEXT_FAINT};
    }}
    """
    )


def dashboard_qss() -> str:
    return (
        _base()
        + f"""
    QFrame#dashContainer {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: {RADIUS_LG}px;
    }}
    QLabel#dashTitle {{
        color: {TEXT};
        font-size: {SIZE_XL};
        font-weight: 700;
        letter-spacing: 3px;
    }}
    QLabel#dashSubtitle {{
        color: {TEXT_MUTED};
        font-size: {SIZE_SM};
    }}
    QLabel#dashState {{
        color: {TEXT};
        font-size: {SIZE_SM};
        font-weight: 600;
        padding: 4px 10px;
        border-radius: {RADIUS_SM}px;
        background: {SURFACE_RAISED};
        border: 1px solid {BORDER};
    }}
    QLabel#dashOffline {{
        color: {WARNING_TEXT};
        background: {SURFACE_RAISED};
        border: 1px solid {BORDER};
        border-radius: {RADIUS_MD - 2}px;
        padding: 8px 12px;
        font-size: {SIZE_SM};
    }}
    QPushButton#dashCloseButton {{
        background: transparent;
        color: {TEXT_MUTED};
        border: none;
        border-radius: {RADIUS_SM}px;
        font-size: {SIZE_LG};
        min-width: 32px;
        min-height: 32px;
    }}
    QPushButton#dashCloseButton:hover {{
        color: {TEXT};
        background: {SURFACE_RAISED};
    }}
    QPushButton#dashCloseButton:focus {{
        border: 1px solid {ACCENT_TEXT};
    }}
    QLineEdit#dashInput {{
        background: {SURFACE_INPUT};
        border: 1px solid {BORDER};
        border-radius: {RADIUS_MD}px;
        padding: 11px 14px;
        color: {TEXT};
        font-size: {SIZE_MD};
        selection-background-color: {ACCENT};
        min-height: 22px;
    }}
    QLineEdit#dashInput:focus {{
        border-color: {ACCENT_TEXT};
    }}
    QPushButton#dashSendButton {{
        background: {ACCENT};
        color: #ffffff;
        border: none;
        border-radius: {RADIUS_MD}px;
        font-weight: 600;
        font-size: {SIZE_MD};
        padding: 0 18px;
        min-width: 96px;
        min-height: 44px;
    }}
    QPushButton#dashSendButton:hover {{
        background: {ACCENT_HOVER};
    }}
    QPushButton#dashSendButton:pressed {{
        background: {ACCENT_PRESSED};
    }}
    QPushButton#dashSendButton:focus {{
        border: 1px solid {ACCENT_TEXT};
    }}
    QPushButton#dashSendButton:disabled {{
        background: {SURFACE_RAISED};
        color: {TEXT_FAINT};
    }}
    QLabel#dashSectionTitle {{
        color: {TEXT_MUTED};
        font-size: {SIZE_XS};
        font-weight: 600;
        letter-spacing: 1px;
    }}
    QFrame#taskRow {{
        background: {SURFACE_RAISED};
        border: 1px solid {BORDER};
        border-radius: {RADIUS_MD - 2}px;
    }}
    QLabel#taskText {{
        color: {TEXT};
        font-size: {SIZE_MD};
    }}
    QLabel#taskStatus {{
        font-size: {SIZE_XS};
        font-weight: 600;
    }}
    QLabel#taskEmpty {{
        color: {TEXT_FAINT};
        font-size: {SIZE_SM};
        padding: 12px 2px;
    }}
    QPushButton#taskApproveButton {{
        background: {ACCENT};
        color: #ffffff;
        border: none;
        border-radius: {RADIUS_SM}px;
        padding: 5px 12px;
        font-size: {SIZE_SM};
        font-weight: 600;
        min-height: 20px;
    }}
    QPushButton#taskApproveButton:hover {{
        background: {ACCENT_HOVER};
    }}
    QPushButton#taskApproveButton:focus {{
        border: 1px solid {ACCENT_TEXT};
    }}
    QPushButton#taskDenyButton {{
        background: transparent;
        color: {TEXT_MUTED};
        border: 1px solid {BORDER_STRONG};
        border-radius: {RADIUS_SM}px;
        padding: 5px 12px;
        font-size: {SIZE_SM};
        min-height: 20px;
    }}
    QPushButton#taskDenyButton:hover {{
        color: {TEXT};
        border-color: {TEXT_MUTED};
    }}
    QPushButton#taskDenyButton:focus {{
        border-color: {ACCENT_TEXT};
    }}
    """
    )


def settings_qss() -> str:
    return (
        _base()
        + f"""
    QFrame#settingsContainer {{
        background: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: {RADIUS_LG}px;
    }}
    QLabel#settingsTitle {{
        color: {TEXT};
        font-size: {SIZE_LG};
        font-weight: 700;
        letter-spacing: 1px;
    }}
    QLabel#settingsLabel {{
        color: {TEXT_MUTED};
        font-size: {SIZE_MD};
    }}
    QPushButton#settingsToggle {{
        background: {SURFACE_INPUT};
        border: 1px solid {BORDER};
        border-radius: {RADIUS_MD - 2}px;
        padding: 10px 14px;
        color: {TEXT_MUTED};
        text-align: left;
        font-size: {SIZE_MD};
    }}
    QPushButton#settingsToggle:hover {{
        border-color: {BORDER_STRONG};
        color: {TEXT};
    }}
    QPushButton#settingsToggle:focus {{
        border-color: {ACCENT_TEXT};
    }}
    QPushButton#settingsToggle:checked {{
        border-color: {ACCENT};
        color: {TEXT};
        background: {ACCENT_SOFT};
    }}
    QSpinBox#settingsSpin {{
        background: {SURFACE_INPUT};
        border: 1px solid {BORDER};
        border-radius: {RADIUS_SM}px;
        padding: 6px 8px;
        color: {TEXT};
        font-size: {SIZE_MD};
        min-width: 64px;
    }}
    QSpinBox#settingsSpin:focus {{
        border-color: {ACCENT_TEXT};
    }}
    QLineEdit#settingsInput {{
        background: {SURFACE_INPUT};
        border: 1px solid {BORDER};
        border-radius: {RADIUS_SM}px;
        padding: 8px 10px;
        color: {TEXT};
        font-family: {FONT_MONO};
        font-size: {SIZE_SM};
    }}
    QLineEdit#settingsInput:focus {{
        border-color: {ACCENT_TEXT};
    }}
    QPushButton#settingsPrimary {{
        background: {ACCENT};
        color: #ffffff;
        border: none;
        border-radius: {RADIUS_MD - 2}px;
        font-weight: 600;
        font-size: {SIZE_MD};
        min-height: 38px;
    }}
    QPushButton#settingsPrimary:hover {{
        background: {ACCENT_HOVER};
    }}
    QPushButton#settingsPrimary:pressed {{
        background: {ACCENT_PRESSED};
    }}
    QPushButton#settingsPrimary:focus {{
        border: 1px solid {ACCENT_TEXT};
    }}
    """
    )

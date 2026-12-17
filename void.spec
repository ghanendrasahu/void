# PyInstaller spec for VOID V2: builds the backend service and the floating
# companion as two executables. Build with:
#   pip install -e ".[build]"
#   pyinstaller --noconfirm void.spec
#
# The backend keeps its console so logs stay visible; the companion is windowed.
# Both read the shared per-user data directory (%LOCALAPPDATA%\VOID), so no
# extra configuration is needed after install.

from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH).resolve()
ASSETS = ROOT / "desktop" / "void_companion" / "assets"

# Optional extras are imported lazily; include them only when installed so the
# base build stays small on low-memory machines.
optional_hiddenimports: list[str] = []
for module in ("faster_whisper", "pyttsx3", "rapidocr_onnxruntime", "mss", "cv2", "PIL"):
    try:
        __import__(module)
    except ImportError:
        continue
    optional_hiddenimports.append(module)

backend_hiddenimports = [
    "void_backend",
    *collect_submodules("void_backend"),
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
    *optional_hiddenimports,
]

companion_hiddenimports = [
    "void_companion",
    *collect_submodules("void_companion"),
    "PySide6.QtSvg",
    "websockets",
]

backend_analysis = Analysis(
    [str(ROOT / "backend" / "void_backend" / "__main__.py")],
    pathex=[str(ROOT / "backend")],
    binaries=[],
    datas=[],
    hiddenimports=backend_hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    # The backend never uses Qt; keep the bundle small on 8 GB machines.
    excludes=["PySide6", "shiboken6", "tkinter"],
    noarchive=False,
)

companion_analysis = Analysis(
    [str(ROOT / "desktop" / "void_companion" / "__main__.py")],
    pathex=[str(ROOT / "desktop")],
    binaries=[],
    datas=[(str(ASSETS / "*.svg"), "void_companion/assets"), (str(ASSETS / "*.png"), "void_companion/assets")],
    hiddenimports=companion_hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=["tkinter"],
    noarchive=False,
)

pyz_backend = PYZ(backend_analysis.pure)
pyz_companion = PYZ(companion_analysis.pure)

backend_exe = EXE(
    pyz_backend,
    backend_analysis.scripts,
    backend_analysis.binaries,
    backend_analysis.datas,
    [],
    name="void-backend",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
)

companion_exe = EXE(
    pyz_companion,
    companion_analysis.scripts,
    companion_analysis.binaries,
    companion_analysis.datas,
    [],
    name="void-companion",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
)

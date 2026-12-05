"""Shared window icon for source and standalone launches."""
from __future__ import annotations

import logging
import sys
import tkinter as tk

from app.paths import ROOT

ASSETS = ROOT / "app" / "assets"


def prepare_taskbar() -> None:
    # Source launches use pythonw.exe; give them their own taskbar identity.
    # The standalone executable already has its own identity and icon.
    if sys.platform != "win32" or "__compiled__" in globals():
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("JazzyScripts.PhotoSelectAI.Source")
    except (AttributeError, OSError):
        logging.getLogger(__name__).debug("Cannot set taskbar identity", exc_info=True)


def set_window_icon(window: tk.Tk) -> bool:
    # ICO supplies native small/large Windows icons. PNG also works on X11
    # and is a fallback if Tk cannot load an ICO. Missing assets are harmless.
    if sys.platform == "win32":
        try:
            window.iconbitmap(default=str(ASSETS / "PhotoSelectAI.ico"))
            return True
        except (tk.TclError, OSError):
            pass
    try:
        image = tk.PhotoImage(master=window, file=str(ASSETS / "PhotoSelectAI.png"))
        window.iconphoto(True, image)
        window._app_icon_image = image
        return True
    except (tk.TclError, OSError):
        logging.getLogger(__name__).warning("Application icon could not be loaded", exc_info=True)
        return False

"""Cross-platform Unicode clipboard helper for reliable CJK/Chinese & long-text paste."""

from __future__ import annotations

import logging
import platform
import subprocess
from typing import Optional

logger = logging.getLogger(__name__)

_CF_UNICODETEXT = 13
_GMEM_MOVEABLE = 0x0002


def needs_clipboard_paste(text: str) -> bool:
    """Return True for non-ASCII (e.g. Chinese/emoji) or multi-line/long text."""
    if not text:
        return False
    if "\n" in text or len(text) > 16:
        return True
    return any(ord(ch) > 127 for ch in text)


def set_clipboard_text(text: str) -> bool:
    """Copy UTF-8/Unicode text to the OS clipboard without extra dependencies."""
    system = platform.system()
    if system == "Windows":
        return _win32_set_clipboard(text)
    if system == "Darwin":
        try:
            subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True)
            return True
        except Exception as exc:
            logger.debug("pbcopy failed: %s", exc)
            return False
    # Linux fallback
    for cmd in (["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]):
        try:
            subprocess.run(cmd, input=text.encode("utf-8"), check=True)
            return True
        except Exception:
            continue
    return False


def get_clipboard_text() -> Optional[str]:
    """Read current Unicode text from the OS clipboard, if available."""
    system = platform.system()
    if system == "Windows":
        return _win32_get_clipboard()
    if system == "Darwin":
        try:
            res = subprocess.run(["pbpaste"], capture_output=True, check=True)
            return res.stdout.decode("utf-8", errors="ignore")
        except Exception:
            return None
    for cmd in (["xclip", "-selection", "clipboard", "-o"], ["xsel", "--clipboard", "--output"]):
        try:
            res = subprocess.run(cmd, capture_output=True, check=True)
            return res.stdout.decode("utf-8", errors="ignore")
        except Exception:
            continue
    return None


def _configure_win32_clipboard_api(user32: object, kernel32: object) -> None:
    """Declare explicit 64-bit-safe ctypes signatures for Win32 clipboard APIs."""
    import ctypes

    kernel32.GlobalAlloc.argtypes = [ctypes.c_uint, ctypes.c_size_t]  # type: ignore[attr-defined]
    kernel32.GlobalAlloc.restype = ctypes.c_void_p  # type: ignore[attr-defined]
    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]  # type: ignore[attr-defined]
    kernel32.GlobalLock.restype = ctypes.c_void_p  # type: ignore[attr-defined]
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]  # type: ignore[attr-defined]
    kernel32.GlobalUnlock.restype = ctypes.c_bool  # type: ignore[attr-defined]
    kernel32.GlobalFree.argtypes = [ctypes.c_void_p]  # type: ignore[attr-defined]
    kernel32.GlobalFree.restype = ctypes.c_void_p  # type: ignore[attr-defined]

    user32.OpenClipboard.argtypes = [ctypes.c_void_p]  # type: ignore[attr-defined]
    user32.OpenClipboard.restype = ctypes.c_bool  # type: ignore[attr-defined]
    user32.EmptyClipboard.argtypes = []  # type: ignore[attr-defined]
    user32.EmptyClipboard.restype = ctypes.c_bool  # type: ignore[attr-defined]
    user32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]  # type: ignore[attr-defined]
    user32.SetClipboardData.restype = ctypes.c_void_p  # type: ignore[attr-defined]
    user32.GetClipboardData.argtypes = [ctypes.c_uint]  # type: ignore[attr-defined]
    user32.GetClipboardData.restype = ctypes.c_void_p  # type: ignore[attr-defined]
    user32.CloseClipboard.argtypes = []  # type: ignore[attr-defined]
    user32.CloseClipboard.restype = ctypes.c_bool  # type: ignore[attr-defined]


def _win32_set_clipboard(text: str) -> bool:
    try:
        import ctypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        _configure_win32_clipboard_api(user32, kernel32)

        encoded = (text + "\x00").encode("utf-16-le")
        h_global = kernel32.GlobalAlloc(_GMEM_MOVEABLE, len(encoded))
        if not h_global:
            return False
        ptr = kernel32.GlobalLock(h_global)
        if not ptr:
            kernel32.GlobalFree(h_global)
            return False
        ctypes.memmove(ptr, encoded, len(encoded))
        kernel32.GlobalUnlock(h_global)

        if not user32.OpenClipboard(None):
            kernel32.GlobalFree(h_global)
            return False
        try:
            user32.EmptyClipboard()
            if not user32.SetClipboardData(_CF_UNICODETEXT, h_global):
                kernel32.GlobalFree(h_global)
                return False
            return True
        finally:
            user32.CloseClipboard()
    except Exception as exc:
        logger.debug("Win32 set clipboard failed: %s", exc)
        return False


def _win32_get_clipboard() -> Optional[str]:
    try:
        import ctypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        _configure_win32_clipboard_api(user32, kernel32)

        if not user32.OpenClipboard(None):
            return None
        try:
            handle = user32.GetClipboardData(_CF_UNICODETEXT)
            if not handle:
                return None
            ptr = kernel32.GlobalLock(handle)
            if not ptr:
                return None
            try:
                return ctypes.wstring_at(ptr)
            finally:
                kernel32.GlobalUnlock(handle)
        finally:
            user32.CloseClipboard()
    except Exception:
        return None

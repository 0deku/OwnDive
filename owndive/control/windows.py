"""Native Windows window enumeration, foreground activation, and app launcher."""

from __future__ import annotations

import logging
import os
import platform
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]+")
_BROWSER_MARKERS = (
    "microsoft edge",
    "google chrome",
    "mozilla firefox",
    "firefox",
    "brave",
    "opera",
    "360极速",
    "360安全浏览器",
    "quark",
    "safari",
)
_BROWSER_QUERY_HINTS = (
    "edge",
    "chrome",
    "firefox",
    "浏览器",
    "网页",
    "云文档",
    "文档",
    "google",
    "baidu",
)
_NATIVE_APP_KEYS = {
    "飞书",
    "feishu",
    "lark",
    "微信",
    "wechat",
    "weixin",
    "qq",
    "qq音乐",
    "qqmusic",
    "汽水音乐",
    "钉钉",
    "dingtalk",
    "企业微信",
    "记事本",
    "notepad",
    "计算器",
    "calc",
    "资源管理器",
    "explorer",
}


def _clean_window_title(title: str) -> str:
    """Strip invisible Unicode characters (e.g. Edge watermarks/ZWSP) and normalize spaces."""
    cleaned = _INVISIBLE_RE.sub("", title)
    return " ".join(cleaned.split()).strip()

_APP_ALIASES: Dict[str, List[str]] = {
    "飞书": ["feishu", "lark", "飞书"],
    "feishu": ["feishu", "lark", "飞书"],
    "lark": ["feishu", "lark", "飞书"],
    "微信": ["wechat", "weixin", "微信"],
    "wechat": ["wechat", "weixin", "微信"],
    "qq音乐": ["qqmusic", "qq音乐", "qq music"],
    "qqmusic": ["qqmusic", "qq音乐", "qq music"],
    "汽水音乐": ["汽水音乐", "sodamusic", "soda music"],
    "记事本": ["notepad.exe"],
    "notepad": ["notepad.exe"],
    "计算器": ["calc.exe"],
    "calc": ["calc.exe"],
    "终端": ["wt.exe", "powershell.exe"],
    "powershell": ["powershell.exe"],
    "资源管理器": ["explorer.exe"],
    "explorer": ["explorer.exe"],
    "chrome": ["chrome.exe", "google chrome"],
    "谷歌浏览器": ["chrome.exe", "google chrome"],
    "edge": ["msedge.exe", "microsoft edge"],
}


def _enum_window_candidates() -> List[Tuple[int, str, int]]:
    """Return visible top-level windows as (hwnd, clean_title, area), skipping tiny/tool helpers."""
    if platform.system() != "Windows":
        return []
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        GWL_EXSTYLE = -20
        WS_EX_TOOLWINDOW = 0x00000080
        results: List[Tuple[int, str, int]] = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def enum_cb(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            ex_style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            if ex_style & WS_EX_TOOLWINDOW:
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = _clean_window_title(buf.value)
            if not title or "OwnDive" in title:
                return True
            is_iconic = bool(user32.IsIconic(hwnd))
            rect = wintypes.RECT()
            if user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                w = rect.right - rect.left
                h = rect.bottom - rect.top
                if not is_iconic and (w < 200 or h < 120):
                    return True
                area = 10**9 if is_iconic else max(0, w * h)
            else:
                area = 10**9 if is_iconic else 0
            results.append((int(hwnd), title, area))
            return True

        user32.EnumWindows(enum_cb, 0)
        return results
    except Exception as exc:
        logger.debug("EnumWindows failed: %s", exc)
        return []


def _enum_window_pairs() -> List[Tuple[int, str]]:
    return [(hwnd, title) for hwnd, title, _area in _enum_window_candidates()]


def get_foreground_window_title() -> str:
    """Return the cleaned title of the current foreground window, or '' if unavailable."""
    if platform.system() != "Windows":
        return ""
    try:
        import ctypes

        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return ""
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        return _clean_window_title(buf.value)
    except Exception as exc:
        logger.debug("get_foreground_window_title failed: %s", exc)
        return ""


def is_app_in_foreground(query: str) -> bool:
    """Return True if the current foreground window matches `query` (respecting browser filter)."""
    if platform.system() != "Windows":
        return False
    try:
        import ctypes

        fg = ctypes.windll.user32.GetForegroundWindow()
        if not fg:
            return False
        title = get_foreground_window_title()
        if not title:
            return False
        return _select_best_window(query, [(int(fg), title, 10**9)]) is not None
    except Exception as exc:
        logger.debug("is_app_in_foreground(%r) failed: %s", query, exc)
        return False


def list_visible_windows(max_count: int = 20) -> List[str]:
    """Return deduplicated titles of visible top-level desktop windows (active prefixed)."""
    fg_hwnd = 0
    if platform.system() == "Windows":
        try:
            import ctypes

            fg_hwnd = int(ctypes.windll.user32.GetForegroundWindow() or 0)
        except Exception:
            fg_hwnd = 0

    seen: set[str] = set()
    titles: List[str] = []
    for hwnd, title in _enum_window_pairs():
        if title in seen:
            continue
        seen.add(title)
        display = f"[ACTIVE] {title}" if (fg_hwnd and hwnd == fg_hwnd) else title
        titles.append(display[:80])
        if len(titles) >= max_count:
            break
    return titles


def _select_best_window(
    query: str,
    candidates: List[Tuple[int, ...]],
) -> Optional[Tuple[int, str]]:
    """Select the best matching window while avoiding browser-tab hijack and tiny helpers."""
    cleaned_query = _clean_window_title(query).strip("\"'“”‘’").strip()
    needle = cleaned_query.lower()
    if not needle:
        return None

    terms: List[str] = [needle]
    for alias in _APP_ALIASES.get(needle, []):
        a_low = alias.lower()
        if not a_low.endswith(".exe") and a_low not in terms:
            terms.append(a_low)

    query_wants_browser = any(h in needle for h in _BROWSER_QUERY_HINTS)
    best: Optional[Tuple[Tuple[int, int, int], int, str]] = None

    for cand in candidates:
        hwnd = int(cand[0])
        raw_title = str(cand[1])
        area = int(cand[2]) if len(cand) >= 3 else 0
        clean = _clean_window_title(raw_title)
        if not clean:
            continue
        low = clean.lower()
        if not any(t in low for t in terms):
            continue
        is_browser = any(m in low for m in _BROWSER_MARKERS)
        if is_browser and not query_wants_browser and needle in _NATIVE_APP_KEYS:
            continue
        rank = 0 if low in terms else (1 if not is_browser else 2)
        score = (rank, -area, len(clean))
        if best is None or score < best[0]:
            best = (score, hwnd, clean)

    return (best[1], best[2]) if best is not None else None


def _is_window_in_foreground(user32: object, hwnd: int) -> bool:
    """Return True if hwnd (or another HWND of the same process) is currently foreground."""
    import ctypes
    from ctypes import wintypes

    fg = user32.GetForegroundWindow()  # type: ignore[attr-defined]
    if not fg:
        return False
    if int(fg) == int(hwnd):
        return True
    fg_pid = wintypes.DWORD(0)
    target_pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(fg, ctypes.byref(fg_pid))  # type: ignore[attr-defined]
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(target_pid))  # type: ignore[attr-defined]
    return bool(target_pid.value and fg_pid.value == target_pid.value)


def focus_window_by_title(query: str) -> Optional[str]:
    """Restore & bring a visible window whose title contains `query` to the foreground."""
    cleaned_query = _clean_window_title(query).strip("\"'“”‘’").strip()
    if not cleaned_query or platform.system() != "Windows":
        return None

    candidates = _enum_window_candidates()
    target = _select_best_window(cleaned_query, candidates)
    if target is None:
        return None

    hwnd, title = target
    try:
        import ctypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        SW_RESTORE = 9
        SW_SHOW = 5
        HWND_TOPMOST = -1
        HWND_NOTOPMOST = -2
        SWP_FLAGS = 0x0043  # SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW

        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, SW_RESTORE)
        else:
            user32.ShowWindow(hwnd, SW_SHOW)

        fg = user32.GetForegroundWindow()
        fg_tid = user32.GetWindowThreadProcessId(fg, None) if fg else 0
        cur_tid = kernel32.GetCurrentThreadId()
        if fg_tid and fg_tid != cur_tid:
            user32.AttachThreadInput(cur_tid, fg_tid, True)
            try:
                user32.BringWindowToTop(hwnd)
                user32.SetForegroundWindow(hwnd)
            finally:
                user32.AttachThreadInput(cur_tid, fg_tid, False)
        else:
            user32.BringWindowToTop(hwnd)
            user32.SetForegroundWindow(hwnd)

        if not _is_window_in_foreground(user32, hwnd):
            user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_FLAGS)
            user32.SetWindowPos(hwnd, HWND_NOTOPMOST, 0, 0, 0, 0, SWP_FLAGS)
            user32.BringWindowToTop(hwnd)
            user32.SetForegroundWindow(hwnd)

        if not _is_window_in_foreground(user32, hwnd):
            logger.warning("focus_window_by_title(%r) matched %r but foreground verification failed.", query, title)
            return None
        return title
    except Exception as exc:
        logger.debug("focus_window_by_title(%r) failed: %s", query, exc)
        return None


def launch_app_by_name(app_name: str) -> bool:
    """Launch an installed Windows app by alias or Start Menu shortcut search."""
    if platform.system() != "Windows":
        return False
    raw = app_name.strip()
    if not raw:
        return False
    needle = raw.lower()
    terms = [needle] + [a.lower() for a in _APP_ALIASES.get(needle, [])]

    # 1. Try direct shell aliases (*.exe)
    for term in terms:
        if term.endswith(".exe"):
            try:
                os.startfile(term)  # type: ignore[attr-defined]
                return True
            except Exception:
                continue

    # 2. Search Start Menu shortcuts (*.lnk)
    roots = [
        os.environ.get("APPDATA", ""),
        os.environ.get("ProgramData", r"C:\ProgramData"),
    ]
    for base in roots:
        if not base:
            continue
        menu = Path(base) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
        if not menu.exists():
            continue
        try:
            for lnk in menu.rglob("*.lnk"):
                stem_low = lnk.stem.lower()
                if any(t in stem_low for t in terms if not t.endswith(".exe")):
                    os.startfile(str(lnk))  # type: ignore[attr-defined]
                    return True
        except Exception as exc:
            logger.debug("Start menu search error: %s", exc)

    # 3. Last resort: let Windows Shell resolve app name
    try:
        os.startfile(raw)  # type: ignore[attr-defined]
        return True
    except Exception as exc:
        logger.debug("os.startfile(%r) failed: %s", raw, exc)
        return False

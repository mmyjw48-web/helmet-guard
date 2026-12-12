"""Tiny i18n layer. All user-visible text lives in multimode/locales/<code>.json - none is hardcoded in code.

    t("ar", "res.viol.sub", n=2)      # -> "2 شخص بدون خوذة"

To add a language: create locales/<code>.json with the same keys as en.json and register it in LANGS.
Missing keys fall back to English, then to the key itself (and are reported by `missing_keys()`).
"""
from __future__ import annotations

import json
from pathlib import Path

LOCALES_DIR = Path(__file__).with_name("locales")

# name = how the language calls itself (never translated); dir = text direction
LANGS: dict[str, dict[str, str]] = {
    "en": {"name": "English", "dir": "ltr"},
    "ar": {"name": "العربية", "dir": "rtl"},
    "id": {"name": "Indonesia", "dir": "ltr"},
}
DEFAULT_LANG = "en"


def _load() -> dict[str, dict[str, str]]:
    out = {}
    for code in LANGS:
        path = LOCALES_DIR / f"{code}.json"
        out[code] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return out


STRINGS = _load()


def norm(lang: str | None) -> str:
    return lang if lang in LANGS else DEFAULT_LANG


def t(lang: str | None, key: str, **kw) -> str:
    lang = norm(lang)
    s = STRINGS.get(lang, {}).get(key) or STRINGS[DEFAULT_LANG].get(key) or key
    return s.format(**kw) if kw else s


def missing_keys() -> dict[str, dict[str, list[str]]]:
    """Compare every language with English. Returns {lang: {"missing": [...], "extra": [...]}} (empty if all match)."""
    base = set(STRINGS[DEFAULT_LANG])
    report = {}
    for code, data in STRINGS.items():
        keys = set(data)
        if keys != base:
            report[code] = {"missing": sorted(base - keys), "extra": sorted(keys - base)}
    return report

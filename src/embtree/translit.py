"""Script conversions used for H6 (protocol, Section 8)."""
from __future__ import annotations

import re
from functools import lru_cache

# Serbian Cyrillic -> Latin (official, one-to-one).
_SRP = {
    "А": "A", "Б": "B", "В": "V", "Г": "G", "Д": "D", "Ђ": "Đ", "Е": "E", "Ж": "Ž", "З": "Z", "И": "I",
    "Ј": "J", "К": "K", "Л": "L", "Љ": "Lj", "М": "M", "Н": "N", "Њ": "Nj", "О": "O", "П": "P", "Р": "R",
    "С": "S", "Т": "T", "Ћ": "Ć", "У": "U", "Ф": "F", "Х": "H", "Ц": "C", "Ч": "Č", "Џ": "Dž", "Ш": "Š",
}
_SRP.update({k.lower(): v.lower() for k, v in _SRP.items()})


def serbian_cyr_to_lat(text: str) -> str:
    out = []
    for i, ch in enumerate(text):
        lat = _SRP.get(ch)
        if lat is None:
            out.append(ch)
            continue
        # Digraph letters in all-caps words: "ЉУБАВ" -> "LJUBAV".
        if len(lat) == 2 and ch.isupper():
            nxt = text[i + 1] if i + 1 < len(text) else ""
            prv = text[i - 1] if i > 0 else ""
            if (nxt.isalpha() and nxt.isupper()) or (prv.isalpha() and prv.isupper() and not nxt.isalpha()):
                lat = lat.upper()
        out.append(lat)
    return "".join(out)


# Uzbek Latin -> Cyrillic (1995/2023 official alphabets). Digraphs and apostrophe letters first.
_UZ_MULTI = [
    ("O‘", "Ў"), ("o‘", "ў"), ("G‘", "Ғ"), ("g‘", "ғ"), ("O'", "Ў"), ("o'", "ў"), ("G'", "Ғ"), ("g'", "ғ"),
    ("Oʻ", "Ў"), ("oʻ", "ў"), ("Gʻ", "Ғ"), ("gʻ", "ғ"), ("O`", "Ў"), ("o`", "ў"), ("G`", "Ғ"), ("g`", "ғ"),
    ("SH", "Ш"), ("Sh", "Ш"), ("sh", "ш"), ("CH", "Ч"), ("Ch", "Ч"), ("ch", "ч"),
    ("YO", "Ё"), ("Yo", "Ё"), ("yo", "ё"), ("YU", "Ю"), ("Yu", "Ю"), ("yu", "ю"),
    ("YA", "Я"), ("Ya", "Я"), ("ya", "я"), ("YE", "Е"), ("Ye", "Е"), ("ye", "е"),
]
_UZ_SINGLE = dict(zip("ABDEFGHIJKLMNOPQRSTUVXYZabdefghijklmnopqrstuvxyz",
                      "АБДЕФГҲИЖКЛМНОПҚРСТУВХЙЗабдефгҳижклмнопқрстувхйз"))
_UZ_SIGN = {"’": "ъ", "ʼ": "ъ", "'": "ъ"}  # tutuq belgisi (after the apostrophe letters are handled)


def uzbek_lat_to_cyr(text: str) -> str:
    # Word-initial e -> э (Cyrillic orthography rule).
    text = re.sub(r"(?<![^\W\d_])E", "Э", text)
    text = re.sub(r"(?<![^\W\d_])e", "э", text)
    for a, b in _UZ_MULTI:
        text = text.replace(a, b)
    return "".join(_UZ_SINGLE.get(c, _UZ_SIGN.get(c, c)) for c in text)


# Exploratory: Cyrillic Turkic -> Turkish orthography.
_TR = {
    "а": "a", "ә": "e", "б": "b", "в": "v", "г": "g", "ғ": "ğ", "ҕ": "ğ", "д": "d", "е": "e", "ё": "yo",
    "ж": "j", "җ": "c", "з": "z", "ҙ": "z", "и": "i", "й": "y", "к": "k", "қ": "k", "ҡ": "k", "л": "l",
    "м": "m", "н": "n", "ң": "n", "о": "o", "ө": "ö", "ӧ": "ö", "п": "p", "р": "r", "с": "s", "ҫ": "s",
    "т": "t", "у": "u", "ұ": "u", "ү": "ü", "ӱ": "ü", "ӳ": "ü", "ф": "f", "х": "h", "һ": "h", "ц": "ts",
    "ч": "ç", "ҷ": "ç", "ш": "ş", "щ": "şç", "ъ": "", "ы": "ı", "і": "i", "ь": "", "э": "e", "ю": "yu",
    "я": "ya", "ӑ": "a", "ӗ": "e",
}


def turkish_orthography(text: str) -> str:
    out = []
    for ch in text:
        low = ch.lower()
        if low in _TR:
            t = _TR[low]
            if ch != low and t:
                t = t[0].upper() + t[1:]
            out.append(t)
        else:
            out.append(ch)
    return "".join(out)


@lru_cache(maxsize=1)
def _uroman():
    import uroman
    return uroman.Uroman()


def uroman_romanize(texts: list[str], iso3: str) -> list[str]:
    u = _uroman()
    return [u.romanize_string(t, lcode=iso3) for t in texts]

"""Reply parsing (prompts.json "parsing"; PREREG_ADDENDA A3.1-A3.2)."""
import re

from . import constants as C

_LETTER = re.compile(r"(?<![A-Za-z])([A-D])(?![A-Za-z])")
_WORDS = ("toward", "away", "left", "right")


def first_letter(reply):
    """First standalone capital letter A-D, or None."""
    if not isinstance(reply, str):
        return None
    m = _LETTER.search(reply)
    return m.group(1) if m else None


def parse_b1(reply, options):
    """B1: parsed option text; unparseable (or a letter outside the item's options) gives option A."""
    letter = first_letter(reply)
    letters = "ABCD"[:len(options)]
    if letter is None or letter not in letters:
        return options[0]
    return options[letters.index(letter)]


def b1_letter(reply, n_options):
    letter = first_letter(reply)
    letters = "ABCD"[:n_options]
    return letter if (letter is not None and letter in letters) else "A"


def first_word(reply):
    """First of toward/away/left/right found in the lower-cased reply (earliest position), or None."""
    if not isinstance(reply, str):
        return None
    s = reply.lower()
    best, pos = None, None
    for w in _WORDS:
        i = s.find(w)
        if i >= 0 and (pos is None or i < pos):
            best, pos = w, i
    return best


def parse_b6(replies, answer_map):
    """B6 votes: list of class names or None per prompt."""
    out = []
    for k, reply in enumerate(replies):
        amap = answer_map[f"prompt_{k}"]
        if k < 2:
            tok = first_letter(reply)
        else:
            tok = first_word(reply)
        out.append(amap.get(tok) if tok is not None else None)
    return out


def yes(reply):
    """A reply containing 'yes' (lower-cased) is yes; anything else is no."""
    return isinstance(reply, str) and "yes" in reply.lower()


_SYMPL_KEYS = re.compile(r"\b(left|right|front|behind|back)\b", re.IGNORECASE)
_SYMPL_MAP = {
    C.FRONT: {"front": "in front of", "behind": "behind", "back": "behind"},
    C.LEFT: {"left": "on the left", "right": "on the right"},
    C.VIEW: {"front": "front", "left": "left", "back": "back", "behind": "back", "right": "right"},
}


def sympl_failed(raw):
    return (raw is None) or (not isinstance(raw, str)) or raw.strip().lower().startswith("fail")


def parse_sympl(raw, category):
    """Option text, or None when the output is a failure or unparseable (A3.2)."""
    if sympl_failed(raw):
        return None
    for m in _SYMPL_KEYS.finditer(raw):
        opt = _SYMPL_MAP[category].get(m.group(1).lower())
        if opt is not None:
            return opt
        return None  # earliest keyword decides; no matching option -> unparseable
    return None

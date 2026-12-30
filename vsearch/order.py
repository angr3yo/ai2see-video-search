"""Before/after queries: split a request into the event to return and the event it depends on."""
import re
from dataclasses import dataclass, field

from .model import clean_query

_HEDGE = r"(?:(?:shortly|right|just|immediately|soon|some time|sometime)\s+)?"
_AFTER = r"(?:after|once|following|as soon as)"
_BEFORE = r"(?:before|prior to|until)"
_LEADING = re.compile(rf"^{_HEDGE}(?P<rel>{_AFTER}|{_BEFORE})\s+(?P<anchor>.+?),\s*(?:then\s+)?(?P<target>.+)$", re.I)
# "following a dog", "looks after a child" and "standing before a door" are not about time.
_NOT_TIME = r"(?<!look)(?<!looks)(?<!looking)(?<!looked)(?<!standing)(?<!stands)(?<!sitting)(?<!sits)(?<!kneeling)"
_TRAILING = re.compile(rf"^(?P<target>.+?),?{_NOT_TIME}\s+{_HEDGE}(?P<rel>after|once|as soon as|{_BEFORE})\s+"
                       r"(?P<anchor>.+)$", re.I)
_THEN = re.compile(r"^(?P<anchor>.+?)(?:,\s*(?:and\s+)?then|\s+and\s+then|;\s*then)\s+(?P<target>.+)$", re.I)
# "after the bus is gone" means after the last clear view of the bus, not during it.
_GONE = re.compile(r"\s+(?:(?:is|are|has|have|had)\s+)?(?:all\s+|both\s+|already\s+)?(?:gone|left|departed|disappeared|"
                   r"vanished|leaves?|leaving|departs?|disappears?|exits?|exited|driven (?:away|off)|drives? (?:away|off)|"
                   r"passed(?: by)?|gone away|out of (?:view|sight|frame))(?:\s+(?:the\s+)?"
                   r"(?:frame|view|scene|area|room|building|hall|hallway|gym|street|road|table|(?:parking )?lot))?$", re.I)
_PLACE = re.compile(r"\b(?:toward|towards|to|at|beside|near|by|behind|next to|in front of|on|in|inside)\s+"
                    r"((?:the|a|an)\s+[\w-]+(?:\s+[\w-]+){0,2})", re.I)


_HEAD = re.compile(r"^((?:the|a|an)\s+[\w-]+(?:\s+(?!with\b|and\b|in\b|on\b|at\b)[\w-]+){0,2})", re.I)
_COLOURS = {"red", "white", "blue", "black", "green", "yellow", "orange", "grey", "gray", "brown", "pink", "purple",
            "silver", "dark", "light"}


@dataclass
class Plan:
    target: str                       # what to return
    relation: str = ""                # "after", "before" or "" when order does not matter
    anchors: list = field(default_factory=list)  # events the order is measured from
    gone: bool = False                # the anchor is something that has left


def _tidy(text):
    return clean_query(text.strip(" ,;.")).strip(" ,;.")


def _things(text):
    """'the bus and bicycle' -> ['the bus', 'the bicycle'], but 'the red and white van' stays whole."""
    parts = [_tidy(p) for p in re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+", text) if p.strip()]
    if any(p.split()[-1].lower() in _COLOURS for p in parts):
        return [_tidy(text)]
    article = re.match(r"(the|a|an)\s", parts[0], re.I)
    return [p if re.match(r"(the|a|an|some|every\w*)\b", p, re.I) or not article else f"{article[1]} {p}" for p in parts]


def parse(query):
    text = _tidy(query)
    for rule in (_LEADING, _TRAILING, _THEN):
        m = rule.match(text)
        if not m:
            continue
        target, anchor = _tidy(m["target"]), _tidy(m["anchor"])
        if len(target.split()) < 2 or not anchor:
            continue
        rel = m.groupdict().get("rel") or "after"
        relation = "before" if re.fullmatch(_BEFORE, rel, re.I) else "after"
        # "arrived there" -> "arrived at the drinks table"
        places = _PLACE.findall(target) or _HEAD.findall(target)
        if places and re.search(r"\bthere$", anchor, re.I):
            anchor = re.sub(r"\bthere$", "at " + places[-1], anchor, flags=re.I)
        gone = _GONE.search(anchor) if relation == "after" else None
        if gone:
            anchors = _things(anchor[:gone.start()])
        else:
            # "bending down over a bag" has no subject of its own
            anchor = re.sub(r"^(?:he|she|they)\b", "the person", anchor, flags=re.I)
            anchors = [f"a person {anchor}" if re.match(r"\w+ing\b", anchor, re.I) else anchor]
        return Plan(target, relation, anchors, bool(gone))
    return Plan(text)

"""Object-type + cardinality taxonomy for skill organisation.

The skill is keyed by the LOWEST-LEVEL described object — NOT by the dataset
role, because roles are event-semantic and do not align
across datasets. Annotation nouns map into the
same set so the skill's object-type sections are retrievable across datasets.

Classification works on a DESCRIPTIVE TEXT — ideally the LLM's own description of
the boxed object (reliable: the model looking at the box won't mis-categorise a
person as a car), falling back to the hint noun. It never uses the role.
"""
from __future__ import annotations

import re

# NOTE: the production `object.target` section (Conflict:Attack struck object) is
# role+event-defined, not appearance-defined, so it is intentionally NOT a dataset
# training bucket — a burning building looks like `structure`, only the attack
# context makes it a target. Keep object.target hand-authored, not evolved.
DEFAULT_TYPE = "object"

# Keyword maps. Order matters: more specific types are checked before the
# generic "object". Each entry is matched as a whole word against the lowered text.
_TYPE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "covered_body": (
        "coffin", "casket", "corpse", "dead body", "body bag", "shroud",
        "shrouded", "cloth-covered", "wrapped body", "funeral", "funerary", "bier",
    ),
    "weapon": (
        "weapon", "gun", "rifle", "pistol", "firearm", "missile", "rocket",
        "bomb", "grenade", "tank", "cannon", "artillery", "knife", "blade",
    ),
    "vehicle": (
        "vehicle", "car", "truck", "bus", "van", "boat", "ship", "plane",
        "aircraft", "helicopter", "train", "motorcycle", "bike", "bicycle",
        "cart", "wagon", "tractor", "jeep",
    ),
    "sign": (
        "sign", "banner", "placard", "flag", "poster", "shield", "board",
        "billboard", "slogan",
    ),
    "structure": (
        "building", "landmark", "monument", "bridge", "tower", "parliament",
        "architecture", "house", "church", "mosque", "temple", "wall", "gate",
        "statue", "facade",
    ),
    "money": (
        "money", "cash", "banknote", "banknotes", "bill", "bills", "currency",
        "coin", "coins", "cheque", "check", "wad", "dollar", "dollars", "payment",
    ),
    "tool": (
        "phone", "handset", "telephone", "cellphone", "smartphone", "mobile",
        "walkie-talkie", "radio", "headset", "earpiece", "document", "paper",
        "papers", "baton", "cuffs", "handcuffs", "tool", "gadget", "syringe",
        "needle", "camera", "microphone", "megaphone", "pen", "brush",
    ),
    "goods": (
        "cargo", "goods", "crate", "crates", "box", "boxes", "carton", "cartons",
        "container", "containers", "sack", "sacks", "barrel", "barrels", "parcel",
        "package", "packages", "supplies", "freight", "load", "bundle", "pallet",
        "hides", "grain", "material", "materials", "pile", "stack",
    ),
    "person": (
        "person", "people", "man", "woman", "men", "women", "child", "children",
        "boy", "girl", "crowd", "group", "protester", "protesters", "demonstrator",
        "demonstrators", "officer", "police", "policeman", "soldier", "guard",
        "detainee", "suspect", "victim", "human", "individual", "individuals",
        "figure", "audience", "marchers", "rioters",
        # Human occupation / relation / role nouns: annotations may use these
        # labels (student, colleague, ...) and they must map to person, not the
        # generic 'object' bucket (else human-role training leaks into object.object).
        "student", "students", "colleague", "colleagues", "doctor", "nurse",
        "teacher", "professor", "parent", "parents", "mother", "father", "family",
        "worker", "workers", "employee", "staff", "class", "adult", "adults",
        "friend", "friends", "fan", "fans", "spectator", "spectators", "player",
        "players", "citizen", "passenger", "pedestrian", "performer", "dancer",
        "crew", "team", "couple",
    ),
}

_GROUP_KEYWORDS = (
    "crowd", "group", "groups", "protesters", "demonstrators", "marchers",
    "rioters", "audience", "people", "men", "women", "children", "several",
    "many", "multiple", "line of", "row of", "gathering",
)


def _has_word(text: str, word: str) -> bool:
    if " " in word:
        return word in text
    return re.search(rf"\b{re.escape(word)}\b", text) is not None


def classify_object_type(text: str) -> str:
    """Bucket a descriptive text (LLM box description or hint noun) into a type.

    Priority order: covered_body > weapon > vehicle > sign > structure > person >
    money > tool > goods, then fall back to the generic ``object``. (Person is
    checked before the carried-object types so a "police officer" lands on person,
    not tool; money before goods so "stack of banknotes" is money, not goods.)
    """
    t = (text or "").lower().strip()
    if not t:
        return DEFAULT_TYPE
    for otype in ("covered_body", "weapon", "vehicle", "sign", "structure",
                  "person", "money", "tool", "goods"):
        if any(_has_word(t, kw) for kw in _TYPE_KEYWORDS[otype]):
            return otype
    return DEFAULT_TYPE


def classify_cardinality(text: str, n_gt: int = 1) -> str:
    """Group if the text names a collective, or multiple GT boxes are present."""
    if n_gt and n_gt > 1:
        return "group"
    t = (text or "").lower()
    if any(_has_word(t, kw) for kw in _GROUP_KEYWORDS):
        return "group"
    return "individual"



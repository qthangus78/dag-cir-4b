"""Rule-based rewriting of released MERIT and FashionIQ instructions for training data.

No model writes any text here. A strict grammar parses the released sentence, and fixed
frames put the parsed conditions back together. A sentence that does not parse completely,
is too vague, or could contradict itself returns ``None`` so the caller can drop it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import re

STYLES = ("description", "conversational", "imperative", "question", "minimal")
_ARTICLE = re.compile(r"\ba (?=[aeio]|un(?!i)|up)|\ban (?=[^aeiouh]|uni|one)", re.IGNORECASE)


def _pick(key: str, options: list[str] | tuple[str, ...]) -> str:
    return options[int.from_bytes(sha256(key.encode()).digest()[:8]) % len(options)]


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _article(phrase: str) -> str:
    return ("an " if re.match(r"[aeio]|un(?!i)", phrase) else "a ") + phrase


def _open(style: str, noun: str, key: str) -> tuple[str, str]:
    """Return the text around a noun phrase for one style."""
    if style == "description":
        return noun[0].upper() + noun[1:], "."
    before, after = {
        "imperative": (("Find", "Show me", "Search for", "Find me"), "."),
        "minimal": (("Find",), "."),
        "conversational": (("I'm looking for", "I'd like", "I want", "I'm shopping for", "I need"), "."),
        "question": (("Can you find", "Could you show me", "Do you have", "Can you show me"), "?"),
    }[style]
    return f"{_pick(key + ':open', before)} {noun}", after


# --------------------------------------------------------------------------- MERIT

_PRODUCT = re.compile(r"<Product (\d+)>.*?</Product \1>", re.DOTALL)
_MERIT = re.compile(
    r"^Find a product of (?P<category>[\w ]+?) that (?:has|have) "
    r"(?P<conditions>(?:(?:,? and |, )?the same [\w/ -]+? (?:with|as in|as) \[REF\d\])+)"
    r",? (?P<lead>with|featuring|in) (?P<detail>[^.]+?)\.?$"
)
_CONDITION = re.compile(r"the same ([\w/ -]+?) (?:with|as in|as) \[REF(\d)\]")

# singular noun phrase or plural noun, and whether it is plural
MERIT_NOUNS: dict[str, tuple[tuple[str, ...], bool]] = {
    "pants": (("pants", "a pair of pants"), True),
    "shoes": (("shoes", "a pair of shoes"), True),
    "cloth": (("a garment", "a clothing item"), False),
    "phone": (("a phone",), False),
    "chair": (("a chair",), False),
    "handbag": (("a handbag",), False),
    "backpack": (("a backpack",), False),
    "headphone": (("headphones", "a pair of headphones"), True),
    "headphones": (("headphones", "a pair of headphones"), True),
    "suitcase": (("a suitcase",), False),
    "table": (("a table",), False),
}

# Attributes that a photo can show. The family links an attribute to words in the detail.
VISUAL_ATTRIBUTES: dict[str, tuple[str, str]] = {
    "color": ("color", "color"), "color tone": ("color tone", "color"),
    "material": ("material", "material"), "fabric": ("fabric", "material"),
    "upper material": ("upper material", "material"), "furniture material": ("furniture material", "material"),
    "texture": ("texture", "material"),
    "style": ("style", "style"), "product style": ("product style", "style"), "design": ("design", "style"),
    "pattern/print": ("pattern or print", "pattern"), "pattern print": ("pattern or print", "pattern"),
    "pattern": ("pattern", "pattern"), "embellishment": ("embellishment", "embellishment"),
    "closure type": ("closure type", "closure"), "closure": ("closure", "closure"),
    "fit": ("fit", "fit"), "shape": ("shape", "shape"),
    "shoe type": ("shoe type", "shoe"), "toe style": ("toe style", "toe"),
    "heel height": ("heel height", "heel"), "platform height": ("platform height", "heel"),
    "boot height": ("boot height", "heel"),
    "collar type": ("collar type", "neck"), "sleeve length": ("sleeve length", "sleeve"),
    "sleeve type": ("sleeve type", "sleeve"), "waist line": ("waistline", "waist"),
    "waistline": ("waistline", "waist"), "rise": ("rise", "waist"), "pockets": ("pockets", "pocket"),
    "inseam": ("inseam", "leg"), "bottom type": ("bottom type", "leg"),
    "hem": ("hem", "hem"), "hem shape": ("hem shape", "hem"),
    "strap type": ("strap type", "strap"), "bag type": ("bag type", "bag"),
    "handle type": ("handle type", "strap"), "compartments": ("compartments", "pocket"),
    "chair type": ("chair type", "chair"), "back type": ("back type", "back"), "arm type": ("arm type", "arm"),
    "table type": ("table type", "table"), "table base": ("table base", "base"),
    "number of drawers": ("number of drawers", "drawer"),
    "wheel type": ("wheel type", "wheel"), "lock type": ("lock type", "closure"),
    "number of cameras": ("number of cameras", "camera"), "form factor": ("form factor", "shape"),
    "ear placement": ("ear placement", "ear"),
}
_FAMILY_WORDS: dict[str, str] = {
    "color": r"colou?r\w*|shades?|tones?|hues?|palette|monochrom\w*|gradient|multicolor\w*|two-tone|dual-tone|"
             r"black|white|red|pink|green|yellow|blue|gr[ae]y|purple|orange|brown|navy|beige|cream|gold|golden|silver|"
             r"olive|pastel|neutral|earthy|muted|dark|light|wash|vibrant|bright|metallic|tan|teal|maroon|burgundy",
    "material": r"material|fabric|leather|denim|mesh|knit\w*|woven|wood\w*|metal|metallic|cork|lace|velvet|suede|"
                r"textur\w*|smooth|plush|glass|marble|fur|faux|canvas|corduroy|ribbed|quilted|satin|cotton|wool",
    "style": r"style\w*|casual|formal|sporty|classic|vintage|rugged|retro",
    "pattern": r"pattern\w*|print\w*|strip\w*|pinstripe\w*|floral|plaid|check\w*|geometric|graphic\w*|logo|text|"
               r"lettering|camouflage|animal|cartoon|character|solid|plain|motif\w*|abstract|polka",
    "embellishment": r"embellish\w*|embroider\w*|bow\w*|bead\w*|pearl\w*|sequin\w*|charm\w*|applique|patch\w*|buckle\w*|"
                     r"decorative|chain\w*|stud\w*|rhinestone\w*|crystal\w*",
    "closure": r"closure|button\w*|zip\w*|lace-up|laces|buckle\w*|slip-on|drawstring\w*|velcro|snap\w*|strap\w*|clasp|"
               r"lock\w*|flap|tie|elastic|hook\w*",
    "fit": r"fit\w*|relaxed|slim|loose|baggy|tailored|tapered|wide-leg|straight|skinny|oversized|silhouette|flared|leg\w*",
    "shape": r"shape\w*|round\w*|square|circular|rectangular|oval|curved|foldable|flip\w*|slim|compact|silhouette",
    "shoe": r"slip-on|sneaker\w*|sandal\w*|boot\w*|loafer\w*|slingback|high-top|low-top|slipper\w*|clog\w*|ankle",
    "toe": r"toe\w*|open-toe|closed-toe|pointed", "heel": r"heel\w*|platform|wedge|sole\w*|high-top|low-top|ankle|knee\w*",
    "neck": r"collar\w*|neck\w*|v-neck|hood\w*|mandarin|lapel\w*|turtleneck",
    "sleeve": r"sleeve\w*|sleeveless|strapless|off-shoulder|cuff\w*|puff\w*|shoulder",
    "waist": r"waist\w*|high-waist\w*|low-rise|high-rise|mid-rise|drawstring\w*|belt\w*|elastic",
    "pocket": r"pocket\w*|cargo|compartment\w*", "leg": r"leg\w*|wide-leg|ankle|cropped|length|flared|tapered|cuff\w*|knee\w*",
    "hem": r"hem\w*|cropped|length|ruffle\w*|frayed|slit|asymmetrical|raw", "strap": r"strap\w*|handle\w*|chain\w*|crossbody",
    "bag": r"tote|crossbody|clutch|bucket|satchel|top-handle", "chair": r"reclin\w*|swivel|gaming|folding|rocking",
    "back": r"back\w*|headrest", "arm": r"arm\w*", "table": r"folding|foldable|nesting|desk",
    "base": r"base|leg\w*|frame|pedestal|support", "drawer": r"drawer\w*|storage", "wheel": r"wheel\w*",
    "camera": r"camera\w*|lens\w*", "ear": r"ear\w*|cushion\w*",
}
_VAGUE = set(
    "a an the and with of in on for at to its unique sleek modern stylish design designs look style elegant minimalist "
    "minimal minimalistic classic trendy distinctive distinct aesthetic touch touches detail details detailing detailed "
    "appearance overall simple clean casual playful bold vibrant subtle decorative sophisticated contemporary timeless "
    "luxurious cozy comfortable finish accent accents element elements combination additional feature features smooth "
    "soft delicate intricate visible prominent silhouette color colors scheme palette tone tones shade hue neutral warm "
    "rich sporty lightweight compact slim streamlined texture textured pattern patterns contrasting contrast fit "
    "embellishments embellishment multiple sole construction shape surface profile".split()
)
_DETAIL_BLOCK = re.compile(
    r"\b(different|similar|same|than|match\w*|options?|variety|included|includes|for|suitable|capacity|storage|battery|"
    r"enhanced|upgraded|added|convenient|refreshing|flavou?r|that|which|is|are|but|without|no|not|or|number|variation|"
    r"like|resembling|size|sizes|set|pack|theme|themed|focus|layout|placement|setup|brand\w*|label|tag|high-quality|"
    r"breathable|durable|durability|features?|comfort|support|lighter|darker|longer|shorter|larger|smaller|thicker|thinner|softer|slimmer|"
    r"higher|lower|looser|tighter|brighter|bolder|wider|deeper|richer|simpler|taller|fuller|finer|more|less|slightly|additional|extra|"
    r"youthful|fun|dynamic|mix|blend|featuring|with)\b|\d"
)
_MASS = ("stitching", "embroidery", "detailing", "lacing", "piping", "trim", "lace", "lettering", "text", "quilting",
         "ruching", "fringe", "padding", "upholstery", "hardware", "tufting", "beading")


@dataclass(slots=True, frozen=True)
class MeritParts:
    category: str
    attributes: tuple[str, ...]
    lead: str
    detail: str

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(VISUAL_ATTRIBUTES[a][0] for a in self.attributes)


def merit_text(released: str) -> str:
    """Replace each inline product title by its ordered reference tag."""
    return " ".join(_PRODUCT.sub(lambda m: f"[REF{m[1]}]", released).split())


def _bare_plural(detail: str) -> bool:
    first = re.split(r" and |, (?=\w+ \w)| on | at | along | down | around | across ", detail)[0].split()
    return first[-1] in _MASS or bool(re.search(r"(?<!s)s$", first[-1]))


def parse_merit(released: str, references: int) -> MeritParts | None:
    """Parse one released instruction, keeping only visible and non-contradictory conditions."""
    match = _MERIT.match(merit_text(released))
    if not match or match["category"] not in MERIT_NOUNS:
        return None
    pairs = _CONDITION.findall(match["conditions"])
    names = [name for name, _ in pairs]
    if [int(n) for _, n in pairs] != list(range(1, references + 1)) or not 2 <= references <= 3:
        return None
    if any(name not in VISUAL_ATTRIBUTES for name in names):
        return None
    families = [VISUAL_ATTRIBUTES[name][1] for name in names]
    if len(set(families)) != len(families):
        return None
    detail = match["detail"].strip(" ,")
    words = re.findall(r"[a-z'-]+", detail)
    if detail != detail.lower() or not 2 <= len(words) <= 12 or _DETAIL_BLOCK.search(detail) or _ARTICLE.search(detail):
        return None
    if not set(words) - _VAGUE:
        return None
    if any(re.search(rf"\b(?:{_FAMILY_WORDS[f]})\b", detail) for f in families):
        return None
    if match["category"] == "pants" and re.search(r"\b(?:skirt|dress|sleeve\w*|collar|neckline)\b", detail):
        return None
    if match["lead"] == "in":
        if not re.match(r"an? ", detail):
            return None
    elif not re.match(r"(?:an?|two|three|four|multiple) ", detail) and not _bare_plural(detail):
        return None
    if detail.count(",") > 1 or detail.count(" and ") > 1:
        return None
    return MeritParts(match["category"], tuple(names), match["lead"], detail)


def rewrite_merit(parts: MeritParts, style: str, key: str) -> str:
    """Write one natural request. Every condition and the detail are copied from ``parts``."""
    nouns, plural = MERIT_NOUNS[parts.category]
    noun = _pick(key + ":noun", nouns)
    refs = [f"[REF{i}]" for i in range(1, len(parts.names) + 1)]
    plural = plural and not noun.startswith("a pair")
    same = _join([f"the same {a} as {r}" for a, r in zip(parts.names, refs, strict=True)])
    of = _join([f"the {a} of {r}" for a, r in zip(parts.names, refs, strict=True)])
    listed = ", ".join(f"the {a} of {r}" for a, r in zip(parts.names, refs, strict=True))
    match = _join([f"{r} in {a}" for a, r in zip(parts.names, refs, strict=True)])
    detail, matches = parts.detail, "match" if plural else "matches"
    if style == "minimal":
        have = "have" if plural else "has"
        head, end = _open(style, noun, key)
        return f"{head} that {have} {same}, {'in' if parts.lead == 'in' else 'with'} {detail}{end}"
    # "the color of [REF1], the fit of [REF2] and a chunky sole" only reads well for one detail.
    last = f", featuring {detail}" if " and " in detail else f" and {detail}"
    if parts.lead == "in":
        frames = [f" in {detail}, with {same}", f" in {detail} that {matches} {match}", f" with {same}, in {detail}",
                  f" in {detail}, with {of}"]
    else:
        frames = [f" with {detail}, matching {match}",
                  f" with {same}, featuring {detail}", f" that {matches} {match}, with {detail}",
                  f" featuring {detail}, with {same}"]
        if " and " not in detail:
            frames.append(f" with {listed} and {detail}")
        if len(refs) == 2 and parts.attributes[1] == "color":
            frames += [f" featuring {detail}, with the same {parts.names[0]} as {refs[0]} and in the color of {refs[1]}"] * 2
        if len(refs) == 2 and parts.attributes[0] == "color":
            frames += [f" in the same color as {refs[0]}, with the same {parts.names[1]} as {refs[1]}{last}"] * 2
        if len(refs) == 2 and parts.attributes[0] in ("material", "fabric"):
            frames += [f" made of the same {parts.names[0]} as {refs[0]}, with the same {parts.names[1]} as {refs[1]}"
                       f"{last}"] * 2
    head, end = _open(style, noun, key)
    if style in ("conversational", "imperative") and int(sha256(f"{key}:split".encode()).hexdigest(), 16) % 5 == 0:
        subject = "They" if plural or noun.startswith("a pair") else "It"
        return f"{head} {'in' if parts.lead == 'in' else 'with'} {detail}. {subject} should have {same}."
    return head + _pick(key + ":frame", frames) + end


def merit_faults(parts: MeritParts, text: str) -> list[str]:
    """Independent check that a finished sentence keeps every released condition exactly once."""
    faults = []
    if re.findall(r"\[REF\d\]", text) != [f"[REF{i}]" for i in range(1, len(parts.names) + 1)]:
        faults.append("reference tags")
    if text.count(parts.detail) != 1:
        faults.append("detail")
    pieces = re.split(r"\[REF\d\]", text.replace(parts.detail, ""))
    for i, name in enumerate(parts.names):
        around = pieces[i].rsplit(",", 1)[-1] + " | " + pieces[i + 1]
        if not re.search(rf"\b{re.escape(name)}\b", around):
            faults.append(f"attribute {name}")
    if not any(noun.removeprefix("a ") in text.lower() for noun in MERIT_NOUNS[parts.category][0]):
        faults.append("category")
    return faults + _surface_faults(text)


def _surface_faults(text: str) -> list[str]:
    faults = []
    if _ARTICLE.search(text):
        faults.append("article")
    if re.search(r"\b(\w+) \1\b|\s[,.?]|  |,,", text, re.IGNORECASE):
        faults.append("repetition or spacing")
    if not re.fullmatch(r"[A-Z][\x20-\x7e]{15,260}[.?]", text):
        faults.append("shape")
    return faults


# ----------------------------------------------------------------------- FashionIQ

FASHION_NOUNS = {"dress": "dress", "shirt": "shirt", "toptee": "top"}
_COLORS = ("black|white|blue|red|pink|green|yellow|purple|brown|orange|gray|navy|navy blue|royal blue|beige|tan|teal|cream|"
           "maroon|burgundy|turquoise|coral|gold|silver|olive|olive green|peach|mint green|lavender")
_COLOR = re.compile(rf"(?:(?:solid|dark|light|bright|pale|all|mostly) )?(?:{_COLORS})")
_SHADE = {"darker": "darker", "lighter": "lighter", "brighter": "brighter"}
_ADJECTIVES: dict[str, tuple[str, str]] = {  # word -> (family, attributive form)
    "longer": ("length", "longer"), "shorter": ("length", "shorter"), "knee length": ("length", "knee-length"),
    "knee-length": ("length", "knee-length"), "floor length": ("length", "floor-length"),
    "sleeveless": ("sleeve", "sleeveless"), "strapless": ("sleeve", "strapless"),
    "long sleeved": ("sleeve", "long-sleeved"), "long-sleeved": ("sleeve", "long-sleeved"),
    "short sleeved": ("sleeve", "short-sleeved"), "short-sleeved": ("sleeve", "short-sleeved"),
    "striped": ("pattern", "striped"), "floral": ("pattern", "floral"), "plain": ("pattern", "plain"),
    "patterned": ("pattern", "patterned"), "plaid": ("pattern", "plaid"), "checkered": ("pattern", "checkered"),
    "polka dotted": ("pattern", "polka-dot"), "solid": ("pattern", "solid-colored"),
    "solid colored": ("pattern", "solid-colored"), "more colorful": ("color", "more colorful"),
    "less colorful": ("color", "less colorful"), "colorful": ("color", "colorful"),
    "multicolored": ("color", "multicolored"), "multi-colored": ("color", "multicolored"),
    "belted": ("belt", "belted"), "collared": ("neck", "collared"), "v-neck": ("neck", "v-neck"),
    "sheer": ("fabric", "sheer"), "more sheer": ("fabric", "sheerer"), "shiny": ("fabric", "shiny"),
    "more fitted": ("fit", "more fitted"), "less fitted": ("fit", "less fitted"), "fitted": ("fit", "fitted"),
    "tighter": ("fit", "tighter"), "looser": ("fit", "looser"), "more revealing": ("fit", "more revealing"),
    "less revealing": ("fit", "less revealing"), "flowing": ("fit", "flowing"), "flowy": ("fit", "flowy"),
    "ruffled": ("ruffle", "ruffled"), "pleated": ("ruffle", "pleated"), "lacy": ("lace", "lacy"),
}
_NOUNS: dict[str, tuple[str, str]] = {  # head noun -> (family, number: s, p or m)
    "sleeves": ("sleeve", "p"), "straps": ("sleeve", "p"), "neckline": ("neck", "s"), "neck": ("neck", "s"),
    "v-neck": ("neck", "s"), "collar": ("neck", "s"), "buttons": ("button", "p"), "belt": ("belt", "s"),
    "pockets": ("pocket", "p"), "pocket": ("pocket", "s"), "stripes": ("pattern", "p"), "pattern": ("pattern", "s"),
    "print": ("pattern", "s"), "polka dots": ("pattern", "p"), "flowers": ("pattern", "p"), "graphic": ("pattern", "s"),
    "graphics": ("pattern", "p"), "logo": ("pattern", "s"), "text": ("pattern", "m"), "lettering": ("pattern", "m"),
    "ruffles": ("ruffle", "p"), "lace": ("lace", "m"), "bow": ("bow", "s"), "zipper": ("zipper", "s"),
    "hem": ("hem", "s"), "hemline": ("hem", "s"), "trim": ("hem", "m"), "hood": ("neck", "s"),
}
_NOUN_WORDS = set((
    "longer shorter long short thin thick thinner thicker wide wider spaghetti cap three-quarter elbow-length round scoop "
    "square high low v halter deep crew boat bright dark light floral striped plaid geometric animal leopard zebra "
    "paisley abstract tribal graphic horizontal vertical diagonal button-down larger smaller large small colorful "
    "contrasting black white blue red pink green yellow purple brown orange gray navy beige tan teal gold silver "
    "sheer lace ruffled chest front waist asymmetrical flared full crossed shoulder puffy polka-dot").split())
_COUNTABLE_MORE = {"buttons", "stripes", "flowers", "pockets", "ruffles", "polka dots", "graphics"}
_PLACES = re.compile(r" (?:on|at|around|across|down) the (?:front|chest|waist|back|center|middle|bottom|top|hem|neckline|sleeves|"
                     r"shoulders|side)$")
_BAD_PAIRS = {("sleeves", w) for w in "round scoop square high low v deep crew boat halter spaghetti graphic large small horizontal "
              "vertical chest front waist flowers floral".split()} | {
    ("straps", w) for w in "cap three-quarter elbow-length round scoop square v deep crew boat graphic full puffy long short".split()} | {
    (n, w) for n in ("neckline", "neck", "collar") for w in "longer shorter long short thin thick thinner thicker cap spaghetti "
    "three-quarter elbow-length horizontal vertical chest front waist larger smaller graphic".split()}


@dataclass(slots=True)
class FashionParts:
    category: str
    colors: list[str] = field(default_factory=list)
    shade: str = ""
    adjectives: list[tuple[str, str]] = field(default_factory=list)  # (family, form)
    details: list[tuple[str, str]] = field(default_factory=list)  # (family, noun phrase)

    @property
    def families(self) -> set[str]:
        found = {f for f, _ in (*self.adjectives, *self.details)}
        return found | ({"color"} if self.colors or self.shade else set())


def _normalize_caption(text: str) -> str:
    text = " ".join(text.lower().replace("grey", "gray").strip(" .").split())
    text = re.sub(r"\bcolour", "color", text)
    text = re.sub(r"\bcolorfull?\b", "colorful", text)
    text = re.sub(r"\b(?:3/4|three quarter|3/4th)(?: length)?(?= sleeve)", "three-quarter", text)
    text = re.sub(r"\bsleeve\b(?!d|-)", "sleeves", text)
    text = re.sub(r"\bv neck\b", "v-neck", text)
    text = re.sub(r"\bpolka dot (?=pattern|print)", "polka-dot ", text)
    text = re.sub(r"\bin color\b|(?<=\w) colored\b(?! with \w+ color)|(?<=\w)-colored\b", "", text)
    return " ".join(re.sub(r"\b(solid|multi)$", r"\1 colored" if text.endswith("solid") else r"\1", text).split())


def _noun_phrase(text: str) -> tuple[str, str] | None:
    place = _PLACES.search(text)
    core = text[:place.start()] if place else text
    determiner = re.match(r"(?:(an?|no|more|less|fewer|different) )?(.+)", core)
    lead, rest = determiner[1] or "", determiner[2]
    head = next((n for n in sorted(_NOUNS, key=len, reverse=True) if rest == n or rest.endswith(" " + n)), None)
    if head is None:
        return None
    family, number = _NOUNS[head]
    modifiers = rest[:-len(head)].split()
    if any(w not in _NOUN_WORDS or (head, w) in _BAD_PAIRS for w in modifiers) or len(modifiers) > 2:
        return None
    if len(set(modifiers)) != len(modifiers) or (head == "neck" and not modifiers) or (head == "sleeves" and lead == "different"):
        return None
    phrase = " ".join([*modifiers, head])
    if number == "p":
        if lead in ("a", "an"):
            return None
        if lead in ("more", "less", "fewer"):
            if head not in _COUNTABLE_MORE or modifiers:
                return None
            lead = "more" if lead == "more" else "fewer"
        if head in ("sleeves", "straps") and not modifiers and lead not in ("no", ""):
            return None
    elif number == "s":
        if lead in ("more", "less", "fewer"):
            return None
        if lead == "different":
            phrase, lead = "different " + phrase, ""
        if lead != "no":
            phrase, lead = _article(phrase), ""
    elif lead in ("a", "an", "fewer", "different"):
        return None
    if head in ("hem", "hemline", "print", "pattern", "neckline", "collar") and not modifiers and lead != "no" and "different" not in phrase:
        if head not in ("collar",):
            return None
    return family, " ".join(filter(None, (lead, phrase))) + (place[0] if place else "")


def parse_caption(caption: str, category: str) -> FashionParts | None:
    """Parse one annotator caption completely, or return None."""
    text = _normalize_caption(caption)
    parts = FashionParts(category)
    mode = ""
    for clause in re.split(r",? and (?=(?:is|has|with) )|, (?=(?:is|has|with) )| (?=with )", text):
        match = re.fullmatch(r"(is|has|with) (.+)", clause)
        if not match:
            return None
        mode = match[1]
        for item in re.split(r",? and |, ", match[2]):
            item = item.strip()
            color = re.fullmatch(rf"(?:an? )?({_COLOR.pattern})(?: color)?", item)
            if mode == "is" or (color and item.endswith(" color")):
                if color:
                    parts.colors.append(color[1])
                elif item in _SHADE and not parts.shade:
                    parts.shade = item
                elif item in _ADJECTIVES:
                    parts.adjectives.append(_ADJECTIVES[item])
                else:
                    return None
            elif item in ("a darker color", "a lighter color", "a brighter color") and not parts.shade:
                parts.shade = item.split()[1]
            else:
                phrase = _noun_phrase(item)
                if phrase is None:
                    return None
                parts.details.append(phrase)
    listed = [f for f, _ in (*parts.adjectives, *parts.details)]
    if len(set(listed)) != len(listed) or len(set(parts.colors)) != len(parts.colors) or len(parts.colors) > 3:
        return None
    if "color" in listed and (parts.colors or parts.shade):
        return None
    if len(parts.colors) > 1 and (parts.shade or any(" " in c for c in parts.colors)):
        return None
    if any(c.startswith(("solid", "all")) for c in parts.colors) and "pattern" in listed:
        return None
    if parts.shade and any(c.split()[0] in ("dark", "light", "bright", "pale", "solid", "all", "mostly") for c in parts.colors):
        return None
    if ("solid-colored" in (form for _, form in parts.adjectives)) and parts.colors:
        parts.adjectives = [a for a in parts.adjectives if a[1] != "solid-colored"]
        if len(parts.colors) != 1 or " " in parts.colors[0]:
            return None
        parts.colors = ["solid " + parts.colors[0]]
    parts.colors = [re.sub(r"^all ", "all-", c) for c in parts.colors]
    return parts if parts.families else None


def _annotators_disagree(captions: list[str]) -> bool:
    """Drop pairs whose two captions cannot both describe the same target."""
    texts = [_normalize_caption(c) for c in captions]
    if any(re.search(r"\b(skirt|pants|shorts|jacket|coat|jumpsuit|romper|suit|scarf|bra|swimsuit|bikini)\b", t) for t in texts):
        return True
    bare = [bool(re.search(r"sleeveless|strapless|(?:no|without|not have) (?:any )?sleeves", t)) for t in texts]
    armed = [bool(re.search(r"(?<!no )(?<!without )sleeve[sd]\b", t)) for t in texts]
    colors = [set(re.findall(rf"\b(?:{_COLORS})\b", t)) for t in texts]
    shades = {w for t in texts for w in re.findall(r"\b(darker|lighter)\b", t)}
    lengths = {w for t in texts for w in re.findall(r"(?:is|and) (longer|shorter)\b(?! \w*\s?sleeve)", t)}
    return ((any(bare) and any(armed)) or len(shades) > 1 or len(lengths) > 1
            or (all(colors) and not set.intersection(*colors)))


def parse_fashion(captions: list[str], category: str) -> FashionParts | None:
    """Combine two annotator captions only where they describe different attribute families."""
    if _annotators_disagree(captions):
        return None
    parsed = [p for p in (parse_caption(c, category) for c in captions) if p]
    if not parsed:
        return None
    parsed.sort(key=lambda p: -len(p.families))
    best = parsed[0]
    for other in parsed[1:]:
        known = best.families
        solid = any(c.startswith(("solid", "all")) for c in (*best.colors, *other.colors))
        if "color" not in known and (other.colors or other.shade) and not ("pattern" in known and solid):
            best.colors, best.shade = other.colors, other.shade
        for name in ("adjectives", "details"):
            for family, form in getattr(other, name):
                blocked = family in known or (family == "pattern" and solid)
                if not blocked and len(best.families) < 4:
                    getattr(best, name).append((family, form))
    named = any(re.search(rf"\b(?:{_COLORS})\b", _normalize_caption(c)) for c in captions)
    if named and not best.colors and "color" in best.families:
        return None
    count = len(best.families)
    if not 2 <= count <= 4 or not best.families & {"color", "pattern", "sleeve", "neck", "belt", "button", "lace", "ruffle"}:
        return None
    return best


def rewrite_fashion(parts: FashionParts, style: str, key: str) -> str:
    """Write one natural request from the parsed attributes."""
    order = ("length", "fit", "color", "fabric", "sleeve", "neck", "belt", "ruffle", "lace")
    before = [form for family, form in sorted(
        (a for a in parts.adjectives if a[0] != "pattern"), key=lambda a: order.index(a[0]))]
    graded = [f for f in before if f.endswith("er") or f.startswith(("more", "less"))]
    fixed = [f for f in before if f not in graded]
    colors = _join(parts.colors) if parts.colors else ""
    if colors and parts.shade:
        graded = [f"{', '.join([*graded, parts.shade])}"]
    pattern = [form for family, form in parts.adjectives if family == "pattern"]
    words = " ".join(filter(None, (", ".join(graded), " ".join(fixed), colors, " ".join(pattern), FASHION_NOUNS[parts.category])))
    phrase = _article(words)
    if parts.shade and not colors:
        phrase += f" in a {parts.shade} color"
    if parts.details:
        phrase += " with " + _join([p for _, p in parts.details])
    head, end = _open(style, phrase, key)
    return head + end


def fashion_faults(parts: FashionParts, text: str) -> list[str]:
    """Check that every parsed attribute is still present."""
    needed = [*parts.colors, *filter(None, [parts.shade]), *(f for _, f in parts.adjectives), *(p for _, p in parts.details)]
    faults = [f"missing {n}" for n in needed if n not in text.lower()]
    return faults + _surface_faults(text)

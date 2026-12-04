"""Rule-based generator of Swedish grammatical errors.

Each error function takes a text and a random generator and returns the corrupted
text, or None if the rule does not apply to that text. The rules target the error
types that are typical of Swedish learner text: grammatical gender, adjective
agreement, definiteness, verb forms, pronoun case, word order (V2 and adverb
placement), prepositions and split compounds. They work on surface patterns rather
than a parser, so they are fast and transparent but occasionally produce an
unusual sentence that is still grammatical (see the Limitations section of the paper).
"""

import random
import re
from typing import Callable, Optional

L = r"[^\W\d_]"  # one letter (handles å, ä, ö)
W = L + "+"  # a word made of letters only
SUBJ = r"(?:jag|du|han|hon|vi|ni|de|man|det|den)"
ADVERBS = r"(?:inte|aldrig|alltid|ofta|redan|bara|också|snart|gärna|nog|kanske)"
MODALS = r"(?:kan|ska|skall|måste|vill|bör|får|kunde|skulle|ville|borde|brukar|behöver|började|slutade|lyckades)"
SUBORD = r"(?:att|som|om|eftersom|när|medan|innan|fast|därför att|trots att)"


def _keep_case(old: str, new: str) -> str:
    return new[:1].upper() + new[1:] if old[:1].isupper() else new


def _sub_one(pattern: str, repl: Callable[[re.Match], Optional[str]], text: str,
             rng: random.Random, flags: int = re.IGNORECASE) -> Optional[str]:
    """Apply `repl` to one randomly chosen match of `pattern`. `repl` may return None to skip."""
    matches = list(re.finditer(pattern, text, flags))
    rng.shuffle(matches)
    for m in matches:
        new = repl(m)
        if new is not None and new != m.group(0):
            return text[:m.start()] + new + text[m.end():]
    return None


def _swap_words(table: dict[str, list[str]]):
    """Error that replaces one word from `table` with one of its confusable alternatives."""
    words = "|".join(sorted(table, key=len, reverse=True))

    def apply(text, rng):
        def repl(m):
            w = m.group(0)
            return _keep_case(w, rng.choice(table[w.lower()]))
        return _sub_one(rf"\b(?:{words})\b", repl, text, rng)
    return apply


gender = _swap_words({  # en/ett-words: 'ett timme', 'din konto'
    "en": ["ett"], "ett": ["en"], "min": ["mitt"], "mitt": ["min"], "din": ["ditt"], "ditt": ["din"],
    "sin": ["sitt"], "sitt": ["sin"], "vår": ["vårt"], "vårt": ["vår"], "någon": ["något"],
    "något": ["någon"], "ingen": ["inget"], "inget": ["ingen"], "denna": ["detta"], "detta": ["denna"],
})

pronoun_case = _swap_words({  # 'dem flesta', 'mig tycker'
    "de": ["dem"], "dem": ["de"], "jag": ["mig"], "mig": ["jag"], "vi": ["oss"], "oss": ["vi"],
    "han": ["honom"], "honom": ["han"], "hon": ["henne"], "henne": ["hon"],
})

reflexive = _swap_words({  # 'De sålde deras hus' instead of 'sitt hus'
    "sin": ["hans", "hennes", "deras"], "sitt": ["hans", "hennes", "deras"], "sina": ["hans", "hennes", "deras"],
})

preposition = _swap_words({  # 'bott på Sverige', 'vänta för bussen'
    "i": ["på"], "på": ["i", "om"], "till": ["för", "på"], "för": ["till", "av"], "av": ["från", "med"],
    "från": ["av"], "om": ["på", "för"], "med": ["av", "till"], "vid": ["på", "i"], "över": ["på", "om"],
})

pronoun_gender = _swap_words({"den": ["det"], "det": ["den"]})  # 'datorn ... det knappt klarar'


def adjective_agreement(text, rng):
    """'ett stort hus' -> 'ett stor hus', 'två stora hundar' -> 'två stor hundar', 'en ny bil' -> 'en nytt bil'."""
    def neuter(m):  # drop the neuter -t
        return f"{m.group(1)} {m.group(2)[:-1]} {m.group(3)}"

    def plural(m):  # drop the plural -a
        return f"{m.group(1)} {m.group(2)[:-1]} {m.group(3)}"

    def common(m):  # add a wrong neuter -t
        return f"{m.group(1)} {m.group(2)}t {m.group(3)}"

    rules = [
        (rf"\b(ett|mitt|ditt|sitt|vårt|inget|något|ett så|ett mycket)\s+({W}t)\s+({W})\b", neuter),
        (rf"\b(två|tre|fyra|fem|många|flera|alla|några|de|dessa|mina|dina|sina|våra)\s+({L}{{3,}}a)\s+({W}er|{W}ar|{W}or|{W}en|{W}na)\b", plural),
        (rf"\b(en|min|din|sin|ingen|någon)\s+({W}(?:ig|lig|sk|ell|ad|stor|ny|bra|röd|dyr|gammal))\s+({W})\b", common),
    ]
    rng.shuffle(rules)
    for pattern, fn in rules:
        out = _sub_one(pattern, fn, text, rng)
        if out:
            return out
    return None


def definiteness(text, rng):
    """'den nya butiken' -> 'den nya butik', 'det stora huset' -> 'det stora hus'."""
    def repl(m):
        noun = m.group(3)
        if len(noun) < 5:
            return None
        return f"{m.group(1)} {m.group(2)} {noun[:-2]}"
    return _sub_one(rf"\b(den|det)\s+({W}a)\s+({W}(?:en|et))\b", repl, text, rng)


def verb_form(text, rng):
    """Wrong verb forms: after a modal ('brukar springer'), after a subject ('Han köpa'),
    and truncated past tense or participles ('berättad ofta', 'rummet var städad')."""
    def after_modal(m):
        verb = m.group(3)
        if len(verb) < 4 or not verb.endswith("a"):
            return None
        new = verb[:-1] + "er" if rng.random() < 0.5 else verb + "r"
        return f"{m.group(1)} {m.group(2) or ''}{new}"

    def after_subject(m):
        verb = m.group(2)
        if verb.lower() in {"över", "under", "efter", "sedan", "eller", "är", "var", "per", "senare", "tidigare"}:
            return None
        if verb.endswith("ar"):
            new = verb[:-1]          # pratar -> prata
        elif verb.endswith("er"):
            new = verb[:-2] + "a"    # köper -> köpa
        else:
            return None
        return f"{m.group(1)} {new}"

    def past(m):
        return m.group(1) + m.group(2)[:-1]  # berättade -> berättad, flyttade -> flyttad

    rules = [
        (rf"\b({MODALS})\s+((?:{ADVERBS}\s+)?)({W})\b", after_modal),
        (rf"\b({SUBJ})\s+({W}(?:ar|er))\b", after_subject),
        (rf"\b()({L}{{2,}}ade)\b", past),
    ]
    rng.shuffle(rules)
    for pattern, fn in rules:
        out = _sub_one(pattern, fn, text, rng)
        if out:
            return out
    return None


TIME_MARKERS = r"\b(?:förra|i går|igår|i förrgår|för \w+ sedan|år \d{4}|\d{4})\b"


def tense(text, rng):
    """Present tense in a clearly past context: 'Förra året reser vi' (should be 'reste')."""
    if not re.search(TIME_MARKERS, text, re.IGNORECASE):
        return None

    def repl(m):
        verb = m.group(0)
        if verb.lower().endswith("ade") and len(verb) > 5:
            return verb[:-3] + "ar"      # flyttade -> flyttar
        if verb.lower().endswith("te") and len(verb) > 4:
            return verb[:-2] + "er"      # reste -> reser
        swaps = {"var": "är", "hade": "har", "gick": "går", "kom": "kommer", "såg": "ser", "fick": "får",
                 "blev": "blir", "gjorde": "gör", "tog": "tar", "sa": "säger", "sade": "säger", "kunde": "kan"}
        return _keep_case(verb, swaps[verb.lower()]) if verb.lower() in swaps else None
    return _sub_one(rf"\b{W}\b", repl, text, rng)


NOT_VERBS = {"när", "under", "över", "efter", "eller", "tills", "mer", "där", "här", "för", "sedan", "vidare",
             "bakom", "omkring", "enligt", "hur", "ur", "per", "mellan", "innan", "medan", "dess", "hennes", "hans",
             "vars", "deras", "ens", "flera", "fler", "tidigare", "senare", "kvar", "igår", "idag", "alls", "ner"}

COMMON_VERBS = {"är", "var", "har", "hade", "kan", "kunde", "ska", "skulle", "vill", "ville", "måste", "får", "fick",
                "gick", "går", "kom", "tog", "såg", "blev", "blir", "gjorde", "gör", "sa", "sade", "satt", "låg",
                "stod", "fanns", "finns", "bor", "bodde", "bör", "borde", "vet", "visste", "tror", "trodde"}


def v2_word_order(text, rng):
    """Break verb-second order after a fronted phrase: 'Igår gick jag' -> 'Igår jag gick'."""
    no_inversion = {"att", "som", "om", "när", "och", "men", "eller", "för", "så", "eftersom", "medan", "innan",
                    "jag", "du", "han", "hon", "vi", "ni", "de", "man", "det", "den"}

    def repl(m):
        before, verb, subj = m.group(1), m.group(2), m.group(3)
        looks_finite = verb.lower() in COMMON_VERBS or re.search(r"(?:ar|er|ir|de|te|dde)$", verb)
        if before.lower() in no_inversion or verb.lower() in NOT_VERBS or not looks_finite:
            return None  # subordinate clause or subject-first clause: no inversion to break
        return f"{before} {subj} {verb}"
    pattern = rf"\b({W})\s+({W})\s+({SUBJ})\b"
    return _sub_one(pattern, repl, text, rng, flags=0)


def adverb_placement(text, rng):
    """Wrong position of 'inte' and similar adverbs.
    Subordinate clause: 'att han inte kommer' -> 'att han kommer inte'.
    Main clause:        'Jag kommer inte'     -> 'Jag inte kommer'."""
    def subordinate(m):
        return f"{m.group(1)} {m.group(2)} {m.group(4)} {m.group(3)}"

    def main(m):
        return f"{m.group(1)} {m.group(3)} {m.group(2)}"

    rules = [
        (rf"\b({SUBORD})\s+({SUBJ}|{W})\s+({ADVERBS})\s+({W})\b", subordinate),
        (rf"(?:^|(?<=[.!?]\s))(Jag|Du|Han|Hon|Vi|Ni|De|Man|Det|Den)\s+({W})\s+({ADVERBS})\b", main),
    ]
    rng.shuffle(rules)
    for pattern, fn in rules:
        out = _sub_one(pattern, fn, text, rng, flags=0)
        if out:
            return out
    return None


def split_compound(text, rng):
    """Split a long compound word, a very common Swedish error: 'sjuksköterska' -> 'sjuk sköterska'."""
    def repl(m):
        w = m.group(0)
        if w[0].isupper() and m.start() != 0:
            return None  # likely a proper noun
        # cut after a linking -s (fotbolls|match), the most common compound boundary
        cuts = [i + 1 for i in range(4, len(w) - 5)
                if w[i] == "s" and w[i - 1] not in "s" and w[i + 1] not in "aeiouyåäös"]
        if not cuts:
            return None
        cut = rng.choice(cuts)
        return w[:cut] + " " + w[cut:]
    return _sub_one(rf"\b{L}{{11,}}\b", repl, text, rng)


def drop_word(text, rng):
    """Drop a function word: 'Jag tror att det regnar' -> 'Jag tror det regnar'."""
    def repl(m):
        return ""
    out = _sub_one(r"\b(?:att|som|är|har|en|ett|det|sig|på|om|till)\s", repl, text, rng)
    return out


def swap_adjacent(text, rng):
    """Swap two neighbouring words (generic word order error)."""
    words = text.split(" ")
    if len(words) < 4:
        return None
    i = rng.randrange(1, len(words) - 2)  # keep the first and last word in place
    if not (words[i].isalpha() and words[i + 1].isalpha()):
        return None
    words[i], words[i + 1] = words[i + 1], words[i]
    return " ".join(words)


ERRORS: dict[str, Callable] = {
    "gender": gender, "adjective_agreement": adjective_agreement, "definiteness": definiteness,
    "verb_form": verb_form, "tense": tense, "pronoun_case": pronoun_case, "reflexive": reflexive,
    "pronoun_gender": pronoun_gender, "v2_word_order": v2_word_order, "adverb_placement": adverb_placement,
    "preposition": preposition, "split_compound": split_compound, "drop_word": drop_word,
    "swap_adjacent": swap_adjacent,
}
GENERIC = {"drop_word", "swap_adjacent"}  # always applicable, used less often


def corrupt(text: str, n_errors: int, rng: random.Random) -> tuple[Optional[str], list[str]]:
    """Insert up to `n_errors` distinct errors. Returns (text, error names), or (None, []) if no rule applied."""
    names = list(ERRORS)
    rng.shuffle(names)
    names.sort(key=lambda n: (n in GENERIC) and rng.random() < 0.7)  # prefer the specific rules
    applied = []
    for name in names:
        if len(applied) == n_errors:
            break
        out = ERRORS[name](text, rng)
        if out and out != text:
            text, applied = re.sub(r"\s{2,}", " ", out).strip(), applied + [name]
    if not applied:
        return None, []
    if text[0].islower():
        text = text[0].upper() + text[1:]
    return text, applied

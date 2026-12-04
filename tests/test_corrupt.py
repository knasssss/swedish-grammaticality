import random

from corrupt import ERRORS, corrupt

CASES = {
    "gender": "Det tog en timme att köra hem.",
    "adjective_agreement": "Ett stort träd föll över vägen.",
    "definiteness": "Den svenska sommaren är kort.",
    "verb_form": "Jag brukar springa tre gånger i veckan.",
    "tense": "Förra året reste vi till Japan.",
    "pronoun_case": "De flesta kom i tid.",
    "reflexive": "De sålde sitt hus.",
    "v2_word_order": "Igår gick jag till affären.",
    "adverb_placement": "Han sa att han inte hade sett filmen.",
    "preposition": "Vi har bott i Sverige i tre år.",
    "split_compound": "Hon målade vardagsrummet ljusblått.",
}


def test_each_rule_changes_its_example():
    for name, text in CASES.items():
        out = ERRORS[name](text, random.Random(0))
        assert out is not None and out != text, name


def test_corrupt_is_reproducible_and_counts_errors():
    text = "Igår gick jag till affären eftersom jag inte hade någon mjölk kvar."
    a, b = corrupt(text, 3, random.Random(1)), corrupt(text, 3, random.Random(1))
    assert a == b
    assert a[0] != text and len(a[1]) == 3


def test_rules_return_none_when_not_applicable():
    assert ERRORS["tense"]("Jag gillar katter.", random.Random(0)) is None

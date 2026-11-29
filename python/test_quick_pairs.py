#!/usr/bin/env python3
"""Tests for quick_pairs.py. Standard library only:

    python3 python/test_quick_pairs.py
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True

import quick_pairs as qp

GUARD = qp.EvalGuard.from_file(qp.EVAL_FILE)
BENCHMARK = [json.loads(line) for line in open(qp.EVAL_FILE, encoding="utf-8")]


def benchmark_question(item: dict) -> str:
    return item["context"][len("Question: ") : -len("\nAnswer:")]


def test_who_or_what_follows_the_sentence():
    cases = [
        # Life dates and a person noun: who, in the tense of the sentence.
        (
            "Albert Einstein",
            "Albert Einstein (14 March 1879 – 18 April 1955) was a German-born physicist. He "
            "developed the theory of relativity.",
            "Who was Albert Einstein?",
        ),
        (
            "Michael Sheen",
            "Michael Sheen (born 5 February 1969) is a Welsh actor.  He was first a stage actor.",
            "Who is Michael Sheen?",
        ),
        # No dates, but a person noun and "She" opening the next sentence.
        (
            "Jaime Pressly",
            "Jaime Pressly is an American model and actress. She was born in North Carolina.",
            "Who is Jaime Pressly?",
        ),
        ("April", "April (Apr.) is the fourth month of the year. It has 30 days.", "What is April?"),
        ("Ionia", "Ionia was a region in the west of Asia Minor.", "What was Ionia?"),
        # A leading article is kept, in lowercase.
        (
            "Nail bomb",
            "A nail bomb is a weapon that is made of a bag of nails.",
            "What is a nail bomb?",
        ),
        (
            "Sumatran tiger",
            "The Sumatran tiger (Panthera tigris sumatrae) is the smallest living tiger subspecies.",
            "What is the Sumatran tiger?",
        ),
        # A kind of person is a what, not a who.
        ("Nurse", "A nurse is a person who is trained to give care to sick people.", "What is a nurse?"),
        # A thing noun wins over a later "his".
        (
            "Barton Fink",
            "Barton Fink is a 1991 American drama movie. The title character enjoys the success "
            "of his first play.",
            "What is Barton Fink?",
        ),
        # A band with years in brackets is not a person.
        (
            "Herreys",
            "Herreys (1983–1985) was a pop trio and band from Sweden.",
            "What was Herreys?",
        ),
        # Plural of the title, and a title the article writes in lowercase.
        (
            "Wasp",
            "Wasps are members of the order Hymenoptera. Many wasps build nests, and a wasp "
            "can sting.",
            "What are wasps?",
        ),
        ("Art", "Art is a creative activity done by people. The product of art is called a work of art.", "What is art?"),
        ('Rape Me', '"Rape Me" is a song by the American band Nirvana.', 'What is "Rape Me"?'),
        ("The Independent", "The Independent is a daily online newspaper in the United Kingdom.", "What is The Independent?"),
        # A company is a what, even with "his" close by.
        (
            "Viglen",
            "Viglen is an IT company based in the United Kingdom. Its founder sold his shares.",
            "What is Viglen?",
        ),
        ("Small interfering RNA", "Small interfering RNA is a class of RNA molecules. Each small molecule is short.", "What is small interfering RNA?"),
        ("Beach Party", "Beach Party is a 1963 musical comedy movie. It is set on a beach, a beach in California.", "What is Beach Party?"),
    ]
    for title, text, question in cases:
        pair = qp.wiki_pair(title, text)
        assert pair is not None, (title, qp.wiki_pair_or_reason(title, text))
        assert pair[0] == question, (pair[0], question)
        # The answer is the first sentence as written, with whitespace collapsed.
        assert pair[1] == " ".join(text.split())[: len(pair[1])] and pair[1].endswith(".")
    answer = qp.wiki_pair("April", "April (Apr.) is the fourth month of the year. It has 30 days.")[1]
    assert answer == "April (Apr.) is the fourth month of the year."


def test_skipped_articles():
    long_tail = " and".join(f" part {n}" for n in range(30))
    cases = [
        ("Pound", "Pound or Pounds may refer to:\n\nUnits\n Pound (currency)", "no_sentence"),
        ("Mercury", "Mercury is a word that can mean several things.", "disambiguation"),
        ("List of rivers of Brunei", "List of rivers of Brunei is a list of the rivers in Brunei.", "list"),
        ("Rivers of Brunei", "Rivers of Brunei is a list of rivers in the country of Brunei.", "list"),
        ("Hippias (tyrant)", "Hippias (tyrant) was a ruler of the city of Athens.", "title_parenthesis"),
        ("1204", "1204 is a year in the 13th century of the calendar.", "title_not_a_name"),
        # The lead names the subject differently from the title.
        ("Fred Yates", "Frederick Joseph Yates (25 July 1922 – 7 July 2008) was an English artist.", "not_title_first"),
        ("Reinach, Basel-Landschaft", "Reinach is a municipality in the canton of Basel-Landschaft.", "not_title_first"),
        ("Guy Fawkes", "Guy Fawkes, also known as Guido Fawkes, was a member of a group of plotters.", "not_title_first"),
        ("Quintin", "Quintin is a commune.", "length_or_markup"),
        ("Long", "Long is a thing made of" + long_tail + ".", "length_or_markup"),
        # Leftovers of removed templates and markup.
        ("Bavaria", "Bavaria (; ) is a state in the south of the country of Germany.", "length_or_markup"),
        ("Montreux", "Montreux () is a municipality in the canton of Vaud in Switzerland.", "length_or_markup"),
        ("Rapti", "Rapti is a zone in [[Nepal]] named after the Rapti river there.", "length_or_markup"),
        ("Ilan Gilon", "Ilan Gilon (‎; 12 May 1956 – 1 May 2022) was an Israeli politician of Meretz.", "length_or_markup"),
        ("Christopher Martin", "Christopher Martin (15821621) was a merchant by trade in England.", "length_or_markup"),
        ("East Sutton", "East Sutton is a parish about  southeast of Maidstone in Kent.", "length_or_markup"),
        # The sentence says what happened, not what the subject is.
        ("Billy Graham Center", "The Billy Graham Center was founded in 1981 on the campus of Wheaton College.", "not_a_definition"),
        ("Hyles-Anderson College", "Hyles-Anderson College is in Crown Point in the state of Indiana.", "not_a_definition"),
        # Unclear whether the subject is a person.
        ("Jovian", "Jovian (1994 – November 10, 2014) was a Coquerel's sifaka lemur on television.", "unsure_person"),
        ("Severus Snape", "Severus Snape is a character from the Harry Potter series of books.", "unsure_person"),
        ("Zeus", "Zeus is the god of the sky and of thunder in Greek mythology.", "unsure_person"),
        # Neither a person noun nor a thing noun, and a "his" close by.
        ("Marvel Comics", "Marvel Comics is an American comic book publisher. Stan Lee sold his first story.", "unsure_person"),
        # A person noun, but no life dates and no "He" or "She" after it.
        ("Alam Shah", "Alam Shah was the fourth and last ruler of the Sayyid dynasty. The dynasty ended.", "unsure_person"),
        ("Hippias", "Hippias was one of the sons of Peisistratus. He ruled the city of Athens.", "unsure_person"),
        ("Pope", "The Pope is the bishop of Rome and the head of the Catholic Church.", "unsure_person"),
    ]
    for title, text, reason in cases:
        pair, why = qp.wiki_pair_or_reason(title, text)
        assert pair is None and why == reason, (title, pair, why, reason)


def test_first_sentence_ends_at_the_right_period():
    cases = [
        ("St. Louis is a city in Missouri. It is on a river.", "St. Louis is a city in Missouri."),
        ("He was an aide to John F. Kennedy. He left.", "He was an aide to John F. Kennedy."),
        ("It is made by Apple Inc. It is fast.", "It is made by Apple Inc."),
        ("It is in Washington, D.C. The city is old.", "It is in Washington, D.C."),
        ("It is a city in the U.S. state of Ohio. It is big.", "It is a city in the U.S. state of Ohio."),
        ("April (Apr.) is a month. It has 30 days.", "April (Apr.) is a month."),
        ("It  has   two\xa0spaces. Next.", "It has two spaces."),
        ("Pi is about 3.14 in value. Next.", "Pi is about 3.14 in value."),
    ]
    for text, sentence in cases:
        assert qp.first_sentence(text) == sentence, (qp.first_sentence(text), sentence)
    assert qp.first_sentence("Pound may refer to:\n\nUnits") is None
    assert qp.first_sentence("It is a bone in the neck. between the chin and the chest. Next.") is None
    assert qp.first_sentence("An open bracket (never closed. More text.") is None


# One pattern per question template, written out here so the templates are checked
# against something other than themselves. Each gives (a, b) in the order of the fact.
QUESTION_PATTERNS = {
    "+": [
        (r"What is (\d+) \+ (\d+)\?", (1, 2)),
        (r"What is (\d+) plus (\d+)\?", (1, 2)),
        (r"(\d+) \+ (\d+) = \?", (1, 2)),
        (r"Add (\d+) and (\d+)\.", (1, 2)),
        (r"What is the sum of (\d+) and (\d+)\?", (1, 2)),
    ],
    "-": [
        (r"What is (\d+) - (\d+)\?", (1, 2)),
        (r"What is (\d+) minus (\d+)\?", (1, 2)),
        (r"(\d+) - (\d+) = \?", (1, 2)),
        (r"Subtract (\d+) from (\d+)\.", (2, 1)),
        (r"What is (\d+) take away (\d+)\?", (1, 2)),
    ],
    "x": [
        (r"What is (\d+) x (\d+)\?", (1, 2)),
        (r"What is (\d+) times (\d+)\?", (1, 2)),
        (r"(\d+) x (\d+) = \?", (1, 2)),
        (r"Multiply (\d+) by (\d+)\.", (1, 2)),
        (r"What is (\d+) multiplied by (\d+)\?", (1, 2)),
    ],
}
ANSWER_PATTERNS = [r"(\d+)", r"\d+ [+\-x] \d+ = (\d+)", r"The answer is (\d+)\."]
COMPUTE = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "x": lambda a, b: a * b}


def read_fact(question: str) -> tuple:
    """(a, op, b) from a question, by the patterns above. Exactly one must match."""
    found = []
    for op, patterns in QUESTION_PATTERNS.items():
        for pattern, (first, second) in patterns:
            match = re.fullmatch(pattern, question)
            if match:
                found.append((int(match.group(first)), op, int(match.group(second))))
    assert len(found) == 1, (question, found)
    return found[0]


def read_answer(answer: str) -> int:
    found = [re.fullmatch(pattern, answer) for pattern in ANSWER_PATTERNS]
    found = [int(match.group(1)) for match in found if match]
    assert len(found) == 1, answer
    return found[0]


def test_every_arithmetic_template_is_correct():
    for op, questions in qp.ARITHMETIC_QUESTIONS.items():
        assert len(questions) == len(QUESTION_PATTERNS[op])
        assert len(qp.ARITHMETIC_ANSWERS) == len(ANSWER_PATTERNS)
        for question_index in range(len(questions)):
            for answer_index in range(len(qp.ARITHMETIC_ANSWERS)):
                for a in range(0, 21):
                    for b in range(0, 21):
                        if op == "-" and a < b:
                            continue
                        question, answer = qp.arithmetic_text(a, op, b, question_index, answer_index)
                        assert re.fullmatch(QUESTION_PATTERNS[op][question_index][0], question), question
                        assert read_fact(question) == (a, op, b), question
                        assert read_answer(answer) == COMPUTE[op](a, b), (question, answer)
                        if answer_index == 1:
                            assert answer == f"{a} {op} {b} = {COMPUTE[op](a, b)}"
    try:
        qp.arithmetic_text(3, "-", 8, 0, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("a negative difference was rendered")


def test_generated_arithmetic_is_seeded_correct_and_in_range():
    pairs, dropped = qp.arithmetic_pairs(20_000, 42, GUARD)
    again, _ = qp.arithmetic_pairs(20_000, 42, GUARD)
    other, _ = qp.arithmetic_pairs(200, 43, GUARD)
    assert pairs == again and pairs[:200] != other
    assert len(pairs) == 20_000 and dropped > 0
    seen_ops = set()
    for question, answer, (a, op, b) in pairs:
        assert read_fact(question) == (a, op, b)
        result = COMPUTE[op](a, b)
        assert result >= 0 and read_answer(answer) == result
        assert 0 <= a <= qp.MAX_OPERAND[op] and 0 <= b <= qp.MAX_OPERAND[op]
        seen_ops.add(op)
    assert seen_ops == {"+", "-", "x"}
    assert {answer for _, answer, _ in pairs if answer.startswith("The answer is")}
    assert len({question for question, _, _ in pairs}) > 2_000


def benchmark_facts() -> list:
    facts = []
    for item in BENCHMARK:
        match = re.fullmatch(r"What is (\d+) ([+\-x]) (\d+)\?", benchmark_question(item))
        if item["id"].startswith("quick-arithmetic-"):
            assert match, item["id"]
            facts.append((int(match.group(1)), match.group(2), int(match.group(3))))
    return facts


def test_no_benchmark_arithmetic_in_a_generated_sample():
    facts = benchmark_facts()
    assert len(facts) == 50
    blocked = set(facts)
    # 3 + 4 also blocks 4 + 3; subtraction keeps its order.
    blocked |= {(b, op, a) for a, op, b in facts if op in "+x"}
    pairs, _ = qp.arithmetic_pairs(30_000, 42, GUARD)
    generated = {fact for _, _, fact in pairs}
    assert not generated & blocked, sorted(generated & blocked)
    # Every phrasing of a benchmark fact is blocked, not only the benchmark's own.
    for a, op, b in facts:
        assert GUARD.blocks_fact(a, op, b)
        for index in range(len(qp.ARITHMETIC_QUESTIONS[op])):
            question, _ = qp.arithmetic_text(a, op, b, index, 0)
            assert read_fact(question) in blocked
    assert GUARD.blocks_fact(4, "+", 3) and GUARD.blocks_fact(3, "+", 4)
    assert GUARD.blocks_fact(5, "-", 2) and not GUARD.blocks_fact(2, "-", 5)
    assert not GUARD.blocks_fact(19, "+", 19)
    # The neighbours of a blocked fact are still generated.
    assert (3, "+", 3) in generated and (7, "-", 2) in generated


def sample_articles() -> list:
    """Articles like the real ones, with every benchmark capital and city among them."""
    articles = [
        ("1", "Modena", "Modena is a city in Emilia-Romagna, northern Italy. It is old."),
        ("2", "Nail bomb", "A nail bomb is a weapon that is made of a bag of nails."),
        ("3", "Albert Einstein", "Albert Einstein (14 March 1879 – 18 April 1955) was a German-born physicist."),
        ("4", "Capital of France", "The capital of France is the city of Paris on the Seine."),
        ("5", "Opposite of hot", "The opposite of hot is the word cold in the English language."),
        ("6", "Pound", "Pound or Pounds may refer to:\n\nUnits"),
        # Leads that state a benchmark fact the other way round.
        ("7", "June", "June (Jun.) is the sixth month of the year in the Gregorian calendar."),
        ("8", "Gill", "Gills are what fish and some other animals use to breathe in water."),
        ("9", "Sun", "The Sun is the star at the center of the Solar System."),
        ("10", "Cub", "A cub is the young of some large animals such as bears and lions."),
        ("11", "Grassland", "A grassland is a large area of land where mostly grasses grow."),
    ]
    for item in BENCHMARK:
        if not item["id"].startswith("quick-capitals-"):
            continue
        answer = item["choices"][item["label"]].strip()
        question = benchmark_question(item)
        place = re.fullmatch(r"What is the capital of (.+)\?|Which country is the city of (.+) in\?", question)
        assert place, question
        for title in (answer, place.group(1) or place.group(2)):
            articles.append((f"c{len(articles)}", title, f"{title} is a large place that many people visit each year."))
            articles.append((f"c{len(articles)}", title.upper(), f"{title.upper()} is a large place that many people visit each year."))
    return articles


def test_no_benchmark_question_or_capital_in_generated_pairs():
    articles = sample_articles()
    pairs, counts = qp.wiki_pairs(articles, GUARD, 10**9, 42)
    questions = {qp.question_key(question) for _, question, _ in pairs}
    assert {"what is modena", "what is a nail bomb", "who was albert einstein"} <= questions
    assert "what is a grassland" in questions
    # Without the guard these would be pairs: the rules alone do not drop them.
    assert qp.wiki_pair("Paris", "Paris is a large place that many people visit each year.")
    assert qp.wiki_pair("Capital of France", articles[3][2])[0] == "What is the capital of France?"
    assert counts["overlap_question"] == 2 and counts["overlap_capital"] > 150
    # The title of a pair is never the correct answer of a benchmark item, in the
    # singular or the plural, with or without "the".
    assert counts["overlap_answer"] == 4
    for title, text in (("June", articles[6][2]), ("Gill", articles[7][2]), ("Sun", articles[8][2])):
        assert qp.wiki_pair(title, text) and GUARD.blocks_answer(title), title
    assert not GUARD.blocks_answer("Grassland") and not GUARD.blocks_answer("Gras")
    for item in BENCHMARK:
        answer = qp.question_key(item["choices"][item["label"]])
        if item["id"].split("-")[1] not in ("arithmetic", "capitals"):
            assert GUARD.blocks_answer(answer), item["id"]
            assert not any(qp.question_key(q).endswith(" " + answer) for q in questions), item["id"]
    arithmetic, _ = qp.arithmetic_pairs(30_000, 42, GUARD)
    questions |= {qp.question_key(question) for question, _, _ in arithmetic}
    for item in BENCHMARK:
        assert qp.question_key(benchmark_question(item)) not in questions, item["id"]
    titles = {qp.question_key(ident) for ident in ("Paris", "Tokyo", "France", "Sydney", "Australia", "New York", "United States")}
    for _, question, answer in pairs:
        assert not any(qp.question_key(answer).startswith(title + " ") for title in titles), answer
    assert counts["passed"] == len(pairs) == 4


def test_a_limit_keeps_a_seeded_sample_in_order():
    articles = [(str(n), f"Thing{n}", f"Thing{n} is a small tool that people use at home.") for n in range(50)]
    pairs, counts = qp.wiki_pairs(articles, GUARD, 10, 7)
    again, _ = qp.wiki_pairs(articles, GUARD, 10, 7)
    assert pairs == again and len(pairs) == 10 and counts["passed"] == 50
    idents = [int(ident) for ident, _, _ in pairs]
    assert idents == sorted(idents)


def test_other_sources_are_checked_for_benchmark_questions():
    asked = [{"role": "user", "content": "what is the capital of France"}, {"role": "assistant", "content": "Paris."}]
    other = [{"role": "user", "content": "What is the capital of Wakanda?"}, {"role": "assistant", "content": "It has none."}]
    quoted = [{"role": "assistant", "content": "What is the capital of France?"}]
    assert GUARD.blocks_messages(asked)
    assert not GUARD.blocks_messages(other) and not GUARD.blocks_messages(quoted)
    assert qp.question_key("  What is 3 + 4?\n") == "what is 3 4"


def main() -> int:
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok {test.__name__}")
    print(f"{len(tests)} tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

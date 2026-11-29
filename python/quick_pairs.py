"""Short question-and-answer pairs for SFT, built by `stream_corpus.py --kind sft`.

Two kinds: a Simple English Wikipedia lead sentence as the answer to "What is X?" or
"Who was X?", and templated arithmetic. `EvalGuard` keeps the questions of
`evals/quick.jsonl` out of both. Standard library only, so `test_quick_pairs.py` runs
without `datasets`.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

# Articles of `wikimedia/wikipedia` `20231101.simple` that the 500M pretraining mix read,
# in stream order (docs/data.md). Pairs come from these, so the model has read each answer.
PRETRAIN_ARTICLES = 137_962
EVAL_FILE = Path(__file__).resolve().parent.parent / "evals" / "quick.jsonl"
WIKI_LICENSE = "cc-by-sa-3.0 / gfdl (wikimedia/wikipedia)"
ARITHMETIC_LICENSE = "generated"

MIN_WORDS = 6
MAX_WORDS = 40

# A period after one of these never ends a sentence: "St. Louis", "Dr. Seuss".
TITLE_ABBREVIATIONS = set(
    """mr mrs ms dr st prof gen col lt capt sgt rev hon gov sen rep pres mt ft no vs v fl
    ca approx est vol op cf e.g i.e jan feb mar apr jun jul aug sep sept oct nov dec""".split()
)
# A period after one of these, after a one-letter word, or after a dotted short form
# ("D.C.") ends the sentence only when the next word is in SENTENCE_STARTERS:
# "Apple Inc. It ..." ends, "John F. Kennedy" does not.
END_ABBREVIATIONS = set("etc inc ltd co corp al jr sr bros".split())
SENTENCE_STARTERS = set(
    """He She It They The This These Those There In On At After Before During His Her Its
    Their A An As When While Since Some Many Most Today Later Then""".split()
)
# Wiki markup, empty or half-empty brackets left by removed templates, and stray spacing.
MARKUP = re.compile(
    r"[|<>{}\[\]=_#*~^\\]|https?:|www\.|&[a-z]+;|''|\(\s*\)|\(\s*[,;:.]|[,;:]\s*\)"
    r"|\s[,.;:)]|\(\s|,,|;;|\.\.|[a-z]\.[A-Z]|\bthumb\b|\d+px\b|\d{7,}"
)
# Letters and punctuation an answer may use: Latin script and common typographic marks.
EXTRA_CHARS = set("–—‘’“”…°×−′″·")
TITLE_SKIP = re.compile(r"^(lists? of|timeline of|index of|outline of|glossary of)\b", re.IGNORECASE)
DISAMBIGUATION = re.compile(
    r"\b(may|can|could|might) (also )?(refer|mean|be any|stand)\b|\brefers? to:"
    r"|\b(several|many|different|other|two|three|multiple) (different |other )?(meanings|things)\b"
    r"|\bmore than one (meaning|thing)\b|\bdisambiguation\b",
    re.IGNORECASE,
)
# A parenthetical with life dates: "(born 5 February 1969)", "(1879 – 1955)".
LIFE_DATES = re.compile(
    r"\b(born|died|b\.|d\.)\s|\b\d{3,4}\b.*[–—-].*\b\d{3,4}\b|\bc\. ?\d{3,4}\b|\b\d{3,4}\s*(BC|BCE|AD|CE)\b"
)
PRONOUN = re.compile(r"\b(He|She|he|she|his|him|His|Her|her|himself|herself)\b")
# What may open a defining predicate: "is a ...", "is the ...", "was one of ...".
DETERMINERS = set(
    """a an the one any another both either each every all some someone something anything
    two three four five six seven eight nine ten part what when where how""".split()
)
# A plural predicate without a determiner must not open with one of these ("are found in").
PLURAL_SKIP = set(
    """not also often usually very now no so still only always sometimes mostly mainly
    more less most least quite too in on at from for by with about like""".split()
)
# The head of a predicate ends at the first of these: "an English artist | who painted",
# "a 1984 movie | directed by".
HEAD_STOPS = set(
    """who that which whose of in from for by at on with to during known best born when
    where because as about between near under over into than made used directed based
    written produced found created released starting formed given located developed
    founded owned published recorded performed started caused played built spoken related
    held composed hosted designed discovered established consisting sold broadcast
    dedicated headquartered done operated commissioned playing specializing associated
    working called named starring featuring also mostly""".split()
)
MAX_HEAD = 12
# Head nouns that name a person: "was an English artist", "is a former football player".
PERSON_NOUNS = set(
    """man woman boy girl actor actress singer songwriter musician composer rapper
    guitarist drummer bassist pianist violinist cellist organist saxophonist trumpeter
    vocalist soprano tenor conductor bandleader dancer choreographer comedian comedienne
    entertainer performer model politician lawyer attorney jurist judge justice
    businessman businesswoman businessperson entrepreneur executive chairman writer
    author novelist poet playwright journalist photojournalist reporter screenwriter
    essayist lyricist critic editor translator historian philosopher thinker theorist
    scientist physicist biophysicist chemist biochemist biologist geneticist physiologist
    mathematician astronomer engineer programmer inventor economist psychologist
    psychiatrist sociologist anthropologist archaeologist geologist geographer botanist
    zoologist naturalist ornithologist linguist researcher physician doctor surgeon nurse
    teacher professor lecturer educator scholar academic theologian priest prelate bishop
    archbishop cardinal pope saint monk nun rabbi imam missionary player footballer
    cricketer athlete swimmer runner sprinter boxer wrestler weightlifter golfer skier
    skater cyclist fencer racer rider jockey gymnast goalkeeper goaltender midfielder
    defender defenceman defenseman striker winger pitcher quarterback punter coach manager
    referee sportscaster commentator painter printmaker sculptor artist architect
    photographer illustrator cartoonist designer director producer filmmaker
    cinematographer animator presenter host broadcaster announcer personality astronaut
    cosmonaut pilot aviator explorer sailor soldier officer colonel general admiral
    commander veteran king queen prince princess emperor empress pharaoh sultan duke
    duchess count countess earl baron lord lady knight nobleman noblewoman consort
    president premier minister chancellor governor senator congressman representative
    mayor commissioner secretary administrator official diplomat ambassador activist
    feminist environmentalist humanitarian anarchist revolutionary leader ruler monarch
    dictator statesman spy criminal murderer killer outlaw pirate prisoner chef farmer
    merchant banker philanthropist socialite supercentenarian grandmaster founder
    daughter son wife husband brother sister mother father widow child""".split()
)
# Head nouns that name a thing or a place, so the question is "What is ...?" even when
# later sentences mention a person.
THING_NOUNS = set(
    """commune municipality city town village hamlet parish locality settlement suburb
    borough township neighborhood district county province state region territory country
    kingdom department division subdivision zone area place capital island lake river
    mountain volcano bay coast port park street road highway bridge building skyscraper
    stadium arena castle palace temple church cathedral museum cemetery station airport
    school college university company airline brand chain label network channel
    organization agency council party league club team band duo group movement movie
    film album song single ep ballad anthem opera ballet musical play poem novel book
    story tale magazine newspaper website software game series sitcom show program
    programme episode sequel franchise telenovela comedy drama painting genus species
    family subfamily order suborder class dinosaur plant tree fish moth bacterium
    racehorse horse compound element acid ion mineral substance material drug disease
    disorder condition illness infection cancer inflammation hurricane cyclone storm
    constellation galaxy asteroid planet language word term phrase name surname title
    letter abbreviation number unit measure month day year season holiday festival event
    period type kind form part way method process system set branch study science field
    theory concept idea belief religion philosophy practice activity sport style genre
    subgenre format version edition food dish drink tool product color emotion feeling
    ability property problem crime flight mission operation project service site""".split()
)
# With one of these in the head, the subject may or may not be a person: "is a fictional
# character", "was the god of". Such articles are skipped.
AMBIGUOUS = set(
    """fictional character mythical mythological legendary god goddess deity figure hero
    heroine superhero villain mascot giant monster spirit""".split()
)


def collapse(text: str) -> str:
    return " ".join(text.split())


def first_sentence(text: str) -> str | None:
    """The first sentence of the article's first paragraph, with runs of whitespace
    collapsed. None when the paragraph has no clear sentence end."""
    paragraph = collapse(text.strip().split("\n", 1)[0])
    depth = 0
    for index, char in enumerate(paragraph):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                return None
        elif char == "." and depth == 0:
            rest = paragraph[index + 1 :]
            following = rest.lstrip()
            if rest and rest == following:
                continue  # "3.14", "U.S.A"
            if not following:
                return paragraph
            start = following.split(" ", 1)[0]
            word = paragraph[:index].rsplit(" ", 1)[-1].lstrip('("“')
            if word.lower() in TITLE_ABBREVIATIONS:
                continue
            short_form = (
                word.lower() in END_ABBREVIATIONS
                or (len(word) == 1 and word.isalpha())
                or re.fullmatch(r"(?:[A-Za-z]\.)+[A-Za-z]", word)
            )
            if short_form and start not in SENTENCE_STARTERS:
                continue  # "the U.S. state of Ohio"
            if not (start[0].isupper() or start[0].isdigit() or start[0] in '"“'):
                return None  # a stray period: "of the neck. between the chin"
            return paragraph[: index + 1]
    return None


def clean_answer(sentence: str) -> bool:
    """No markup, no half-empty brackets, Latin script, and 6 to 40 words."""
    if MARKUP.search(sentence) or sentence.count("(") != sentence.count(")"):
        return False
    if sentence.count('"') % 2 or sentence.count("“") != sentence.count("”"):
        return False
    if any(ord(char) > 0x24F and char not in EXTRA_CHARS for char in sentence):
        return False
    if any(ord(char) < 0x20 or 0x7F <= ord(char) < 0xA0 for char in sentence):
        return False
    return MIN_WORDS <= len(sentence.split()) <= MAX_WORDS


def split_lead(title: str, sentence: str) -> dict | None:
    """Split "The Sumatran tiger (Panthera tigris sumatrae) is the smallest ..." into
    article, subject, parenthetical, verb, and predicate. None when the sentence does not
    open with the title followed, at most after one parenthetical, by is/was/are/were."""
    rest = sentence
    article = ""
    match = re.match(r"(The|A|An) ", rest)
    if match and not title.lower().startswith(match.group(1).lower() + " "):
        article = match.group(1)
        rest = rest[match.end() :]
    quoted = rest.startswith('"')
    if quoted:
        rest = rest[1:]
    subject = rest[: len(title)]
    if subject.lower() != title.lower():
        return None
    rest = rest[len(title) :]
    plural = False
    if re.match(r"s (\(|are |were )", rest) and not title.lower().endswith("s"):
        plural = True
        subject += "s"
        rest = rest[1:]
    if quoted:
        if not rest.startswith('"'):
            return None
        rest = rest[1:]
        subject = f'"{subject}"'
    parenthetical = ""
    if rest.startswith(" ("):
        close = rest.find(")")
        if close < 0 or "(" in rest[2:close]:
            return None
        parenthetical = rest[2:close]
        rest = rest[close + 1 :]
    match = re.match(r" (is|was|are|were) (\S.*)$", rest)
    if not match:
        return None
    verb, predicate = match.groups()
    if plural and verb not in ("are", "were"):
        return None
    return {
        "article": article,
        "subject": subject,
        "plural": plural,
        "parenthetical": parenthetical,
        "verb": verb,
        "predicate": predicate,
    }


def head_words(predicate: str) -> list:
    """Lowercased words of the predicate's opening noun phrase: "an English artist". A
    hyphenated word is cut at its hyphens only after the stop-word check, so "German-born"
    does not end the phrase at "born"."""
    words = []
    for compound in re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)*", predicate):
        compound = compound.lower()
        if compound in HEAD_STOPS or len(words) >= MAX_HEAD:
            break
        words.extend(compound.split("-"))
    return words


def defines(lead: dict) -> bool:
    """The predicate says what the subject is, not what happened to it."""
    first = lead["predicate"].split(" ", 1)[0]
    word = re.sub(r"[^a-z']", "", first.lower().replace("’", "'"))
    if word in DETERMINERS or word.endswith("'s"):
        return True
    if lead["verb"] in ("are", "were"):
        return bool(word) and word not in PLURAL_SKIP and not word.endswith(("ed", "ing", "ly"))
    return False


def question_kind(lead: dict, sentence: str, following: str) -> str | None:
    """`who`, `what`, or None when it is unclear whether the subject is a person.

    The head noun of the predicate decides. A person noun ("an English artist") gives
    `who` when the sentence also carries life dates or the next sentence opens with He or
    She. A thing noun ("a 1984 movie") gives `what`. With neither, any sign of a person
    (life dates, a "who" clause, a nearby he/she/his/her) skips the article."""
    head = head_words(lead["predicate"])
    noun = head[-1] if head and len(head) < MAX_HEAD else ""
    life = bool(LIFE_DATES.search(lead["parenthetical"]))
    if any(word in AMBIGUOUS for word in head):
        return None
    if lead["article"] in ("A", "An") or lead["plural"]:
        # "A nurse is a person who ...": a kind of thing or person, not one person.
        return None if life else "what"
    if noun in PERSON_NOUNS:
        named = lead["verb"] in ("is", "was") and not lead["article"]
        if named and (life or re.match(r"\s*(He|She) ", following)):
            return "who"
        return None
    if noun in THING_NOUNS:
        return "what"
    if life or PRONOUN.search(following[:300]) or re.search(r"\bwho(se|m)?\b", sentence):
        return None
    return "what"


def natural_case(subject: str, text: str) -> str:
    """Lowercase a sentence-initial subject whose first word the article writes in
    lowercase elsewhere ("Art is ..." but "a work of art"). A subject with a second
    capitalized word is a name and stays as it is."""
    first = re.match(r"[A-Z][a-z]+", subject)
    if not first or first.group(0) in ("The", "A", "An"):
        return subject
    if re.search(r"[A-Z][a-z]", subject[1:]):
        return subject  # "Beach Party", "Lake Annecy": a name
    word = first.group(0)

    def inside(form: str) -> int:
        return len(re.findall(r"(?<=[a-z,;] )" + re.escape(form), text))

    if inside(word.lower()) > inside(word):
        return word.lower() + subject[len(word) :]
    return subject


def wiki_pair(title: str, text: str) -> tuple | None:
    """(question, answer) for an article whose first sentence defines its title, or None."""
    pair, _ = wiki_pair_or_reason(title, text)
    return pair


def wiki_pair_or_reason(title: str, text: str) -> tuple:
    """`wiki_pair`, with the name of the rule that skipped the article."""
    title = title.strip()
    if not title or "(" in title or ")" in title:
        return None, "title_parenthesis"
    if not re.search(r"[A-Za-z]", title) or not title[0].isalnum():
        return None, "title_not_a_name"
    if TITLE_SKIP.match(title):
        return None, "list"
    sentence = first_sentence(text)
    if sentence is None:
        return None, "no_sentence"
    if not text.strip().replace("\xa0", " ").startswith(sentence):
        # A doubled space inside the sentence is where a template was removed:
        # "a parish about  southeast of Maidstone".
        return None, "length_or_markup"
    if DISAMBIGUATION.search(sentence) or sentence.endswith(":"):
        return None, "disambiguation"
    lead = split_lead(title, sentence)
    if lead is None:
        return None, "not_title_first"
    if re.match(r"(a|an|the) lists? of\b", lead["predicate"], re.IGNORECASE):
        return None, "list"
    if not clean_answer(sentence):
        return None, "length_or_markup"
    if not defines(lead):
        return None, "not_a_definition"
    kind = question_kind(lead, sentence, collapse(text)[len(sentence) :])
    if kind is None:
        return None, "unsure_person"
    subject = lead["subject"]
    if kind == "who":
        question = f"Who {lead['verb']} {subject}?"
    elif lead["article"]:
        question = f"What {lead['verb']} {lead['article'].lower()} {subject}?"
    else:
        question = f"What {lead['verb']} {natural_case(subject, text)}?"
    return (question, sentence), kind


def question_key(text: str) -> str:
    """Lowercase, punctuation stripped, whitespace collapsed."""
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


BENCH_ARITHMETIC = re.compile(r"What is (\d+) ([+\-x*×]) (\d+)\?")
BENCH_CAPITAL = re.compile(r"What is the capital of (.+)\?|Which country is the city of (.+) in\?")
COMMUTATIVE = ("+", "x")


def fact_key(a: int, op: str, b: int) -> tuple:
    """One key for 3 + 4 and 4 + 3; subtraction keeps its order."""
    op = {"*": "x", "×": "x"}.get(op, op)
    return (op, *sorted((a, b))) if op in COMMUTATIVE else (op, a, b)


def answer_forms(answer: str) -> set:
    """A benchmark answer as an article title might write it: "the Sun" as "sun", "bones"
    as "bone", "seed" as "seeds"."""
    key = question_key(answer)
    key = re.sub(r"^(the|a|an) ", "", key)
    forms = {key}
    if key.isalpha():
        forms.add(key + "s")
        if key.endswith("s") and not key.endswith("ss"):
            forms.add(key[:-1])
    return forms


class EvalGuard:
    """What `evals/quick.jsonl` asks, so no generated pair repeats it."""

    def __init__(self, items: list):
        self.questions = set()
        self.facts = set()
        self.titles = set()
        self.answers = set()
        for item in items:
            question = item["context"].removeprefix("Question:").removesuffix("Answer:").strip()
            self.questions.add(question_key(question))
            category = item["id"].split("-")[1]
            answer = item["choices"][item["label"]]
            match = BENCH_ARITHMETIC.fullmatch(question)
            if category == "arithmetic" and match:
                self.facts.add(fact_key(int(match.group(1)), match.group(2), int(match.group(3))))
            elif category == "capitals":
                # "What is Paris?" answers "What is the capital of France?", and the lead
                # of "Sydney" answers "Which country is the city of Sydney in?". Both the
                # correct answer and the place the question names are kept out.
                self.titles.add(question_key(answer))
                match = BENCH_CAPITAL.fullmatch(question)
                if match:
                    self.titles.add(question_key(match.group(1) or match.group(2)))
            else:
                # The same in the other categories: the lead of "June" answers "What is
                # the sixth month of the year?", and "Gills are what fish use to breathe".
                self.answers |= answer_forms(answer)

    @classmethod
    def from_file(cls, path) -> "EvalGuard":
        with open(path, encoding="utf-8") as lines:
            return cls([json.loads(line) for line in lines if line.strip()])

    def blocks_question(self, question: str) -> bool:
        return question_key(question) in self.questions

    def blocks_fact(self, a: int, op: str, b: int) -> bool:
        return fact_key(a, op, b) in self.facts

    def blocks_title(self, title: str) -> bool:
        """The article is a capital or a place a `capitals` item asks about."""
        return question_key(title) in self.titles

    def blocks_answer(self, title: str) -> bool:
        """The article's title is the correct answer of another benchmark item."""
        return re.sub(r"^(the|a|an) ", "", question_key(title)) in self.answers

    def blocks_messages(self, messages: list) -> bool:
        """A chat row from another source with a benchmark question as a user turn."""
        return any(
            message["role"] == "user"
            and len(message["content"]) < 200
            and self.blocks_question(message["content"])
            for message in messages
        )


def wiki_pairs(articles, guard: EvalGuard, limit: int, seed: int) -> tuple:
    """Pairs from an iterable of (id, title, text), in order, and counts of what was
    skipped. At most `limit` pairs: a seeded sample that keeps stream order."""
    pairs = []
    counts = {"articles": 0, "who": 0, "what": 0}
    counts.update({"overlap_question": 0, "overlap_capital": 0, "overlap_answer": 0})
    for ident, title, text in articles:
        counts["articles"] += 1
        pair, reason = wiki_pair_or_reason(title or "", text or "")
        if pair is None:
            counts[reason] = counts.get(reason, 0) + 1
        elif guard.blocks_title(title):
            counts["overlap_capital"] += 1
        elif guard.blocks_answer(title):
            counts["overlap_answer"] += 1
        elif guard.blocks_question(pair[0]):
            counts["overlap_question"] += 1
        else:
            counts[reason] += 1
            pairs.append((str(ident), pair[0], pair[1]))
    counts["passed"] = len(pairs)
    if len(pairs) > limit:
        keep = sorted(random.Random(seed).sample(range(len(pairs)), limit))
        pairs = [pairs[index] for index in keep]
    counts["emitted"] = len(pairs)
    return pairs, counts


# Templates take a, b, and the result r. Subtraction never goes below zero.
ARITHMETIC_QUESTIONS = {
    "+": [
        "What is {a} + {b}?",
        "What is {a} plus {b}?",
        "{a} + {b} = ?",
        "Add {a} and {b}.",
        "What is the sum of {a} and {b}?",
    ],
    "-": [
        "What is {a} - {b}?",
        "What is {a} minus {b}?",
        "{a} - {b} = ?",
        "Subtract {b} from {a}.",
        "What is {a} take away {b}?",
    ],
    "x": [
        "What is {a} x {b}?",
        "What is {a} times {b}?",
        "{a} x {b} = ?",
        "Multiply {a} by {b}.",
        "What is {a} multiplied by {b}?",
    ],
}
ARITHMETIC_ANSWERS = ["{r}", "{a} {op} {b} = {r}", "The answer is {r}."]
# The bare number is the form the benchmark scores, so it gets half the rows.
ANSWER_WEIGHTS = [2, 1, 1]
MAX_OPERAND = {"+": 20, "-": 20, "x": 12}


def arithmetic_result(a: int, op: str, b: int) -> int:
    return {"+": a + b, "-": a - b, "x": a * b}[op]


def arithmetic_text(a: int, op: str, b: int, question: int, answer: int) -> tuple:
    """(question, answer) for one fact in one phrasing."""
    result = arithmetic_result(a, op, b)
    if result < 0:
        raise ValueError(f"{a} {op} {b} is negative")
    return (
        ARITHMETIC_QUESTIONS[op][question].format(a=a, b=b),
        ARITHMETIC_ANSWERS[answer].format(a=a, b=b, op=op, r=result),
    )


def arithmetic_pairs(count: int, seed: int, guard: EvalGuard) -> tuple:
    """`count` pairs as (question, answer, (a, op, b)) from a seeded generator, and how
    many draws the guard rejected. Operands are 0 to 20 for sums and differences, half of
    them single digits, and 0 to 12 for products."""
    rng = random.Random(seed)
    pairs = []
    dropped = 0
    while len(pairs) < count:
        op = rng.choice(["+", "-", "x"])
        if op == "x":
            a, b = rng.randint(0, 12), rng.randint(0, 12)
        else:
            a, b = (
                rng.randint(0, 9) if rng.random() < 0.5 else rng.randint(10, 20) for _ in range(2)
            )
        if op == "-" and a < b:
            a, b = b, a
        question, answer = arithmetic_text(
            a,
            op,
            b,
            rng.randrange(len(ARITHMETIC_QUESTIONS[op])),
            rng.choices(range(len(ARITHMETIC_ANSWERS)), weights=ANSWER_WEIGHTS)[0],
        )
        if guard.blocks_fact(a, op, b) or guard.blocks_question(question):
            dropped += 1
            continue
        pairs.append((question, answer, (a, op, b)))
    return pairs, dropped

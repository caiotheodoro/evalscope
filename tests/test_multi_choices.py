import subprocess
import sys
import textwrap
from typing import Any

import pytest

from evalscope.api.dataset import Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.model import ModelOutput
from evalscope.api.registry import get_benchmark
from evalscope.config import TaskConfig
from evalscope.utils.multi_choices import extract_answer_line, parse_answers, parse_answers_zh

CHOICES = ['first', 'second', 'third', 'fourth']

THINKING_COMPLETION = (
    'We need answer physics. The last line should be of the format ANSWER: [LETTER].\n\n'
    'Energy conservation gives option B.\n\nNeed answer.</think>ANSWER: B'
)


def _make_state(completion: str) -> TaskState:
    sample = Sample(input='question', choices=list(CHOICES), target='B')
    return TaskState(
        model='mock',
        sample=sample,
        output=ModelOutput.from_content(model='mock', content=completion),
    )


def test_parse_answers_plain() -> None:
    assert parse_answers(_make_state('ANSWER: B')) == {'B'}


def test_parse_answers_trailing_period_and_lowercase_keyword() -> None:
    assert parse_answers(_make_state('Some reasoning.\nANSWER: C.')) == {'C'}
    assert parse_answers(_make_state('Some reasoning.\nanswer: D')) == {'D'}


def test_parse_answers_multiple_correct() -> None:
    assert parse_answers(_make_state('reasoning\nANSWER: A,B'), multiple_correct=True) == {'A', 'B'}
    assert parse_answers(_make_state('reasoning\nANSWER: AB'), multiple_correct=True) == {'A', 'B'}


def test_parse_answers_multiple_correct_connector_words() -> None:
    """'A and B' / 'A or B' list two labels; the connector must not truncate the answer.

    Regression test: the connector used to end the label prefix, so only its first label
    was scored and the multi-select answer was marked wrong.
    """
    assert parse_answers(_make_state('reasoning\nANSWER: A and B'), multiple_correct=True) == {'A', 'B'}
    assert parse_answers(_make_state('reasoning\nANSWER: B or C'), multiple_correct=True) == {'B', 'C'}
    assert parse_answers(_make_state('reasoning\nANSWER: A and B and D'), multiple_correct=True) == {'A', 'B', 'D'}
    assert parse_answers(_make_state('reasoning\nANSWER: A, B and C'), multiple_correct=True) == {'A', 'B', 'C'}
    assert parse_answers(_make_state('reasoning\nANSWER: A AND B'), multiple_correct=True) == {'A', 'B'}
    assert parse_answers(_make_state('reasoning\nANSWER: B Or C'), multiple_correct=True) == {'B', 'C'}


def test_parse_answers_multiple_correct_slash_and_ideographic_comma() -> None:
    """A slash or an ideographic comma between labels is a separator, not the end of them."""
    assert parse_answers(_make_state('reasoning\nANSWER: A/B'), multiple_correct=True) == {'A', 'B'}
    assert parse_answers(_make_state('reasoning\nANSWER: A/B/C'), multiple_correct=True) == {'A', 'B', 'C'}
    assert parse_answers(_make_state('reasoning\nANSWER: A、B'), multiple_correct=True) == {'A', 'B'}
    assert parse_answers(_make_state('reasoning\nANSWER: (A/B)'), multiple_correct=True) == {'A', 'B'}


def test_parse_answers_multiple_correct_full_width_comma() -> None:
    """A full-width comma between labels separates them in the unbracketed form too.

    Regression test: the bracketed pattern and the Chinese parser already read ``，`` as a
    separator, and the splitting below normalizes it to a plain comma, but the plain-label
    pattern stopped at it. 'ANSWER: A，C' therefore kept only its first label and a correct
    multi-select answer was scored as wrong.
    """
    assert parse_answers(_make_state('reasoning\nANSWER: A，C'), multiple_correct=True) == {'A', 'C'}
    assert parse_answers(_make_state('reasoning\nANSWER: A，B，D'), multiple_correct=True) == {'A', 'B', 'D'}
    assert parse_answers(_make_state('reasoning\nANSWER: A， B'), multiple_correct=True) == {'A', 'B'}
    # A full-width comma now scores exactly like its ASCII spelling.
    assert parse_answers(_make_state('reasoning\nANSWER: A，C')) == parse_answers(
        _make_state('reasoning\nANSWER: A,C')
    )


def test_parse_answers_connector_joins_labels_only() -> None:
    """A connector is stepped over only when another label follows it.

    Otherwise prose naming extra labels ('B, not C', 'A and then B is right') would be
    swallowed into the answer.
    """
    assert parse_answers(_make_state('reasoning\nANSWER: B, not C'), multiple_correct=True) == {'B'}
    assert parse_answers(_make_state('reasoning\nANSWER: B and not C'), multiple_correct=True) == {'B'}
    assert parse_answers(_make_state('reasoning\nANSWER: A and then B is right'), multiple_correct=True) == {'A'}
    assert parse_answers(_make_state('reasoning\nANSWER: A and'), multiple_correct=True) == {'A'}
    assert parse_answers(_make_state('reasoning\nANSWER: A and no others'), multiple_correct=True) == {'A'}


def test_parse_answers_ignores_echoed_prompt_placeholder() -> None:
    """The model may restate the required format before giving the real answer.

    The echoed `ANSWER: [LETTER]` placeholder must not shadow the actual answer,
    even when the answer is not at the start of a line (e.g. it directly follows
    an unpaired `</think>` tag emitted by reasoning models).
    """
    assert parse_answers(_make_state(THINKING_COMPLETION)) == {'B'}


def test_parse_answers_bracketed_letter() -> None:
    assert parse_answers(_make_state('reasoning\nANSWER: [B]')) == {'B'}


TRAILING_SENTENCE = '\nLet me know if you need more.'

WRAPPED_ANSWER_LINES = [
    'ANSWER: B',
    'ANSWER: (B)',
    'ANSWER: [B]',
    'ANSWER: **B**',
    'ANSWER: (B) 300',
    '### Final Answer: **(B) 300**',
]


def test_parse_answers_wrapped_label_does_not_depend_on_trailing_text() -> None:
    """A wrapped label must be parsed, not guessed from the last capital in the reply.

    Regression test: these forms used to reach `_fallback_parse_answer`, which returns the
    last upper-case character of the whole reply. They therefore appeared to work whenever the
    chosen label happened to be that character, and silently broke as soon as any prose
    followed - scoring a correct answer as a miss.
    """
    for answer_line in WRAPPED_ANSWER_LINES:
        assert parse_answers(_make_state(f'reasoning\n{answer_line}')) == {'B'}, answer_line
        assert parse_answers(_make_state(f'reasoning\n{answer_line}{TRAILING_SENTENCE}')) == {'B'}, answer_line


def test_parse_answers_wrapped_multiple_answers() -> None:
    assert parse_answers(_make_state('reasoning\nANSWER: (A, C)'), multiple_correct=True) == {'A', 'C'}


def test_parse_answers_wrapped_multiple_answers_full_width_comma() -> None:
    """The bracketed pattern accepts a full-width comma, so the splitting must too.

    Otherwise the label is captured but never split, and a valid multi-select answer is
    recorded as no answer at all.
    """
    assert parse_answers(_make_state('reasoning\nANSWER: (A，C)'), multiple_correct=True) == {'A', 'C'}
    assert parse_answers_zh(_make_state('推理过程\n答案：（A，C）'), multiple_correct=True) == {'A', 'C'}


def test_parse_answers_zh_multiple_correct_slash_and_ideographic_comma() -> None:
    """An unbracketed slash or ideographic comma between labels is a separator, not the end.

    Mirrors ``test_parse_answers_multiple_correct_slash_and_ideographic_comma`` for the Chinese
    parser. The plain-label pattern used to stop at ``、`` / ``/``, so a multi-select answer such
    as ``答案：A、C`` kept only its first label and was scored as wrong.
    """
    assert parse_answers_zh(_make_state('推理过程\n答案：A、C'), multiple_correct=True) == {'A', 'C'}
    assert parse_answers_zh(_make_state('推理过程\n答案：A/C'), multiple_correct=True) == {'A', 'C'}
    assert parse_answers_zh(_make_state('推理过程\n答案：A、B、D'), multiple_correct=True) == {'A', 'B', 'D'}
    assert parse_answers_zh(_make_state('推理过程\n答案：A，C'), multiple_correct=True) == {'A', 'C'}


def test_parse_answers_zh_multiple_correct_space_separated() -> None:
    """A space between labels ('A, C', 'A C') does not end a Chinese multi-select answer.

    The English plain-label pattern already allows spaces; the Chinese one stopped at the
    first space, so '答案：A, C' was read as 'A' and a correct answer was scored as wrong.
    """
    assert parse_answers_zh(_make_state('推理过程\n答案：A, C'), multiple_correct=True) == {'A', 'C'}
    assert parse_answers_zh(_make_state('推理过程\n答案：A C'), multiple_correct=True) == {'A', 'C'}
    assert parse_answers_zh(_make_state('推理过程\n答案：A, B, D'), multiple_correct=True) == {'A', 'B', 'D'}
    # Prose after the labels still ends the answer.
    assert parse_answers_zh(_make_state('推理过程\n答案：A, C 是正确的'), multiple_correct=True) == {'A', 'C'}
    assert parse_answers_zh(_make_state('推理过程\n答案：B because C is wrong')) == {'B'}


def test_parse_answers_ignores_bracketed_prose() -> None:
    """Only label-shaped bracket contents may be read as an answer."""
    assert parse_answers(_make_state('ANSWER: (see the diagram above)')).isdisjoint(set('ABCD'))


def test_fallback_rejects_letters_outside_the_choice_set() -> None:
    """A guessed letter that is not one of the sample's labels must not be reported.

    It cannot be the model's choice, so recording it invents an answer that never existed;
    reporting nothing scores the same and leaves the review file diagnosable.
    """
    assert parse_answers(_make_state('the shape is Z-like')) == set()


def test_parse_answers_zh_wrapped_label() -> None:
    """The Chinese parser accepts half- and full-width wrappers around the label."""
    for answer_line in ['答案：(B)', '答案：（B）', '答案：**B**', '答案：（B）36 千克']:
        assert parse_answers_zh(_make_state(f'推理过程\n{answer_line}')) == {'B'}, answer_line
        # A trailing English sentence would otherwise hand the fallback an unrelated capital
        assert parse_answers_zh(_make_state(f'推理过程\n{answer_line}\nNote: hope this helps.')) == {'B'}, answer_line


def test_parse_answers_bracketed_labels_without_separator() -> None:
    """Joined labels such as '[AD]' are read as multiple choices."""
    for answer_line in ['答案：[AD]', '答案：[BD]', '答案：[ABD]', '答案：[BCD]', '答案：[AC]', '答案：[ABCD]']:
        expected = set(answer_line.split('[')[1].split(']')[0])
        assert parse_answers_zh(_make_state(f'推理过程\n{answer_line}'), multiple_correct=True) == expected, answer_line
    assert parse_answers(_make_state('reasoning\nANSWER: [AD]'), multiple_correct=True) == {'A', 'D'}


def test_parse_answers_bracketed_labels_with_separator_or_space() -> None:
    """Comma and space separators are accepted inside brackets."""
    assert parse_answers_zh(_make_state('推理过程\n答案：[A,D]'), multiple_correct=True) == {'A', 'D'}
    assert parse_answers_zh(_make_state('推理过程\n答案：[A D]'), multiple_correct=True) == {'A', 'D'}
    assert parse_answers_zh(_make_state('推理过程\n答案：（A，C）'), multiple_correct=True) == {'A', 'C'}


def test_parse_answers_single_choice_bracket_unchanged() -> None:
    """Single-answer extraction still accepts a bracketed label."""
    assert parse_answers_zh(_make_state('推理过程\n答案：[A]')) == {'A'}
    assert parse_answers(_make_state('reasoning\nANSWER: [A]')) == {'A'}


def test_parse_answers_bracketed_non_labels_are_not_answers() -> None:
    """Bracket contents must use the sample's option labels."""
    assert parse_answers_zh(_make_state('推理过程\n答案：[注]'), multiple_correct=True) == set()
    assert parse_answers_zh(_make_state('推理过程\n答案：[1]'), multiple_correct=True) == set()
    assert parse_answers_zh(_make_state('推理过程\n答案：[see the diagram above]'), multiple_correct=True) == set()


def _parse_in_child_process(contents: list[str]) -> None:
    """Isolate parsing so a regex regression cannot hang the test runner."""
    script = textwrap.dedent(
        f'''
        from evalscope.api.dataset import Sample
        from evalscope.api.evaluator import TaskState
        from evalscope.api.model import ModelOutput
        from evalscope.utils.multi_choices import parse_answers, parse_answers_zh

        for parse in (parse_answers, parse_answers_zh):
            for content in {contents!r}:
                state = TaskState(
                    model='mock',
                    sample=Sample(input='question', choices=['a', 'b', 'c', 'd'], target='A'),
                    output=ModelOutput.from_content(model='mock', content=content),
                )
                assert parse(state, multiple_correct=True) == {{'A'}}, (parse.__name__, content)
        '''
    )
    completed = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=15)
    assert completed.returncode == 0, completed.stderr


def test_parse_answers_repeated_labels_with_invalid_suffix() -> None:
    """Malformed repeated labels return promptly through the existing fallback."""
    _parse_in_child_process(['ANSWER: ' + '[' + 'A ' * 40 + '!]', '答案：' + '[' + 'A ' * 40 + '!]'])


def test_parse_answers_repeated_labels_without_closing_bracket() -> None:
    """Repeated labels without a closing bracket must not stall parsing."""
    _parse_in_child_process(['ANSWER: ' + '[' + 'A ' * 40, '答案：' + '[' + 'A ' * 40])


def test_parse_answers_placeholder_only_yields_no_valid_option() -> None:
    completion = 'The last line of your response should be ANSWER: [LETTER] and nothing else.'
    assert parse_answers(_make_state(completion)).isdisjoint({'A', 'B', 'C', 'D'})


def test_parse_answers_keeps_last_valid_label() -> None:
    """Reasoning models may emit several `ANSWER:` markers (format restatements,
    hedges like `Final answer: ANSWER: X`, or a letter leaked into the chain of
    thought) before the real answer.  The LAST marker whose capture is a valid
    label is the model's final choice, not the first one.
    """
    # `Final answer: ANSWER: D` makes the first marker capture the word `ANSWER`;
    # the actual label `D` only appears in the final marker.
    assert parse_answers(_make_state('Final answer: ANSWER: D</think>ANSWER: D')) == {'D'}
    # A wrong letter inside the reasoning must not shadow the final answer.
    assert parse_answers(_make_state('ANSWER: A is wrong.</think>ANSWER: B')) == {'B'}
    # Placeholder restated in the reasoning, real answer at the end.
    assert parse_answers(_make_state("format 'ANSWER: [LETTER]'. So B.</think>ANSWER: B")) == {'B'}
    # Chinese counterpart.
    assert parse_answers_zh(_make_state('推理：答案：A 不对。</think>答案：B')) == {'B'}


def test_parse_answers_last_marker_wins_in_every_label_form() -> None:
    """The last-marker rule must not depend on the form the label is written in.

    A per-form cascade (bare label first, wrapped label second) answers a revised
    reply with the discarded choice whenever the two markers use different forms.
    """
    assert parse_answers(_make_state('ANSWER: A\nANSWER: B')) == {'B'}
    assert parse_answers(_make_state('ANSWER: (A)</think>ANSWER: (B)')) == {'B'}
    assert parse_answers(_make_state('ANSWER: A\nreasoning\nANSWER: (B) 300')) == {'B'}
    assert parse_answers_zh(_make_state('答案：(A)</think>答案：（B）')) == {'B'}


def test_parse_answers_finds_a_marker_that_follows_prose_on_one_line() -> None:
    """Regression test: a greedy label pattern used to run past the next `ANSWER:`.

    The second marker was then never examined, so a revision stated on the same line
    was scored as the discarded choice, or lost to the last-capital fallback.
    """
    assert parse_answers(_make_state('ANSWER: A is not right, ANSWER: B. Hope this helps.')) == {'B'}
    assert parse_answers(_make_state('I first said ANSWER: A but ANSWER: C is correct.')) == {'C'}
    assert parse_answers(_make_state('ANSWER: A,B then ANSWER: C,D'), multiple_correct=True) == {'C', 'D'}
    assert parse_answers_zh(_make_state('先写答案：A，再改为答案：C。')) == {'C'}


def test_parse_answers_skips_a_trailing_marker_without_a_label() -> None:
    """A placeholder echoed after the real answer must not discard it."""
    assert parse_answers(_make_state('ANSWER: B</think>ANSWER: [LETTER]')) == {'B'}


JUSTIFIED_ANSWERS = [
    'ANSWER: B because it fits',
    'ANSWER: B is the correct choice',
    'ANSWER: B second option',
    'ANSWER: B - energy is conserved',
    'ANSWER: B; energy is conserved',
    'ANSWER: B because Energy is conserved',
    'ANSWER: B is correct per Newton',
    'ANSWER: B because option A is wrong',
    'ANSWER: B, not C',
    'ANSWER: B is correct, D is a distractor',
]


def test_parse_answers_reads_a_label_that_is_justified_in_the_same_breath() -> None:
    """A label must be read from its own token, not from the whole trailing sentence.

    Regression test: the capture used to be validated as a whole, so the label was
    discarded together with the justification and the reply fell through to the
    last-capital fallback - which answers with whichever distractor the justification
    happens to name last.
    """
    for completion in JUSTIFIED_ANSWERS:
        assert parse_answers(_make_state(completion)) == {'B'}, completion


def test_parse_answers_zh_reads_a_label_that_is_justified_in_the_same_breath() -> None:
    for completion in ['答案：B，因为能量守恒', '答案：B，因为A是错的', '答案：B是正确的，D是干扰项']:
        assert parse_answers_zh(_make_state(completion)) == {'B'}, completion


def test_parse_answers_still_rejects_prose_that_names_no_label() -> None:
    """Reading a label prefix must not turn an unparseable reply into an answer."""
    assert parse_answers(_make_state('ANSWER: None of the above')) == set()
    assert parse_answers(_make_state('ANSWER: A B C D are all plausible')) == set()
    assert parse_answers_zh(_make_state('答案：无法确定')) == set()


def test_completion_argument_overrides_raw_model_output() -> None:
    """An explicit `completion` must be parsed instead of the raw model output.

    Asserted with a `completion` that resolves differently from the raw output, so the
    argument cannot appear to be honoured while the raw text is what actually got parsed.
    """
    state = _make_state('If I answer ANSWER: A that is wrong.</think>ANSWER: B')
    assert parse_answers(state) == {'B'}
    assert parse_answers(state, completion='ANSWER: A') == {'A'}

    zh_state = _make_state('如果答案：A 就错了。</think>答案：B')
    assert parse_answers_zh(zh_state) == {'B'}
    assert parse_answers_zh(zh_state, completion='答案：A') == {'A'}


def test_configured_filter_reaches_multi_choice_extraction() -> None:
    """A configured filter must affect the extracted answer, not just be computed.

    Regression test: `MultiChoiceAdapter.extract_answer` used to discard the filtered
    prediction and re-read the raw completion, which silently disabled every filter
    (e.g. `remove_until` for stripping reasoning) for all multi-choice benchmarks.
    """
    adapter = get_benchmark(
        'gpqa_diamond',
        TaskConfig(
            datasets=['gpqa_diamond'],
            dataset_args={'gpqa_diamond': {
                'filters': {
                    'remove_until': '</think>'
                }
            }},
        ),
    )
    state = _make_state('If I answer ANSWER: A that is wrong.</think>ANSWER: B')

    assert adapter.filter_ensemble is not None
    assert adapter.filter_prediction(state.output.completion, state) == 'B'


@pytest.mark.parametrize('label', ['$B$', '$\\boxed{B}$', '\\boxed{B}', '\\(\\text{B}\\)', '$\\boxed{\\text{B}}$'])
def test_parse_answers_math_wrapped_label_with_trailing_text(label: str) -> None:
    # Without the label, the last capital of the trailing sentence ('I') was taken instead.
    assert parse_answers(_make_state(f'reasoning\nANSWER: {label}\n\nI hope this helps.')) == {'B'}
    assert parse_answers_zh(_make_state(f'推理\n答案：{label}\n\nHope this helps.')) == {'B'}


@pytest.mark.parametrize(
    'text',
    ['ANSWER: 45', '**ANSWER: 45**', 'ANSWER: **45**', '**ANSWER:** 45', 'Answer: 45', 'reasoning\nANSWER: 12\nfix\nANSWER: 45'],
)
def test_extract_answer_line(text: str) -> None:
    assert extract_answer_line(text) == '45'


def test_extract_answer_line_without_marker() -> None:
    assert extract_answer_line('The value is 45.') is None


@pytest.mark.parametrize(
    'text, expected',
    [
        ('**ANSWER: 45**.', '45'),
        ('**ANSWER: 45**,', '45'),
        ('**ANSWER: 45**)', '45'),
        ('ANSWER: **45**.', '45'),
        ('**ANSWER: 3.5**.', '3.5'),
        ('**ANSWER: Paris**!', 'Paris'),
        ('ANSWER: *45*.', '45'),
        # Unbolded values keep their punctuation and literal asterisks.
        ('ANSWER: 45.', '45.'),
        ('ANSWER: 2*3', '2*3'),
        ('ANSWER: 2**3', '2**3'),
        ('ANSWER: x ** y', 'x ** y'),
        ('ANSWER: Pa**ris', 'Pa**ris'),
        ('ANSWER: char*.', 'char*.'),
        ('ANSWER: 2**.', '2**.'),
    ],
)
def test_extract_answer_line_drops_punctuation_after_closing_bold(text: str, expected: str) -> None:
    # The closing '**' used to survive when punctuation followed it: '**ANSWER: 45**.' -> '45**.' (#2027).
    assert extract_answer_line(text) == expected


@pytest.mark.parametrize('text', ['**Answer**: 45', '**ANSWER**: **45**', '**Final Answer**: 45', '*Answer*: 45'])
def test_extract_answer_line_reads_a_bold_answer_key(text: str) -> None:
    # The bold run closes before the colon, so the marker was not found and no answer was read.
    assert extract_answer_line(text) == '45'


@pytest.mark.parametrize(
    'reply', ['**Answer**: (B) Second', '**Answer**: B. The second option.', '**Answer**: B\n\nNote: A is wrong.']
)
def test_parse_answers_reads_a_bold_answer_key(reply: str) -> None:
    # Without the marker the reply fell back to its last capital letter ('S', 'T', 'N'; none is an option).
    assert parse_answers(_make_state(f'reasoning\n{reply}')) == {'B'}


def test_parse_answers_zh_reads_a_bold_answer_key() -> None:
    assert parse_answers_zh(_make_state('推理\n**答案**：B。Note: A is wrong.')) == {'B'}


@pytest.mark.parametrize(
    'text',
    [
        'ANSWER: 45\n**Answer**: [LETTER]',
        'ANSWER: 45\n**Answer**: [ANSWER]',
        'ANSWER: 45\n**Answer**: ',
        'ANSWER: 45\nUse **Answer**: [LETTER] as the format.',
        'ANSWER: 45\nANSWER: [LETTER]',
    ],
)
def test_extract_answer_line_ignores_trailing_placeholder_or_empty_marker(text: str) -> None:
    assert extract_answer_line(text) == '45'


@pytest.mark.parametrize(
    'text, expected',
    [('**Answer**: 2*3', '2*3'), ('**Answer**: 2**3', '2**3'), ('**Answer**: Pa**ris', 'Pa**ris')],
)
def test_bold_answer_key_preserves_literal_asterisks(text: str, expected: str) -> None:
    assert extract_answer_line(text) == expected


def test_bold_placeholder_does_not_hide_an_earlier_choice() -> None:
    assert parse_answers(_make_state('ANSWER: A\n**Answer**: [LETTER]')) == {'A'}


# --- Negative and positive controls for replies that carry no answer marker ---------------------
#
# `_fallback_parse_answer` decides what a marker-less reply scores.  The controls below pin both
# directions: a non-answer must not be given a label (it would score at chance or better without
# the model choosing anything), and a bare label must keep parsing (deleting the fallback would
# pass every other test in this file while dropping replies such as 'B').

NON_ANSWERS = [
    'Default output from mockllm/model',
    '[ERROR] Connection reset by peer',
    'Error: request timed out (HTTP 504 Gateway Timeout)',
    'Rate limit exceeded. Retry-After: 30',
    'CUDA out of memory',
    'I cannot answer this question.',
    "Sorry, I don't know.",
    'I refuse. Please consult a Doctor.',
    "As an AI developed by OpenAI, I can't help.",
    'I am not sure; ask the USA embassy.',
    'Cannot determine. Check the CDC website.',
    'Need more context. Bye',
    'The question is ambiguous. Could you clarify?',
    "Both B and C could be right, I won't pick.",
    '无法回答 Deepseek',
    '抱歉，我不知道。',
    '',
]

BARE_ANSWERS = [
    ('B', 'B'),
    (' C\n', 'C'),
    ('(C)', 'C'),
    ('B.', 'B'),
    ('**D**', 'D'),
    ('So we choose D', 'D'),
    ("I think it's B", 'B'),
    ('Option C', 'C'),
    ('B) because gravity', 'B'),
    ('The correct option is (A).', 'A'),
    ('选B', 'B'),
    ('B项正确', 'B'),
    # The last capital of these replies sits inside a word, which used to hide the label.
    ('C. Paris', 'C'),
    ('The correct answer is D (Paris).', 'D'),
    ('D\n\nExplanation: Water is H2O.', 'D'),
]

# Replies the fallback still mislabels.  They need negation or enumeration handling, which a
# fallback should not attempt; strict xfail makes a future fix announce itself.
KNOWN_FALLBACK_LIMITS = [
    'The answer is not D',
    'I cannot determine the answer; A, B, C and D all seem plausible.',
    'A patient with these symptoms should see a physician.',
]


@pytest.mark.parametrize('parser', [parse_answers, parse_answers_zh])
@pytest.mark.parametrize('reply', NON_ANSWERS)
def test_reply_without_an_answer_is_not_given_a_label(parser: Any, reply: str) -> None:
    assert parser(_make_state(reply)) == set()


@pytest.mark.parametrize('parser', [parse_answers, parse_answers_zh])
@pytest.mark.parametrize('reply, label', BARE_ANSWERS)
def test_bare_label_without_a_marker_is_still_parsed(parser: Any, reply: str, label: str) -> None:
    assert parser(_make_state(reply)) == {label}


@pytest.mark.xfail(strict=True, reason='the marker-less fallback does not understand negation, enumeration or articles')
@pytest.mark.parametrize('reply', KNOWN_FALLBACK_LIMITS)
def test_known_fallback_limits(reply: str) -> None:
    assert parse_answers(_make_state(reply)) == set()


def test_fallback_reads_the_last_standalone_capital_only() -> None:
    """A valid label earlier in the reply is not picked up once a later standalone capital is not a label."""
    assert parse_answers(_make_state('The answer is B. I hope this helps!')) == set()
    assert parse_answers(_make_state('ABCD')) == set()
    assert parse_answers(_make_state('vitamin B12')) == set()


@pytest.mark.parametrize('label', ['A', 'B', 'C', 'D'])
def test_constant_output_model_scores_zero_on_a_constant_target_file(tmp_path: Any, label: str) -> None:
    """End-to-end floor: a model that never answers scores 0, whichever label the gold key favours.

    Regression test: the mock model's constant reply ends its last capitalised word with 'D...',
    so a file whose answers are all 'D' used to report accuracy 1.0 for a model that chose nothing.
    """
    import json

    from evalscope import run_task

    data = tmp_path / 'data'
    data.mkdir()
    rows = [
        {'id': str(i), 'question': f'Question {i}?', 'A': 'w', 'B': 'x', 'C': 'y', 'D': 'z', 'answer': label}
        for i in range(8)
    ]
    (data / 'example_val.jsonl').write_text('\n'.join(json.dumps(row) for row in rows) + '\n')
    (data / 'example_dev.jsonl').write_text(json.dumps(rows[0]) + '\n')
    work_dir = tmp_path / 'run'
    run_task(
        TaskConfig(
            model='mock',
            eval_type='mock_llm',
            datasets=['general_mcq'],
            dataset_args={'general_mcq': {'local_path': str(data), 'subset_list': ['example']}},
            work_dir=str(work_dir),
            no_timestamp=True,
        )
    )
    report = json.loads((work_dir / 'reports' / 'mock' / 'general_mcq.json').read_text())
    accuracy = report['metrics'][0]
    assert accuracy['num'] == len(rows)
    assert accuracy['num_correct'] == 0
    assert accuracy['score'] == 0.0

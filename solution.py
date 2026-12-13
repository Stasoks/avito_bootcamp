"""Максимальная цена покупателя. Запуск и проверка описаны в README."""

# %% Импорты
import argparse
import bisect
import csv
import hashlib
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import pandas as pd
import torch
from torch import nn
from catboost import CatBoostClassifier, Pool
from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedTokenizerFast


# %% Кандидаты из реплик покупателя
NONE = "NONE"
SPACE = r"[ \t\u00a0\u2007\u2009\u202f]"
LETTER = r"[^\W\d_]"
FLAGS = re.IGNORECASE | re.VERBOSE

# Проверяю разряды с пробелами раньше обычных чисел, иначе потеряю часть суммы.
NUMBER = rf"""
    (?<!\d)
    (?:
        \d{{1,3}} (?: {SPACE}+ \d{{3}} )+
      | \d{{1,3}} (?: [.,'’] \d{{3}} )+
      | \d+
    )
    (?: [.,] \d+ )?
    (?!\d)
"""
SCALE = r"""
    (?:
        тысяч(?:а|и|у|е|ей|ью|ам|ами|ах)?
      | тыщ(?:а|и|у)? | тысч | тыс\.? | т\.?
      | миллион(?:а|ов|у|ом|е)? | мильон(?:а|ов)? | милион(?:а|ов)?
      | млн\.? | миль | мил(?:л)?\.? | мл\.? | [мm]\.?
      | лям(?:а|ов|чик(?:а)?)? | лимон(?:а|ов)?
      | косар(?:ь|я|ей) | сот(?:ня|ни|ню|ен) | штук(?:а|и|у)? | [кk]{1,2}
    )
"""
CURRENCY_WORD = r"""
    (?:
        руб(?:лей|л(?:я|ь|ём|ем|ю))?\.? | рэ | р\.? | rub
      | доллар(?:а|ов|ы)? | бакс(?:а|ов|ы)? | usd
      | евро | eur
      | тенге | тг\.? | kzt | юан(?:ь|я|ей) | cny
    )
"""
CURRENCY_SYMBOL = r"[₽$€₸¥]"
CURRENCY = rf"(?: {CURRENCY_SYMBOL} | {CURRENCY_WORD} (?!\w) )"

NUMBER_WORD = r"""
    (?:
        нол[ья] | нул[ья] | один | одн(?:а|у|ого|ой) | единичк[ау]
      | два | две | двух | трое | три | тр[её]х | четыр(?:е|ёх|ех)
      | пят(?:ь|и) | шест(?:ь|и) | сем(?:ь|и) | восемь | восьми | девят(?:ь|и)
      | (?:один|две|три|четыр|пят|шест|сем|восем|девят)надцать | десять
      | двадцать | тридцать | сорок | (?:пять|шесть|семь|восемь)десят | девяносто
      | сто | двести | триста | четыреста | (?:пять|шесть|семь|восемь|девять)сот
      | тр[её]хсот | двухсот | полтор[аы] | пар[ау]
    )
"""
WORD_NUMBER = rf"(?<!\w) {NUMBER_WORD} (?: {SPACE}+ {NUMBER_WORD} ){{0,3}} (?!\w)"
MONEY_WORD = r"""
    (?:
        тысяч(?:а|и|у|ей) | тыщ(?:а|и|у) | миллион(?:а|ов)?
      | мильон(?:а|ов)? | милион(?:а|ов)? | полмиллиона | полтысячи
      | лям(?:а|ов|он|чик(?:а)?)? | лимон(?:а|ов)? | косар(?:ь|я|ей)
      | сотк[ауи] | полтинник(?:а)? | десятк[ауи] | пят[её]рк[ауи] | двестиписят
    )
"""
NUMBER_RE = re.compile(NUMBER, FLAGS)
WORD_RE = re.compile(WORD_NUMBER, FLAGS)
MONEY_WORD_RE = re.compile(rf"(?<!\w) {MONEY_WORD} (?!\w)", FLAGS)
TAIL_RE = re.compile(
    rf"""
        (?: {SPACE}* (?P<scale>{SCALE}) (?: (?!{LETTER}) | (?={CURRENCY}) ) )?
        (?: {SPACE}* (?P<currency>{CURRENCY}) )?
    """,
    FLAGS,
)
PREFIX_RE = re.compile(
    rf"""
        (?: {CURRENCY_SYMBOL} | (?<!\w) (?: {CURRENCY} | {SCALE} (?!{LETTER}) ) )
        {SPACE}* (?: за {SPACE}+ )? {NUMBER}
    """,
    FLAGS,
)
CONTINUATION_RE = re.compile(rf"{SPACE}* (?: {NUMBER} | {WORD_NUMBER} )", FLAGS)
RATE_RE = re.compile(
    rf"""
        {SPACE}* (?: / {SPACE}* | (?:за|в) {SPACE}+ )
        (?: мес\.? | месяц | час | сутки | день | квадрат | куб | кг | кв\.? {SPACE}* м )
        (?!\w)
    """,
    FLAGS,
)
PRICE_BEFORE_RE = re.compile(
    rf"\b(?:за|до|дам|отдам|могу|готов[аы]?|есть|предлагаю|максимум|потолок|бюджет|цена)"
    rf" (?:{SPACE}|[:=])+ $",
    FLAGS,
)
PRICE_AFTER_RE = re.compile(rf"^ (?:{SPACE}|[,!?])+ (?:заберу|возьму|куплю|предлагаю)\b", FLAGS)


@dataclass(frozen=True)
class Candidate:
    start: int
    end: int
    kind: str


def extract_candidates(text: str) -> list[Candidate]:
    """Возвращаю границы кандидатов в исходном сообщении покупателя."""
    spans = {}

    def add(start: int, end: int, kind: str) -> None:
        spans.setdefault((start, end), kind)
        if text[end - 1] == ".":
            spans.setdefault((start, end - 1), kind)

    def add_suffixes(start: int, end: int, kind: str) -> re.Match:
        suffix = TAIL_RE.match(text, end)
        for field in ("scale", "currency"):
            if suffix.group(field):
                add(start, suffix.end(field), kind)
        rate = RATE_RE.match(text, suffix.end())
        if rate:
            add(start, rate.end(), "rate")
        return suffix

    def add_continuation(start: int, end: int, kind: str) -> None:
        continuation = CONTINUATION_RE.match(text, end)
        if continuation:
            add(start, continuation.end(), kind)
            add_suffixes(start, continuation.end(), kind)

    for match in NUMBER_RE.finditer(text):
        start, end = match.span()
        add(start, end, "number")
        suffix = add_suffixes(start, end, "number")
        if suffix.group("scale") and not suffix.group("currency"):
            add_continuation(start, suffix.end("scale"), "compound")

    for match in WORD_RE.finditer(text):
        start, end = match.span()
        suffix = add_suffixes(start, end, "words")
        if (
            suffix.end() > end
            or re.search(SPACE, match[0])
            or PRICE_BEFORE_RE.search(text[:start])
            or PRICE_AFTER_RE.search(text[end:])
            or not (text[:start] + text[end:]).strip(" \t.,!?…")
        ):
            add(start, end, "words")
        if suffix.group("scale") and not suffix.group("currency"):
            add_continuation(start, suffix.end("scale"), "compound")

    for match in MONEY_WORD_RE.finditer(text):
        start, end = match.span()
        add(start, end, "words")
        suffix = add_suffixes(start, end, "words")
        if not suffix.group("currency"):
            add_continuation(start, end, "compound")

    for match in PREFIX_RE.finditer(text):
        start, end = match.span()
        add(start, end, "prefix")
        add_suffixes(start, end, "prefix")

    return [Candidate(start, end, spans[start, end]) for start, end in sorted(spans)]


# %% Чтение данных и точный macro-F1
VERTICALS = ("Goods", "Transport", "Realty", "Services")


@dataclass(frozen=True)
class Chat:
    chat_id: str
    vertical: str
    messages: tuple[tuple[bool, str], ...]
    target: str | None


@dataclass(frozen=True)
class Span:
    message: int
    start: int
    end: int
    text: str
    kind: str


def read_split(path: Path) -> list[Chat]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return [
            Chat(
                row["chat_id"],
                row["vertical"],
                tuple((m["side"], m["text"]) for m in json.loads(row["payload"])),
                row.get("target"),
            )
            for row in csv.DictReader(file)
        ]


def spans(chat: Chat) -> list[Span]:
    return [
        Span(index, item.start, item.end, text[item.start : item.end], item.kind)
        for index, (seller, text) in enumerate(chat.messages)
        if seller is False
        for item in extract_candidates(text)
    ]


def f1(chats: list[Chat], predictions) -> dict[str, float]:
    counts = defaultdict(Counter)
    for chat, prediction in zip(chats, predictions, strict=True):
        counts[chat.vertical]["P"] += prediction != NONE
        counts[chat.vertical]["T"] += chat.target != NONE
        counts[chat.vertical]["C"] += prediction != NONE and prediction == chat.target
    scores = {
        vertical: 2 * counts[vertical]["C"] / max(1, counts[vertical]["P"] + counts[vertical]["T"])
        for vertical in VERTICALS
    }
    return {"macro": float(np.mean(list(scores.values()))), **scores}


def best_prices(score_maps: list[dict[str, float]]) -> tuple[np.ndarray, np.ndarray]:
    prices, margins = [], []
    for options in score_maps:
        price, score = max(
            ((price, score) for price, score in options.items() if price != NONE),
            key=lambda item: item[1],
            default=(NONE, -np.inf),
        )
        prices.append(price)
        margins.append(score - options[NONE])
    return np.array(prices, dtype=object), np.array(margins)


def mixture(score_sets, weights, temperatures=None) -> list[dict[str, float]]:
    temperatures = temperatures if temperatures is not None else [1.0] * len(weights)
    mixed = []
    for maps in zip(*score_sets, strict=True):
        pooled = defaultdict(float)
        for options, weight, temperature in zip(maps, weights, temperatures, strict=True):
            if not weight:
                continue
            scores = np.asarray(list(options.values()), dtype=np.float64) / temperature
            probabilities = np.exp(scores - scores.max())
            probabilities /= probabilities.sum()
            for price, probability in zip(options, probabilities, strict=True):
                pooled[price] += weight * probability
        mixed.append(
            {price: float(np.log(max(probability, 1e-20))) for price, probability in pooled.items()}
        )
    return mixed


def decisions(chats, prices, margins, thresholds) -> list[str]:
    return [
        str(price) if margin >= thresholds[chat.vertical] else NONE
        for chat, price, margin in zip(chats, prices, margins, strict=True)
    ]


DIGITS_RE = re.compile(r"\d+(?:(?:[.,'’]|[ \u00a0\u202f\u2009])\d+)*")
MILLION_RE = re.compile(r"^\s*(?:млн|мил|миль|мили|лям|лимон|м\b|m\b)")
THOUSAND_RE = re.compile(r"^\s*(?:ты[сщ]|т(?=\W|р|$)|[кk](?=\W|$)|косар)")
HUNDRED_RE = re.compile(r"^\s*сот")


def amount_features(price: str) -> tuple[float, int, int]:
    """Оценка порядка суммы, разрядность и количество цифр."""
    price = price.casefold()
    components = list(DIGITS_RE.finditer(price))
    if not components:
        lexemes = ((MILLION_RE, 1_000_000, 6), (THOUSAND_RE, 1_000, 3), (HUNDRED_RE, 100, 2))
        for pattern, amount, exponent in lexemes:
            if pattern.search(price):
                return float(np.log10(amount)), exponent, 0
        return -1.0, 0, 0
    total, scale, digit_count = 0.0, 0, 0
    for index, component in enumerate(components):
        end = components[index + 1].start() if index + 1 < len(components) else len(price)
        tail = price[component.end() : end]
        raw = component[0]
        digit_count += sum(character.isdecimal() for character in raw)
        multiplier = 0
        for pattern, exponent in ((MILLION_RE, 6), (THOUSAND_RE, 3), (HUNDRED_RE, 2)):
            if pattern.search(tail):
                multiplier = exponent
                break
        scale = max(scale, multiplier)
        clean = re.sub(r"[\s'’]", "", raw)
        pieces = re.split(r"[.,]", clean)
        if len(pieces) > 1 and (len(pieces[-1]) != 3 or multiplier):
            clean = "".join(pieces[:-1]) + "." + pieces[-1]
        else:
            clean = "".join(pieces)
        if len(clean) < 20:
            total += float(clean) * 10**multiplier
    return float(np.log10(1 + total)), scale, digit_count


# %% Признаки для CatBoost
TOKEN_RE = re.compile(r"[а-яёa-z]+|[^\w\s]", re.IGNORECASE)
CAT_NUMBER_RE = re.compile(r"\d+(?:[., \u00a0\u202f]\d+)*")
CUES = {
    "buy": r"забер|возьм|куп(?:лю|им|ить)|приобр|забират",
    "offer": r"предлага|готов|могу|можем|отдам|дам|даю|устроит",
    "limit": r"максим|потолок|бюджет|выше|дешевле|только",
    "condition": r"если|сегодня|завтра|сразу|самовывоз|прямо",
    "bargain": r"торг|уступ|скин|сниз|подвин|крайн|последн|миним",
    "discount": r"скидк|сброс|минус|вычест|дешевле на|скинете на",
    "shipping": r"доставк|пересыл|почт|транспортн|авитодостав",
    "exchange": r"обмен|меняю|доплат|плюсом",
    "unit": r"штук|комплект|килограмм|метр|сутки|месяц|часть|шт\b",
    "accept": r"хорошо|договорил|соглас|устраива|давайте|беру|подходит",
    "reject": r"дорого|отказ|не готов|не смогу|не получ|нет спасибо|не интерес",
    "seller": r"продаю|выставл|указан|в объявлен|стоит|оценил",
}
CUES = {name: re.compile(pattern) for name, pattern in CUES.items()}
CATEGORICAL = (
    "vertical",
    "kind",
    "prev_role",
    "next_role",
    "left_word",
    "right_word",
    "left_pair",
    "right_pair",
    "scale_form",
)


def describe(chat, options):
    messages = [text.casefold() for _, text in chat.messages]
    buyer_text = " ".join(text for (seller, _), text in zip(chat.messages, messages) if not seller)
    seller_text = " ".join(text for (seller, _), text in zip(chat.messages, messages) if seller)
    amounts = [amount_features(span.text) for span in options]
    magnitudes = [item[0] for item in amounts]
    global_features = {
        "vertical": chat.vertical,
        "message_count": len(messages),
        "buyer_chars": len(buyer_text),
        "seller_chars": len(seller_text),
        "candidate_count": len(options),
        "candidate_unique": len({span.text for span in options}),
        "candidate_messages": len({span.message for span in options}),
        "max_amount": max(magnitudes, default=-1.0),
    }
    for zone, text in (("buyer", buyer_text), ("seller", seller_text)):
        for cue, pattern in CUES.items():
            global_features[f"{zone}_{cue}"] = len(pattern.findall(text))

    empty_categories = dict.fromkeys(CATEGORICAL[1:], "")
    features = [{**global_features, **empty_categories, "kind": "none"}]
    texts = ["нет_цены " + CAT_NUMBER_RE.sub(" ЧИСЛО ", buyer_text)]
    for span, (amount, scale, digit_count) in zip(options, amounts, strict=True):
        index, start, end = span.message, span.start, span.end
        text = messages[index]
        left, right = text[:start], text[end:]
        before = messages[index - 1] if index > 0 else ""
        after = messages[index + 1] if index + 1 < len(messages) else ""
        left_tokens, right_tokens = TOKEN_RE.findall(left), TOKEN_RE.findall(right)
        amount_text = span.text.casefold()
        row = {
            **global_features,
            "kind": span.kind,
            "prev_role": str(chat.messages[index - 1][0]) if index else "",
            "next_role": str(chat.messages[index + 1][0]) if after else "",
            "left_word": left_tokens[-1] if left_tokens else "",
            "right_word": right_tokens[0] if right_tokens else "",
            "left_pair": " ".join(left_tokens[-2:]),
            "right_pair": " ".join(right_tokens[:2]),
            "scale_form": CAT_NUMBER_RE.sub("#", amount_text),
            "message_index": index,
            "message_from_end": len(messages) - index - 1,
            "message_fraction": index / max(1, len(messages) - 1),
            "chars_before": start,
            "chars_after": len(text) - end,
            "price_chars": len(span.text),
            "question": int("?" in text),
            "amount": amount,
            "scale": scale,
            "digits": digit_count,
            "higher_amounts": len({value for value in magnitudes if value > amount}),
            "lower_amounts": len({value for value in magnitudes if 0 <= value < amount}),
            "amount_gap": max(magnitudes) - amount,
            "same_spelling": sum(other.text == span.text for other in options),
            "same_message": sum(other.message == index for other in options),
            "subspan_count": sum(
                other.message == index and start <= other.start and end >= other.end for other in options
            ),
            "in_seller": seller_text.count(amount_text),
            "in_neighbors": before.count(amount_text) + after.count(amount_text),
            "after_range": int(bool(re.search(r"\d\s*[-–—−/]\s*$", left))),
            "before_range": int(bool(re.match(r"\s*[-–—−/]\s*\d", right))),
        }
        for zone, context in (
            ("left", left[-45:]),
            ("right", right[:45]),
            ("before", before[-120:]),
            ("after", after[:120]),
        ):
            for cue, pattern in CUES.items():
                row[f"{zone}_{cue}"] = int(bool(pattern.search(context)))
        features.append(row)
        marked = left[-130:] + " ЦЕНА_СТАРТ " + row["scale_form"] + " ЦЕНА_КОНЕЦ " + right[:130]
        contexts = [before[-90:], marked, after[:90]]
        texts.append(" КОНТЕКСТ ".join(CAT_NUMBER_RE.sub(" ЧИСЛО ", context) for context in contexts))
    return features, texts


def make_records(chats, training=False):
    features, texts, labels, choices = [], [], [], []
    for chat in chats:
        options = spans(chat)
        prices = [NONE, *(span.text for span in options)]
        if training and chat.target not in prices:
            continue
        rows, contexts = describe(chat, options)
        features.extend(rows)
        texts.extend(contexts)
        labels.extend(int(price == chat.target) for price in prices)
        choices.append((chat.chat_id, prices))
    return features, texts, np.asarray(labels), choices


def make_pool(records, include_labels=False, grouped=False, columns=None):
    features, _, labels, choices = records
    table = pd.DataFrame(features).fillna(0)
    if columns is not None:
        table = table.reindex(columns=columns, fill_value=0)
    return Pool(
        table,
        label=labels if include_labels else None,
        group_id=np.repeat(np.arange(len(choices)), [len(prices) for _, prices in choices])
        if grouped
        else None,
        cat_features=list(CATEGORICAL),
    )


def score_maps(choices, scores):
    output = []
    start = 0
    for _, prices in choices:
        options = {}
        for price, score in zip(prices, scores[start : start + len(prices)], strict=True):
            options[price] = max(float(score), options.get(price, -np.inf))
        output.append(options)
        start += len(prices)
    return output


def cat_scores(chats, run):
    records = make_records(chats)
    model = CatBoostClassifier()
    model.load_model(str(run / "model.cbm"))
    pool = make_pool(records, columns=model.feature_names_)
    scores = model.predict(pool, prediction_type="RawFormulaVal", thread_count=3)
    return score_maps(records[3], scores)


# %% Общие окна, ранжирование и извлечение границ
VERTICAL_TEXT = {
    "Goods": "Товары",
    "Transport": "Транспорт",
    "Realty": "Недвижимость",
    "Services": "Услуги",
}
FEATURE_COUNT = 10
MASKED = -1e4
MAX_SPAN_TOKENS = 14
EMBEDDING_PREFIX = "backbone.embeddings."


@dataclass
class Window:
    chat_id: int
    content: str
    ids: list[int]
    offsets: list[tuple[int, int]]
    roles: list[int]
    options: list[tuple[str, int, int, list[float]]]
    rank_targets: list[int]
    qa_targets: list[tuple[int, int]]


def build_text(chat):
    content = VERTICAL_TEXT[chat.vertical]
    bounds = []
    for seller, text in chat.messages:
        content += "\nПродавец: " if seller else "\nПокупатель: "
        bounds.append((len(content), len(content) + len(text)))
        content += text
    return content, bounds


def exact_gold(chat, bounds):
    if chat.target in (NONE, None):
        return []
    gold = []
    for (seller, text), (offset, _) in zip(chat.messages, bounds, strict=True):
        if seller:
            continue
        start = text.find(chat.target)
        while start >= 0:
            end = start + len(chat.target)
            cuts_left = start > 0 and text[start - 1].isdigit() and text[start].isdigit()
            cuts_right = end < len(text) and text[end - 1].isdigit() and text[end].isdigit()
            if not (cuts_left or cuts_right):
                gold.append((offset + start, offset + end))
            start = text.find(chat.target, start + 1)
    return gold


def encode_dialogues(chats, tokenizer, max_length):
    windows = []
    capacity = max_length - 2
    overlap = max(24, capacity // 4)
    cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    for batch_start in range(0, len(chats), 128):
        batch = chats[batch_start : batch_start + 128]
        texts, all_bounds = zip(*(build_text(chat) for chat in batch), strict=True)
        encoded = tokenizer(
            list(texts), add_special_tokens=False, return_offsets_mapping=True, verbose=False
        )
        for index, (chat, text, bounds, tokens, offsets) in enumerate(
            zip(batch, texts, all_bounds, encoded.input_ids, encoded.offset_mapping, strict=True),
            batch_start,
        ):
            starts, ends = zip(*offsets, strict=True)
            roles = [-1] * len(tokens)
            for message, ((seller, _), (left, right)) in enumerate(
                zip(chat.messages, bounds, strict=True)
            ):
                if seller or left == right:
                    continue
                first, last = bisect.bisect_right(ends, left), bisect.bisect_left(starts, right)
                roles[first:last] = [message] * (last - first)

            def token_span(left, right):
                first = bisect.bisect_right(ends, left)
                last = bisect.bisect_left(starts, right) - 1
                return first, last

            candidates = spans(chat)
            amounts = [amount_features(span.text) for span in candidates]
            max_amount = max((value[0] for value in amounts), default=-1.0)
            options = []
            for span, (amount, scale, digit_count) in zip(candidates, amounts, strict=True):
                offset, _ = bounds[span.message]
                left, right = offset + span.start, offset + span.end
                first, last = token_span(left, right)
                if (
                    not 0 <= first <= last < len(tokens)
                    or roles[first] != roles[last]
                    or roles[first] < 0
                ):
                    continue
                features = [
                    amount / 8,
                    scale / 6,
                    min(digit_count, 20) / 10,
                    (max_amount - amount) / 8,
                    span.message / max(1, len(chat.messages) - 1),
                    min(len(span.text), 40) / 20,
                    (left - starts[first]) / 4,
                    (ends[last] - right) / 4,
                    float(span.kind == "compound"),
                    float(span.kind == "rate"),
                ]
                options.append((span.text, first, last, features))
            gold_pairs = []
            for left, right in exact_gold(chat, bounds):
                first, last = token_span(left, right)
                if (
                    0 <= first <= last < len(tokens)
                    and text[starts[first] : ends[last]].strip() == chat.target
                ):
                    gold_pairs.append((first, last))
            rank_has_gold = any(option[0] == chat.target for option in options)
            for left in range(0, len(tokens), capacity - overlap):
                right = min(left + capacity, len(tokens))
                local_options = [(NONE, 0, 0, [0.0] * FEATURE_COUNT)]
                local_options.extend(
                    (price, first - left + 1, last - left + 1, features)
                    for price, first, last, features in options
                    if left <= first <= last < right
                )
                local_rank = [
                    position for position, option in enumerate(local_options) if option[0] == chat.target
                ]
                local_qa = [
                    (first - left + 1, last - left + 1)
                    for first, last in gold_pairs
                    if left <= first <= last < right
                ]
                if not local_rank and rank_has_gold:
                    local_rank = [0]
                if not local_qa and (gold_pairs or chat.target == NONE):
                    local_qa = [(0, 0)]
                windows.append(
                    Window(
                        index,
                        text,
                        [cls_id, *tokens[left:right], sep_id],
                        [(0, 0), *offsets[left:right], (0, 0)],
                        [-1, *roles[left:right], -1],
                        local_options,
                        local_rank,
                        local_qa,
                    )
                )
                if right == len(tokens):
                    break
    return windows


def make_batches(windows, batch_size, rng=None, max_tokens=None):
    order = np.arange(len(windows)) if rng is None else rng.permutation(len(windows))
    runs = []
    block_size = batch_size * 32 if rng is not None else len(order)
    for start in range(0, len(order), block_size):
        ordered = sorted(order[start : start + block_size], key=lambda index: len(windows[index].ids))
        batch = []
        for index in ordered:
            window = windows[index]
            padded_length = (len(window.ids) + 7) // 8 * 8
            if len(batch) == batch_size or (
                batch and max_tokens and padded_length * (len(batch) + 1) > max_tokens
            ):
                runs.append(batch)
                batch = []
            batch.append(window)
        if batch:
            runs.append(batch)
    if rng is not None:
        rng.shuffle(runs)
    return runs


def collate(windows, pad_id, device):
    token_count = (max(len(window.ids) for window in windows) + 7) // 8 * 8
    option_count = max(len(window.options) for window in windows)
    size = len(windows)
    tokens = np.full((size, token_count), pad_id, dtype=np.int64)
    attention = np.zeros_like(tokens, dtype=bool)
    buyer = np.zeros_like(tokens, dtype=bool)
    roles = np.full_like(tokens, -1)
    bounds = np.zeros((size, option_count, 2), dtype=np.int64)
    features = np.zeros((size, option_count, FEATURE_COUNT), dtype=np.float32)
    available = np.zeros((size, option_count), dtype=bool)
    rank_label = np.zeros_like(available)
    qa_count = max(1, max(len(window.qa_targets) for window in windows))
    qa_positions = np.zeros((size, qa_count, 2), dtype=np.int64)
    qa_available = np.zeros((size, qa_count), dtype=bool)
    for row, window in enumerate(windows):
        length = len(window.ids)
        tokens[row, :length] = window.ids
        attention[row, :length] = True
        roles[row, :length] = window.roles
        buyer[row, :length] = roles[row, :length] >= 0
        buyer[row, 0] = True
        for column, (_, first, last, numeric) in enumerate(window.options):
            bounds[row, column] = first, last
            features[row, column] = numeric
            available[row, column] = True
        rank_label[row, window.rank_targets] = True
        for column, pair in enumerate(window.qa_targets):
            qa_positions[row, column] = pair
            qa_available[row, column] = True
    arrays = (
        tokens,
        attention,
        buyer,
        bounds,
        features,
        available,
        rank_label,
        qa_positions,
        qa_available,
        roles,
    )
    return tuple(torch.from_numpy(array).to(device) for array in arrays)


class PriceEncoder(nn.Module):
    def __init__(self, backbone, joint_qa=False):
        super().__init__()
        self.backbone = backbone
        self.joint_qa = joint_qa
        width = backbone.config.hidden_size
        self.pointer = nn.Linear(width, 2)
        if joint_qa:
            self.start_projection = nn.Linear(width, 64)
            self.end_projection = nn.Linear(width, 64)
        self.span_head = nn.Sequential(
            nn.Linear(width * 3 + FEATURE_COUNT, 192), nn.GELU(), nn.Dropout(0.10), nn.Linear(192, 1)
        )

    def forward(self, tokens, attention, buyer, bounds, features, available, roles=None):
        hidden = self.backbone(
            input_ids=tokens,
            attention_mask=attention,
            output_attentions=False,
            output_hidden_states=False,
        ).last_hidden_state
        rows = torch.arange(len(tokens), device=tokens.device)[:, None]
        left, right = hidden[rows, bounds[:, :, 0]], hidden[rows, bounds[:, :, 1]]
        context = hidden[:, :1].expand_as(left)
        representation = torch.cat((left, right, context, features.to(left.dtype)), dim=-1)
        ranks = self.span_head(representation).squeeze(-1).float().masked_fill(~available, MASKED)
        pointer = self.pointer(hidden).float().masked_fill(~buyer.unsqueeze(-1), MASKED)
        if self.joint_qa and roles is not None:
            pointer = self.joint_spans(hidden, pointer, roles)
        return ranks, pointer

    def joint_spans(self, hidden, pointer, roles):
        length = hidden.shape[1]
        start = torch.arange(length, device=hidden.device)[:, None]
        end = start + torch.arange(MAX_SPAN_TOKENS, device=hidden.device)
        safe_end = end.clamp(max=length - 1)
        left = self.start_projection(hidden)
        right = self.end_projection(hidden)[:, safe_end]
        interactions = (left[:, :, None] * right).sum(dim=-1).float() / math.sqrt(left.shape[-1])
        scores = pointer[:, :, 0, None] + pointer[:, safe_end, 1] + interactions
        valid = (end < length) & (roles[:, :, None] >= 0) & (roles[:, :, None] == roles[:, safe_end])
        valid[:, 0, 0] = True
        return scores.masked_fill(~valid, MASKED)


def qa_proposals(pointer, joint_qa):
    if joint_qa:
        flattened = (pointer - pointer[:, :1, :1]).flatten(1)
        scores, indices = flattened.topk(min(48, flattened.shape[1]), dim=1)
        return [
            [
                (
                    index // MAX_SPAN_TOKENS,
                    index // MAX_SPAN_TOKENS + index % MAX_SPAN_TOKENS,
                    float(score),
                )
                for index, score in zip(row_indices, row_scores, strict=True)
                if score >= -12
            ]
            for row_scores, row_indices in zip(scores.cpu().numpy(), indices.cpu().numpy(), strict=True)
        ]
    starts, ends = pointer.unbind(dim=-1)
    top = min(12, starts.shape[1])
    start_scores, start_positions = (starts - starts[:, :1]).topk(top, dim=1)
    end_scores, end_positions = (ends - ends[:, :1]).topk(top, dim=1)
    return [
        [
            (left, right, float(first_score + last_score))
            for left, first_score in zip(row_starts, row_start_scores, strict=True)
            for right, last_score in zip(row_ends, row_end_scores, strict=True)
            if left <= right < left + MAX_SPAN_TOKENS and first_score + last_score >= -12
        ]
        for row_starts, row_ends, row_start_scores, row_end_scores in zip(
            start_positions.cpu().numpy(),
            end_positions.cpu().numpy(),
            start_scores.cpu().numpy(),
            end_scores.cpu().numpy(),
            strict=True,
        )
    ]


@torch.inference_mode()
def encoder_predict(model, windows, tokenizer, device, chat_count, batch_size=64, qa=True):
    model.eval()
    mixed_precision = device.type == "cuda" and torch.cuda.is_bf16_supported()
    rank_scores = [{NONE: 0.0} for _ in range(chat_count)]
    qa_scores = [{NONE: 0.0} for _ in range(chat_count)] if qa else None
    for batch in make_batches(windows, batch_size):
        values = collate(batch, tokenizer.pad_token_id, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed_precision):
            ranks, pointer = model(*values[:6], roles=values[-1] if qa else None)
        ranks = (ranks - ranks[:, :1]).cpu().numpy()
        if qa:
            proposals = qa_proposals(pointer, model.joint_qa)
        for row, window in enumerate(batch):
            output = rank_scores[window.chat_id]
            for (price, _, _, _), score in zip(window.options, ranks[row]):
                output[price] = max(output.get(price, -math.inf), float(score))
            if not qa:
                continue
            output = qa_scores[window.chat_id]
            for left, right, score in proposals[row]:
                if (
                    right >= len(window.roles)
                    or window.roles[left] < 0
                    or window.roles[left] != window.roles[right]
                ):
                    continue
                price = (
                    window.content[window.offsets[left][0] : window.offsets[right][1]]
                    .strip()
                    .rstrip("?")
                    .rstrip()
                )
                if price and price != NONE and len(price) <= 64:
                    output[price] = max(output.get(price, -math.inf), score)
    return rank_scores, qa_scores


def load_tokenizer(source):
    try:
        return AutoTokenizer.from_pretrained(source, local_files_only=True)
    except ValueError as error:
        # В некоторых сохранённых конфигурациях токенизатор называется иначе.
        if "TokenizersBackend" not in str(error):
            raise
        return PreTrainedTokenizerFast.from_pretrained(source, local_files_only=True)


def backbone_config(source):
    config = AutoConfig.from_pretrained(source, local_files_only=True)
    if config.model_type == "modernbert":
        config.reference_compile = False
    return config


def checkpoint_state(run, config, parents=()):
    run = Path(run).resolve()
    if run in parents:
        raise ValueError(f"Circular checkpoint ancestry for {run}.")
    parent = getattr(config, "price_checkpoint_parent", None)
    if parent:
        parent = (run / parent).resolve()
        state = checkpoint_state(parent, backbone_config(parent), (*parents, run))
    else:
        state = {}
    tensors = torch.load(run / "model.pt", map_location="cpu", weights_only=True, mmap=True)
    if getattr(config, "price_additive_checkpoint", False):
        state.update(
            {
                name: state[name] + correction.to(state[name].dtype)
                for name, correction in tensors.items()
            }
        )
    else:
        state.update(tensors)
    if getattr(config, "price_frozen_embeddings", False):
        state.update(
            torch.load(run / "frozen_embeddings.pt", map_location="cpu", weights_only=True, mmap=True)
        )
    if source := getattr(config, "price_embedding_source", None):
        pretrained = AutoModel.from_pretrained(source, local_files_only=True)
        state.update(
            {
                EMBEDDING_PREFIX + name: value
                for name, value in pretrained.embeddings.state_dict().items()
            }
        )
    return state


def load_encoder(run, device):
    tokenizer = load_tokenizer(run)
    config = backbone_config(run)
    try:
        from accelerate import init_empty_weights
    except ImportError:
        initialization = nullcontext()
    else:
        initialization = init_empty_weights(include_buffers=False)
    with initialization:
        model = PriceEncoder(AutoModel.from_config(config), getattr(config, "price_joint_qa", False))
    model.load_state_dict(checkpoint_state(run, config), assign=True)
    return model.to(device).eval(), tokenizer


# %% Повторная оценка с маркерами
class MarkedPriceEncoder(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        width = backbone.config.hidden_size
        self.score = nn.Sequential(
            nn.Linear(2 * width + FEATURE_COUNT, 160),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(160, 1),
        )

    def forward(self, tokens, attention, centers, features):
        hidden = self.backbone(
            input_ids=tokens,
            attention_mask=attention,
            output_attentions=False,
            output_hidden_states=False,
        ).last_hidden_state
        row = torch.arange(len(tokens), device=tokens.device)
        representation = torch.cat(
            (hidden[:, 0], hidden[row, centers], features.to(hidden.dtype)), dim=1
        )
        return self.score(representation).squeeze(1).float()


def build_model(donor):
    old, tokenizer = load_encoder(donor, torch.device("cpu"))
    vocab = tokenizer.get_vocab()
    tokenizer.price_markers = (
        vocab.get("[unused1]", tokenizer.cls_token_id),
        vocab.get("[unused2]", tokenizer.sep_token_id),
    )
    return MarkedPriceEncoder(old.backbone), tokenizer


def load_cross(run, device):
    metadata = json.loads((run / "result.json").read_text(encoding="utf-8"))
    model, tokenizer = build_model((run / metadata["donor"]).resolve())
    state = torch.load(run / "model.pt", map_location="cpu", mmap=True, weights_only=True)
    expected = {
        name for name, _ in model.named_parameters() if not name.startswith("backbone.embeddings.")
    }
    if set(state) != expected:
        raise ValueError(f"{run}: checkpoint does not match the marked encoder.")
    model.load_state_dict(state, strict=False)
    return model.to(device).eval(), tokenizer


def windows_for(chats, tokenizer, max_length, training=False):
    windows = encode_dialogues(chats, tokenizer, max_length - 2)
    return [
        window for window in windows if len(window.options) > 1 and (window.rank_targets or not training)
    ]


def batches_for(windows, max_tokens, max_options, rng=None):
    order = np.arange(len(windows)) if rng is None else rng.permutation(len(windows))
    batches = []
    for start in range(0, len(order), 384):
        ordered = sorted(order[start : start + 384], key=lambda index: len(windows[index].ids))
        batch, options = [], 0
        for index in ordered:
            window = windows[index]
            count = len(window.options)
            length = (len(window.ids) + 9) // 8 * 8
            if batch and (count + options > max_options or (count + options) * length > max_tokens):
                batches.append(batch)
                batch, options = [], 0
            batch.append(window)
            options += count
        if batch:
            batches.append(batch)
    if rng is not None:
        rng.shuffle(batches)
    return batches


def forward_batch(model, windows, tokenizer, device):
    length = (max(len(window.ids) for window in windows) + 9) // 8 * 8
    size = sum(len(window.options) for window in windows)
    width = max(len(window.options) for window in windows)
    begin, end = tokenizer.price_markers
    ids = np.full((size, length), tokenizer.pad_token_id, dtype=np.int64)
    attention = np.zeros_like(ids, dtype=bool)
    centers = np.zeros(size, dtype=np.int64)
    features = np.zeros((size, FEATURE_COUNT), dtype=np.float32)
    positions = np.full((len(windows), width), size, dtype=np.int64)
    labels = np.zeros_like(positions, dtype=bool)
    index = 0
    for group, window in enumerate(windows):
        labels[group, window.rank_targets] = True
        for column, (_, left, right, numeric) in enumerate(window.options):
            seq = window.ids
            if column:
                seq = [*seq[:left], begin, *seq[left : right + 1], end, *seq[right + 1 :]]
                centers[index] = (left + right) // 2 + 1
            ids[index, : len(seq)] = seq
            attention[index, : len(seq)] = True
            positions[group, column] = index
            features[index] = numeric
            index += 1
    model_inputs = (torch.from_numpy(value).to(device) for value in (ids, attention, centers, features))
    with torch.autocast(
        device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda" and torch.cuda.is_bf16_supported(),
    ):
        logits = model(*model_inputs)
    padded = torch.cat((logits, logits.new_tensor([MASKED])))
    return padded[torch.from_numpy(positions).to(device)], torch.from_numpy(labels).to(device)


@torch.inference_mode()
def cross_predict(model, windows, tokenizer, device, count, max_tokens, max_options):
    model.eval()
    scores = [{NONE: 0.0} for _ in range(count)]
    for batch in batches_for(windows, max_tokens, max_options):
        logits, _ = forward_batch(model, batch, tokenizer, device)
        for window, row in zip(batch, (logits - logits[:, :1]).cpu().tolist(), strict=True):
            output = scores[window.chat_id]
            for (price, _, _, _), score in zip(window.options, row):
                output[price] = max(score, output.get(price, -math.inf))
    return scores


# %% GLiNER и оценка спанов
LABEL = "максимальная цена покупателя"
TOKEN = re.compile(r"<[^<>\n]{1,60}>|\d+|[^\W\d_]+|[^\s]")
WIDTH = 12


@dataclass
class PriceWindow:
    chat_id: int
    ids: list[int]
    first: list[int]
    options: list[tuple[str, int, int]]
    targets: list[int]


def split_chat(chat, expanded):
    words = [VERTICAL_TEXT[chat.vertical]]
    options = []
    for seller, text in chat.messages:
        words.extend(["Продавец" if seller else "Покупатель", ":"])
        offset = len(words)
        parts = list(TOKEN.finditer(text))
        words.extend(part[0] for part in parts)
        if seller:
            continue
        starts = {part.start(): index for index, part in enumerate(parts)}
        ends = {part.end(): index for index, part in enumerate(parts)}
        pairs = set()
        for candidate in extract_candidates(text):
            if candidate.start in starts and candidate.end in ends:
                pairs.add((starts[candidate.start], ends[candidate.end]))
        if expanded:
            anchors = {start for start, _ in pairs}
            anchors.update(i for i, part in enumerate(parts) if part[0].isdecimal())
            for start in anchors:
                for end in range(start, min(start + WIDTH, len(parts))):
                    if parts[end][0] in {"?", "!", ";", ":", "("}:
                        break
                    if parts[end][0] not in {",", "-", "+", "/"}:
                        pairs.add((start, end))
        for start, end in sorted(pairs):
            surface = text[parts[start].start() : parts[end].end()]
            if end - start < WIDTH and len(surface) <= 64:
                options.append((surface, offset + start, offset + end))
    return words, options


def encode_gliner(chats, gliner, max_length, expanded, training=False):
    tokenizer = gliner.data_processor.transformer_tokenizer
    prefix = [gliner.config.ent_token, LABEL, gliner.config.sep_token]
    windows = []
    for batch_start in range(0, len(chats), 96):
        items = []
        for index in range(batch_start, min(batch_start + 96, len(chats))):
            words, options = split_chat(chats[index], expanded)
            if options:
                items.append((index, words, options))
        if not items:
            continue
        tokens = tokenizer(
            [prefix + words for _, words, _ in items],
            is_split_into_words=True,
            add_special_tokens=False,
            verbose=False,
        )
        for row, (index, words, options) in enumerate(items):
            ids = tokens.input_ids[row]
            word_ids = tokens.word_ids(row)
            starts = [bisect.bisect_left(word_ids, word + len(prefix)) for word in range(len(words) + 1)]
            # В каждом окне есть метка и категория. Категорию использую как позицию для NONE.
            prompt = [tokenizer.cls_token_id, *ids[: starts[1]]]
            capacity = max_length - len(prompt) - 1
            left = 1
            while left < len(words):
                right = bisect.bisect_right(starts, starts[left] + capacity) - 1
                right = max(left + 1, right)
                local = [(NONE, 0, 0)]
                local.extend(
                    (price, start - left + 1, end - left + 1)
                    for price, start, end in options
                    if left <= start <= end < right
                )
                if len(local) > 1:
                    target = chats[index].target
                    labels = [i for i, (price, _, _) in enumerate(local) if price == target]
                    if not labels and any(price == target for price, _, _ in options):
                        labels = [0]
                    if labels or not training:
                        body = ids[starts[left] : starts[right]][:capacity]
                        first = [
                            1 + starts[0],
                            *(len(prompt) + pos - starts[left] for pos in starts[left:right]),
                        ]
                        window_ids = [*prompt, *body, tokenizer.sep_token_id]
                        windows.append(PriceWindow(index, window_ids, first, local, labels))
                if right >= len(words):
                    break
                left = max(left + 1, right - min(36, (right - left) // 3))
    return windows


def load_gliner(run):
    from gliner import GLiNER, GLiNERConfig
    from accelerate import init_empty_weights
    from safetensors import safe_open

    location = run.parent / "mdeberta"
    config = GLiNERConfig(**json.loads((location / "gliner_config.json").read_text()))
    tokenizer = AutoTokenizer.from_pretrained(location, local_files_only=True)
    tokenizer.add_tokens(["[FLERT]", config.ent_token, config.sep_token])
    config.class_token_index = tokenizer.convert_tokens_to_ids(config.ent_token)
    config.vocab_size = len(tokenizer)
    config.encoder_config = AutoConfig.from_pretrained(location, local_files_only=True)
    config.encoder_config.vocab_size = config.vocab_size
    with init_empty_weights(include_buffers=False):
        model = GLiNER(config, tokenizer=tokenizer, encoder_from_pretrained=False)
    params = torch.load(run / "model.pt", map_location="cpu", mmap=True, weights_only=True)
    with safe_open(location / "embeddings.safetensors", framework="pt", device="cpu") as frozen:
        for name in frozen.keys():
            if ".bert_layer.model.embeddings." in name:
                params["model." + name] = frozen.get_tensor(name)
    model.load_state_dict(params, strict=True, assign=True)
    if model.config.span_mode != "markerV0" or model.config.max_width != WIDTH:
        raise ValueError("Expected the markerV0 span head of gliner_multi-v2.1")
    return model


def score_batch(gliner, batch, device):
    size = len(batch)
    length = (max(len(w.ids) for w in batch) + 7) // 8 * 8
    word_count = max(len(w.first) for w in batch)
    count = max(len(w.options) for w in batch)
    ids = np.full(
        (size, length), gliner.data_processor.transformer_tokenizer.pad_token_id, dtype=np.int64
    )
    attention = np.zeros_like(ids)
    first = np.zeros((size, word_count), dtype=np.int64)
    word_mask = np.zeros_like(first, dtype=bool)
    bounds = np.zeros((size, count, 2), dtype=np.int64)
    valid = np.zeros((size, count), dtype=bool)
    gold = np.zeros_like(valid)
    for row, window in enumerate(batch):
        ids[row, : len(window.ids)] = window.ids
        attention[row, : len(window.ids)] = 1
        first[row, : len(window.first)] = window.first
        word_mask[row, : len(window.first)] = True
        bounds[row, : len(window.options)] = [(left, right) for _, left, right in window.options]
        valid[row, : len(window.options)] = True
        gold[row, window.targets] = True
    ids, attention, first, word_mask, bounds, valid, gold = (
        torch.from_numpy(value).to(device)
        for value in (ids, attention, first, word_mask, bounds, valid, gold)
    )
    model = gliner.model
    rows = torch.arange(size, device=device)[:, None]
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        tokens = model.token_rep_layer(ids, attention)
        label_positions = (ids == gliner.config.class_token_index).long().argmax(dim=1, keepdim=True)
        if not gliner.config.embed_ent_token:
            label_positions += 1
        prompt = model.prompt_rep_layer(tokens[rows, label_positions])
        words = tokens[rows, first]
    if gliner.config.has_rnn:
        words = model.rnn(words.float(), word_mask)
    # Считаю markerV0 только для выбранных спанов покупателя. Так экономлю память.
    marker = model.span_rep_layer.span_rep_layer
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        left = marker.project_start(words)[rows, bounds[:, :, 0]]
        right = marker.project_end(words)[rows, bounds[:, :, 1]]
        spans = marker.out_project(torch.cat((left, right), dim=-1).relu())
        scores = torch.bmm(spans, prompt.transpose(1, 2)).squeeze(-1).float()
    if getattr(gliner.config, "independent_prices", False):
        scores = torch.cat((torch.zeros_like(scores[:, :1]), scores[:, 1:]), dim=1)
    return scores.masked_fill(~valid, -1e4), gold


@torch.inference_mode()
def gliner_predict(model, windows, device, count, batch_size=48):
    model.eval()
    result = [{NONE: 0.0} for _ in range(count)]
    if not windows:
        return result
    for batch in make_batches(windows, batch_size, max_tokens=6800):
        scores, _ = score_batch(model, batch, device)
        for window, row in zip(batch, (scores - scores[:, :1]).cpu().tolist(), strict=True):
            output = result[window.chat_id]
            for (price, _, _), score in zip(window.options, row):
                output[price] = max(score, output.get(price, -math.inf))
    return result


def infer_gliner(chats, run, device, batch_size):
    cfg = json.loads((run / "result.json").read_text())
    model = load_gliner(run)
    model.config.independent_prices = cfg.get("independent", False)
    windows = encode_gliner(chats, model, cfg["max_length"], cfg["expanded"])
    return gliner_predict(model.to(device), windows, device, len(chats), batch_size)


# %% Ансамбль и выбор второго этапа
def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def combined_scores(raw_scores, weights, sources):
    if len(weights) == 1:
        return raw_scores[next(iter(weights))]
    return mixture(
        [raw_scores[key] for key in weights],
        list(weights.values()),
        [sources[key]["temperature"] for key in weights],
    )


def profile_prices(chats, score_maps, settings):
    prices, margins = best_prices(score_maps)
    if limit := settings.get("period_margin"):
        for index, (chat, price, options) in enumerate(zip(chats, prices, score_maps, strict=True)):
            if price == NONE or not any(character.isdecimal() for character in price):
                continue
            bare = price.removesuffix(".")
            if not bare[-1:].isalpha():
                continue
            dotted = bare + "."
            before_comma = any(dotted + "," in text for seller, text in chat.messages if not seller)
            if not before_comma and re.search(r"\.[а-яёa-z]$", bare, re.IGNORECASE):
                continue
            alternative = dotted if before_comma else bare
            if alternative in options and options[price] - options[alternative] < limit:
                prices[index] = alternative
    return prices, margins


def uncertain_rows(
    chats, score_maps, margins, thresholds, fraction, route_by_vertical=False, span_only=False
):
    confidence = []
    for chat, options, margin in zip(chats, score_maps, margins, strict=True):
        delta = margin - thresholds[chat.vertical]
        distance = np.inf if span_only else abs(delta)
        if delta >= 0 and len(options) > 2:
            scores = sorted((score for price, score in options.items() if price != NONE), reverse=True)
            distance = min(distance, scores[0] - scores[1])
        confidence.append(distance)
    confidence = np.asarray(confidence)
    if route_by_vertical:
        verticals = np.asarray([chat.vertical for chat in chats])
        priority = np.full(len(chats), np.inf)
        for vertical in np.unique(verticals):
            ids = np.flatnonzero(verticals == vertical)
            ordered = ids[np.argsort(confidence[ids], kind="stable")]
            priorities = (np.arange(len(ids)) + 0.5) / len(ids)
            priority[ordered] = np.where(np.isfinite(confidence[ordered]), priorities, np.inf)
    else:
        priority = confidence
    ranked = np.argsort(priority, kind="stable")[: round(len(chats) * fraction)]
    return np.sort(ranked[np.isfinite(priority[ranked])])


def collect_scores(chats, weights, sources, run_dir, device_name, batch_size):
    raw_scores, component_times, encoded_chats = {}, {}, {}
    device = torch.device(device_name)
    for key in weights:
        if key in raw_scores:
            continue
        source = sources[key]
        run = run_dir / source["run"]
        stage = time.perf_counter()
        if source["kind"] == "cat_cls":
            raw_scores[key] = cat_scores(chats, run)
        else:
            metadata = read_json(run / "result.json")
            if source.get("epoch", metadata["best_epoch"]) != metadata["best_epoch"]:
                raise ValueError(f"Другая эпоха модели {run}")
            if source["kind"] == "gliner":
                raw_scores[key] = infer_gliner(chats, run, device, batch_size)
            elif source["kind"] == "cross_encoder":
                model, tokenizer = load_cross(run, device)
                windows = windows_for(chats, tokenizer, metadata["max_length"])
                raw_scores[key] = cross_predict(
                    model,
                    windows,
                    tokenizer,
                    device,
                    len(chats),
                    metadata["max_tokens"],
                    metadata["max_options"],
                )
                del model, windows
            else:
                model, tokenizer = load_encoder(run, device)
                token_file = run / "tokenizer.json"
                token_identity = run
                if token_file.exists():
                    tokenizer_files = [
                        run / name
                        for name in (
                            "tokenizer.json",
                            "tokenizer_config.json",
                            "special_tokens_map.json",
                        )
                    ]
                    token_identity = tuple(
                        hashlib.sha256(path.read_bytes()).digest()
                        for path in tokenizer_files
                        if path.exists()
                    )
                window_key = (token_identity, metadata["max_length"])
                if window_key not in encoded_chats:
                    encoded_chats[window_key] = encode_dialogues(
                        chats, tokenizer, metadata["max_length"]
                    )
                windows = encoded_chats[window_key]
                rank_key, qa_key = f"{source['run']}/rank", f"{source['run']}/qa"
                rank, qa = encoder_predict(
                    model, windows, tokenizer, device, len(chats), batch_size, qa=qa_key in weights
                )
                raw_scores[rank_key] = rank
                if qa is not None:
                    raw_scores[qa_key] = qa
                del model, windows

        component_times[source["run"]] = round(time.perf_counter() - stage, 3)
    return raw_scores, component_times


def score_verticals(chats, settings, sources, run_dir, device_name, batch_size):
    """Один проход модели обслуживает сразу несколько категорий."""
    predictions = np.full(len(chats), NONE, dtype=object)
    timings = {}
    cache = {}
    routes = [
        (branch["profile"], [i for i, chat in enumerate(chats) if chat.vertical in branch["verticals"]])
        for branch in settings["branches"]
    ]
    if sorted(i for _, rows in routes for i in rows) != list(range(len(chats))):
        raise ValueError("Each dialogue must be assigned to exactly one vertical branch.")

    def collect(requests):
        needed = {}
        for profile, rows in requests:
            for name in profile["models"]:
                needed.setdefault(name, set()).update(rows)
        groups = {}
        for name, rows in needed.items():
            missing = tuple(sorted(rows.difference(cache.get(name, {}))))
            if missing:
                groups.setdefault(missing, []).append(name)
        for rows, keys in groups.items():
            scores, times = collect_scores(
                [chats[i] for i in rows], keys, sources, run_dir, device_name, batch_size
            )
            for name, values in scores.items():
                cache.setdefault(name, {}).update(zip(rows, values, strict=True))
            for name, seconds in times.items():
                timings[name] = timings.get(name, 0) + seconds

    def choose(profile, rows):
        subset = [chats[i] for i in rows]
        raw = {key: [cache[key][i] for i in rows] for key in profile["models"]}
        combined = combined_scores(raw, profile.get("span_models", profile["models"]), sources)
        prices, margins = profile_prices(subset, combined, profile)
        if gate := profile.get("presence_gate"):
            anchor = combined_scores(raw, gate["models"], sources)
            fallback, margins = profile_prices(subset, anchor, gate)
            prices = np.where(prices == NONE, fallback, prices)
        predictions[rows] = decisions(subset, prices, margins, profile["thresholds"])
        return subset, combined, margins

    # Сначала запускаю дешёвые модели. На втором этапе объединяю запросы по категориям.
    cascades = [(profile, rows) for profile, rows in routes if profile.get("cascade") and rows]
    final = [(profile, rows) for profile, rows in routes if not profile.get("cascade") and rows]
    primary_requests = [(profile["primary"], rows) for profile, rows in cascades]
    early = {name for profile, _ in primary_requests for name in profile["models"]}
    collect(
        primary_requests
        + [({"models": early.intersection(profile["models"])}, rows) for profile, rows in final]
    )
    routed = 0
    for profile, rows in cascades:
        primary = profile["primary"]
        subset, combined, margins = choose(primary, rows)
        selected = uncertain_rows(
            subset,
            combined,
            margins,
            primary["thresholds"],
            profile["fraction"],
            profile.get("route_by_vertical", False),
            profile.get("span_only", False),
        )
        if len(selected):
            final.append((profile["secondary"], [rows[i] for i in selected]))
            routed += len(selected)
    collect(final)
    for profile, rows in final:
        choose(profile, rows)
    return predictions.tolist(), timings, routed


# %% Контекст суммы и восстановление пропущенных предложений
PRICE = re.compile(
    rf"(?<!\w)(?P<value>{NUMBER}(?:{SPACE}*{SCALE})?(?:{SPACE}*{CURRENCY})?)(?!\w)",
    FLAGS,
)
PLACEHOLDER = re.compile(r"<[A-Z_]+(?:-#\d+)?>")


def rx(pattern):
    return re.compile(pattern, re.I | re.X)


# Вместо всей суммы подставляю @, чтобы проверять левый и правый контекст.
REJECT = {
    "discount": rx(r"""\b(?:скинете|сбросите|скиньте|скидк[ауи]|подвинетесь)\s+(?:ещ[её]\s+)?(?:(?:в|на)\s+)?@
        | @\s+(?:скидк[аиу]|уступите\s+на)\b"""),
    "expense": rx(r"""@\s+(?:на\s+)?(?:ремонт[ау]?|вложени[йя])\b
        | \b(?:ремонт|доставка|доплата|доплатой)\s*(?:обойд[её]тся\s+в|ещ[её]|около|в|[:=-])?\s*@"""),
    "financing": rx(r"""\b(?:(?:\w*банк\w*|ипотек\w*|кредит\w*)\s+(?:мне\s+)?одобр\w+
        |одобрили\s+(?:ипотеку|кредит)|(?:получить|оформить|взять)\s+кредит)
        [\s+,:=–-]*(?:на\s+(?:сумму\s+)?)?@"""),
    "unaffordable": rx(
        r"""@\s+(?:(?:я|мы|нам|мне)\s+)?(?:не\s+(?:осил\w*|потян\w*)|слишком\s+дорого)\b"""
    ),
}
TIME = rx(r"\bс\s+@\s+(?:хотя\s+бы|до\s+\d+|часов)\b")
CLOCK = rx(r"время|вечерн\w*|утренн\w*|забронирован\w*|занято|свободно|часов|по\s+времени")
PAST_SALE = rx(r"\b(?:покупал[аи]?|приобретал[аи]?|купил[аи]?)\s+за\s+\d")
RESALE = rx(r"\b(?:отдам|продам|продаю)\s+за\s+@")
SUFFIX = rx(r"^(?:\s*(?:т[иы]ш|т[иы]с[яи]ч|тыч|тч|тсч|дирхам\w*)|ть)(?!\w)")
CASH = rx(
    r"\b(?:готов[аы]?\s+предложить|могу\s+(?:купить|дать|предложить)|дам|предлагаю|заберу\s+за|куплю\s+за)\s*(?:ещ[её]\s+|за\s+)?$"
)
AFTER = rx(
    r"^[\s,!?]*(?:могу\s+предложить|и\s+по\s+рукам|готов[аы]?\s+(?:забрать|купить)|(?:в\s+деньги\s+)?прошу\s+рассмотреть|и\s+заберу)\b"
)
CAUTION = rx(
    r"\b(?:доплат\w*|скидк\w*|рассроч\w*|доставк\w*|вложен\w*|залог\w*|ремонт\w*|подар\w*|сдам|не\s+дам)\b"
)
BEFORE = rx(r"""\b(?:
    (?:думал[аи]?|рассчитывал[аи]?|рассчитываю|планировал[аи]?|хотел[аи]?)\s+(?:что\s+)?(?:в\s+ра(?:йо?|е)не|около|уложиться\s+в|до)
    |за\s+вс[её]|(?:какие\s+есть|есть\s+ли)\s+варианты\s+(?:на|до)
    |торг\s+(?:есть|возможен)\s+до|(?:мой\s+)?бюджет(?:\s+на\s+услугу)?(?:\s+до)?
    )[\s:=]*$""")
ASK_BUDGET = rx(r"\b(?:как(?:ой|ую)\s+(?:у\s+вас\s+)?(?:сумм\w*|бюджет)|на\s+сколько\s+рассчитываете)\b")
BUDGET_LIMIT = rx(r"^\s*до\s+@(?:[,.?!]|$)")
COUNT = rx(r"^\s+(?:шт\w*|час\w*|дн\w*|минут\w*|недел\w*|месяц\w*|метр\w*|кг)\b")
QUOTE = rx(
    r"\b(?:мне|нам|другие|других|уже|тут)\b.{0,45}\bза\s+@\s+(?:предлагали|предложили|предлагают|готовы|согласны)\b"
)
SERVICE_RATE = rx(r"^\s*@\s+(?:[зх]а|в)\s+(?:сутки|час|день|месяц|смену)\s*\?")
SERVICE_UNIT = rx(
    r"\b(?:один|одна|каждый|каждая|за)\s+\w+\s+@.{0,120}\b(?:интересно|согласны|договоримся|устроит)\b"
)
SERVICE_CONFIRM = rx(r"^\s*@\s+.{1,55}\b(?:верно|правильно)\b.{0,32}\b(?:можно|записаться|хочу)\b")
PRICE_RATE = rx(r"\bза\s+@\s+в\s+месяц\s*\?")
MONTH = rx(r"^\s+в\s+месяц\b")
BARGAIN = rx(r"\bуступите\s+@")
DISCOUNT = rx(r"\bскидк\w*")
SPENT = rx(
    r"\bбюджет\s+@.{0,80}(?:как\s+и\s+не\s+было|уже\s+потратили|израсходован|закончился|закончились)"
)
RETRACTION = rx(r"\b(?:ошибся|ошиблась|не\s*правильно\s+написал[аи]?|опечатка|имел[аи]?\s+в\s+виду)\b")


def occurrences(text, old):
    for match in re.finditer(r"(?<!\d)" + re.escape(old) + r"(?!\d)", text):
        yield text[: match.start()], text[match.end() :]


def reject(chat, marked, buyer, seller):
    if BARGAIN.search(marked) and DISCOUNT.search(buyer):
        return "discount"
    for rule, pattern in REJECT.items():
        if pattern.search(marked):
            return rule
    if chat.vertical == "Services":
        if SPENT.search(marked):
            return "spent"
        if TIME.search(marked) and CLOCK.search(seller):
            return "clock"
        if RESALE.search(marked) and PAST_SALE.search(buyer):
            return "resale"


def propose(chat, old):
    texts = [t for side, t in chat.messages if not side]
    buyer = "\n".join(texts)
    seller = "\n".join(t for side, t in chat.messages if side)
    if old != NONE:
        hits = [(left, right) for t in texts for left, right in occurrences(t, old)]
        decisions = [reject(chat, left + "@" + right, buyer, seller) for left, right in hits]
        if decisions and all(decisions):
            return decisions[0], NONE
        if len(hits) == 1:
            left, right = hits[0]
            suffix = SUFFIX.match(right)
            if old[-1].isdigit() and suffix:
                return "suffix", old + suffix[0]
            if (
                chat.vertical == "Realty"
                and old.isdigit()
                and PRICE_RATE.search(left + "@" + right)
                and MONTH.match(right)
            ):
                return "monthly", old + MONTH.match(right)[0]
    offers = {}
    for i, (side, text) in enumerate(chat.messages):
        if side:
            continue
        # Сохраняю позиции символов, даже если в тексте есть маски телефонов.
        masked = PLACEHOLDER.sub(lambda m: " " * len(m[0]), text)
        for match in PRICE.finditer(masked):
            v = text[match.start() : match.end()].rstrip(".")
            if "<" in v or v == old:
                continue
            left, right = text[: match.start()], text[match.start() + len(v) :]
            marked = left + "@" + right
            if (
                CAUTION.search(left[-35:] + right[:35])
                or COUNT.search(right)
                or reject(chat, marked, buyer, seller)
            ):
                continue
            if CASH.search(left) or (
                AFTER.search(right) and not re.match(r"\s*могу\s+предложить\s+\d", right, re.I)
            ):
                offers[v] = "direct"
            elif BEFORE.search(left) and not re.search(r"какая\s+цена|сколько\s+стоит", left, re.I):
                offers[v] = "budget"
            elif (
                BUDGET_LIMIT.search(marked)
                and i
                and chat.messages[i - 1][0]
                and ASK_BUDGET.search(chat.messages[i - 1][1])
            ):
                offers[v] = "budget_reply"
            elif chat.vertical == "Services":
                if QUOTE.search(marked):
                    offers[v] = "quote"
                elif (
                    SERVICE_RATE.search(marked)
                    or (not v.isdigit() and SERVICE_UNIT.search(marked))
                    or SERVICE_CONFIRM.search(marked)
                ):
                    offers[v] = "service_rate"
    if len(offers) == 1:
        v, reason = next(iter(offers.items()))
        if old == NONE:
            return reason, v
        if reason == "direct" and PRICE.fullmatch(old) and not RETRACTION.search(buyer):
            # Сравниваю близкие суммы по log10(1 + цена). Разница 0,31 соответствует примерно двум разам.
            a, b = [amount_features(x)[0] for x in (old, v)]
            if 0 < b - a < 0.31:
                return "higher", v
    return "keep", old


def apply_rules(chats, predictions):
    result, changes = [], []
    for c, old in zip(chats, predictions, strict=True):
        rule, new = propose(c, old)
        result.append(new)
        if old != new:
            changes.append((c.chat_id, c.vertical, rule, old, new, c.target))
    return result, changes


# %% Сопоставление предложений и уточнение границ
# @ обозначает одно вхождение суммы.
NEGATIVE = {
    "attribute": rx(r"""@\s*(?:запас\s+хода|л\.?\s*с\.?|лошадей|км\b|км/ч|литр\w*|километр\w*|кубов|пробег\w*)\b
        |\b(?:пробег|мощность|объ[её]м\s+двигателя|год\s+выпуска)\s*[:=]?\s*@"""),
    "outside_budget": rx(r"""@\s+(?:уже\s+)?(?:выхо\w*|вылеза\w*|выбива\w*)\s+за\s+(?:рамки\s+)?(?:\w+\s+)?бюджет
        |\bнет\s+у\s+(?:меня|нас)\s+(?:таких\s+|свободных\s+)?@
        | @\s+(?:я\s+)?не\s+(?:заберу|куплю|возьму|готов\w*\s+платить)\b"""),
    "old_listing": rx(
        r"\b(?:стоял[аои]?|был[аои]?)\s+@[\s,]*(?:а\s+)?(?:сейчас|щас|теперь)\s+(?:резко\s+)?\d"
    ),
    "third_party": rx(r"""\b(?:вам|реально|максимум)\s+(?:предложат|дадут)\s+@\s+в\s+лучшем\s+случае
        | @\s+говорят\s+цена\b | \bза\s+@\s+(?:возьмут|возмут|купят)\b.{0,30}продешев"""),
    "barter": rx(r"\bсделк\w*\s+на\s+@.{0,45}\bвы\s+мне\b.{0,90}\bя\s+вам\b"),
    "cost": rx(r"@\s+(?:мне|нам)\b.{0,35}\bобходи[тд]\w*"),
}
EXCHANGE = rx(r"\b(?:обмен\w*|поменя\w*|доплат\w*|трейд[\s-]*ин)\b")
TOPUP = rx(r"@\s+(?:\w+\s+){0,4}доплатить\b|\b(?:доплачу|доплатить|доплата)\s+@")
STRONG_LEFT = rx(r"""\b(?:
    (?:хочется|хотел[аи]?\s+бы|могу|готов[аы]?|мог[лаи]*\s+бы)\s+предложить(?:\s+(?:вам|за\s+не[её]))?
    | бюджет(?:\s+(?:у\s+меня|только|до))?|давайте(?:\s+тогда)?|могу\s+(?:дать|купить)|(?:заберу|куплю|возьму)\s+за
    | (?:можете|сможете)\s+рассмотреть(?:\s+на\s+лето)?
    )[\s,:-]*$""")
STRONG_RIGHT = rx(r"""^[\s,!?]*(?:
    (?:не\s+)?(?:продадите|отдадите|отдашь|рассмотрите|рассматриваете|сдадите)
    |(?:могу|готов[аы]?)\s+(?:предложить|купить|приехать|забрать)
    |(?:я\s+)?(?:заберу|возьму|куплю|наберу|подъеду|приеду|дам)
    |(?:это\s+)?(?:максимум|максимально|край\s+края)
    )\b""")
RISK = rx(r"""\b(?:доплат\w*|обмен\w*|сда[мю]|скидк\w*|доставк\w*|первоначальн\w*|плат[её]ж\w*
    |прода[юм]|стоит|цена\s+была|взял|брал|кредит\w*|вложени\w*|в\s+месяц|рассроч\w*|ремонт\w*|дорог\w*
    |если\s+бы|была\s+бы|сказали|скажете|говорят|потрачу|не\s+могу|не\s+готов|могу\s+только\s+мечтать)\b""")
CLOSED = rx(
    r"^(?:[\s,.!?]*(?:ну|а|за|давай(?:те)?|здравствуйте|добрый\s+день|тогда|вот)\b)*[\s,.!?]*@[\s,.!?]*$"
)
RANGE = rx(r"(\d+[.,]\d{1,2})\s*[-–—]\s*$")
LIMIT = rx(r"^\s*(?:это\s+)?(?:край\s+края|максимально\s+что\s+могу\s+предложить)\b")
WALLET = rx(r"\b(?:сейчас|щас|только|всего|на\s+руках)\s+@(?:\s|$)|@\s+есть\s*$")
SHORT_SCALE = rx(r"^(\d+)\s*(?:[кk]|тыс|тр|т)\b")
BID_NUMBER = rx(r"^([\d.,\s’\x27]+)")
THOUSANDS = rx(r"^(?:[кkт]|тыс|тыщ|тысяч|тыр|тр|т\.р)")
MILLIONS = rx(r"^(?:млн|мил|лям|м\b)")
COMPOUND = rx(r"(?<!\d)\d{1,2}[\s.,]*м(?:лн|ил)?[\s.]+\d{3}\s*(?:тр|тыс|т)(?!\w)")
SUM = rx(r"\b(?:максимум|бюджет|всего\s+есть)\s+(\d+(?:[.,]\d+)?\s*\+\s*\d{4,})(?!\w)")
PRODUCT = rx(
    r"\b(?:тойот\w*|та[йе]от\w*|тает\w*|прадо|крузак|пежо|айфон|iphone|rtx|gtx|rx|бмв|ваз|bmw|ауди)\s+@\s*[.?!]*$"
)
MISUNDERSTOOD = rx(r"\bне\s+(?:понял[аи]?\s+(?:ваш\s+)?вопрос|дела(?:ю|ем)\s+таки\w*)")
HYPOTHETICAL = rx(r"\b(?:вы\s+скажете|если\s+бы|представьте|допустим|я\s+такой|сказали\s+бы)\b")
WORD_BUDGET = rx(rf"""\b(?:на\s+руках|бюджет|могу\s+предложить|готов\s+заплатить)
    \s+(?:только\s+|всего\s+)?(?P<value>(?P<number>{WORD_NUMBER})\s+тысяч(?:и|а|у)?(?:\s+рублей)?)\b""")
WORD_VALUES = {
    word: i
    for i, word in enumerate(
        "ноль один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать "
        "четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать".split()
    )
}
WORD_VALUES.update({"две": 2, "одна": 1, "одну": 1})
WORD_VALUES.update(
    {
        word: i * 10
        for i, word in enumerate(
            "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто".split(),
            2,
        )
    }
)
WORD_VALUES.update(
    {
        word: i * 100
        for i, word in enumerate(
            "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот".split(),
            1,
        )
    }
)


def word_total(number):
    numbers = [WORD_VALUES.get(word) for word in number.lower().split()]
    # В расшифровках голосовых могут идти подряд два альтернативных числа.
    if not all(numbers) or any(
        (a >= 100 and b >= 100) or (a < 100 and (a < 20 or b >= 10))
        for a, b in zip(numbers, numbers[1:])
    ):
        return None
    return sum(numbers) * 1000


@dataclass(frozen=True)
class Bid:
    value: str
    left: str
    right: str
    turn: int

    @property
    def marked(self):
        return self.left + "@" + self.right


def extract_bids(chat):
    for i, (side, text) in enumerate(chat.messages):
        if side:
            continue
        masked = PLACEHOLDER.sub(lambda m: "#" * len(m[0]), text)
        for match in PRICE.finditer(masked):
            value = match[0].rstrip(".")
            yield Bid(value, text[: match.start()], text[match.start() + len(value) :], i)


def value_of(value):
    """Привожу цены к одной шкале только для сравнения."""
    m = BID_NUMBER.match(value)
    if not m:
        return None
    num = re.sub(r"[\s'’]", "", m[1]).replace(",", ".")
    unit = value[m.end() :].strip()
    if not num or len(num) > 20:
        return None
    if re.fullmatch(r"\d{1,4}(?:\.\d{3})+", num) and not MILLIONS.match(unit):
        num = num.replace(".", "")
    if not re.fullmatch(r"\d+(?:\.\d+)?", num):
        return None
    scale = 1000000 if MILLIONS.match(unit) else 1000 if THOUSANDS.match(unit) else 1
    return Decimal(num) * scale


def compare(old, new, vertical):
    """При повторном торге покупатель иногда опускает тысячи."""
    a, b = value_of(old), value_of(new)
    if not a or not b:
        return None
    if b < a / 500 and a >= 10000 and new.isdigit() and b >= 10:
        b *= 1000
    elif a < b / 500 and b >= 10000 and old.isdigit() and a >= 10:
        a *= 1000
    if vertical in ("Transport", "Realty") and a < 20 and b > 500000:
        a *= 1000000
    if vertical in ("Transport", "Realty") and b < 20 and a > 500000:
        b *= 1000000
    return b / a


def invalid(bid, context):
    for name, pattern in NEGATIVE.items():
        if pattern.search(bid.marked):
            return name
    if TOPUP.search(bid.marked) and EXCHANGE.search(context):
        return "topup"


FIRM = rx(r"""(?:\bна\s+руках\s+(?:только\s+)?@|\bбюджет\s+(?:остался\s+)?только\s+@
        | @\s+(?:готов[аы]?\s+(?:купить|забрать)|заберу\b))""")
QUESTION = rx(r"^[\s,]*(?:отдадите|продадите|рассмотрите|уступите)\b")
BUYER_FUNDS = rx(
    r"\b(?:у\s+(?:меня|нас)\s+(?:только|тока|всего)|на\s+руках\s+(?:только|всего)|бюджет\s+до)\s+@(?:[.,!?]|$)"
)


def refine(chat, old):
    buyer = "\n".join(t for side, t in chat.messages if not side)
    seller = "\n".join(t for side, t in chat.messages if side)
    if old != NONE:
        for side, text in chat.messages:
            if side or old not in text:
                continue
            for match in COMPOUND.finditer(text):
                if match[0] != old and match[0].endswith(old) and len(old) >= 3:
                    return "compound", match[0]
            if chat.vertical == "Realty":
                for match in SUM.finditer(text):
                    if match[1].endswith(old) and len(old) >= 4:
                        return "combined_budget", match[1]
        if not old[0].isdigit() and any(
            NEGATIVE["barter"].search(t.replace(old, "@"))
            for side, t in chat.messages
            if not side and old in t
        ):
            return "barter", NONE
    bids = list(extract_bids(chat))
    hits = [b for b in bids if b.value == old]
    if hits and all(PRODUCT.search(b.marked) for b in hits) and MISUNDERSTOOD.search(seller):
        return "product_model", NONE
    context = buyer + "\n" + seller
    reasons = [invalid(b, context) for b in hits]
    if reasons and all(reasons) and "outside_budget" not in reasons:
        # Если модель выбрала технический параметр, проверяю, указан ли бюджет отдельно.
        budgets = {
            b.value
            for b in bids
            if b.value != old
            and BUYER_FUNDS.search(b.marked)
            and not invalid(b, context)
            and not RISK.search(b.marked)
        }
        if len(budgets) == 1:
            return "recover_budget", budgets.pop()
        return reasons[0], NONE
    if old != NONE and not hits:
        return "keep", old
    if RETRACTION.search(buyer):
        return "keep", old
    choices = []
    for side, text in chat.messages:
        if side or RISK.search(text):
            continue
        for m in WORD_BUDGET.finditer(text):
            total = word_total(m["number"])
            if not total:
                continue
            ratio = compare(old, str(total), chat.vertical)
            if old == NONE or (ratio and 1 < ratio <= Decimal("1.55")):
                choices.append(("word_budget", m["value"]))
    for b in bids:
        if b.value == old or invalid(b, context) or COUNT.search(b.right):
            continue
        if (
            RISK.search(b.left[-28:] + " " + b.right[:24])
            or HYPOTHETICAL.search(b.left[-60:])
            or reject(chat, b.marked, buyer, seller)
        ):
            continue
        if old == NONE:
            if LIMIT.match(b.right):
                choices.append(("explicit_limit", b.value))
            continue
        if (
            SHORT_SCALE.fullmatch(b.value)
            and SHORT_SCALE.fullmatch(b.value)[1] == old
            and WALLET.search(b.marked)
        ):
            choices.append(("explicit_scale", b.value))
            continue
        if re.match(r"\s*[-–—]\s*\d", b.right):
            continue
        lower = RANGE.search(b.left)
        if lower and re.fullmatch(r"\d+[.,]\d{3}", b.value) and re.match(r"\s*край\b", b.right, re.I):
            low, high = [Decimal(x.replace(",", ".")) for x in (lower[1], b.value)]
            current = value_of(old)
            if current and current < low <= high < current * Decimal("1.5") and low < 20:
                choices.append(("range_upper", b.value))
            continue
        strong = STRONG_LEFT.search(b.left) or STRONG_RIGHT.search(b.right)
        if not strong and not CLOSED.fullmatch(b.marked):
            continue
        ratio = compare(old, b.value, chat.vertical)
        if ratio is None:
            continue
        if reasons and all(reasons) and strong and Decimal("0.55") <= ratio < 1:
            choices.append(("declined", b.value))
        if 1 < ratio <= Decimal("1.55"):
            # После вопроса о цене покупатель может уточнить, сколько у него на руках.
            # В таком случае сохраняю более позднюю сумму.
            if QUESTION.match(b.right) and any(
                hit.turn > b.turn and FIRM.search(hit.marked) for hit in hits
            ):
                continue
            if strong and not re.match(r"\s*,?\s*могу\s+предложить\s+\d", b.right, re.I):
                choices.append(("higher_bid", b.value))
            elif (
                any(CLOSED.fullmatch(hit.marked) for hit in hits)
                and chat.vertical != "Services"
                and (sum(x.value == b.value for x in bids) > 1 or re.search(r"\bза\s*$", b.left, re.I))
            ):
                choices.append(("short_bid", b.value))
    if len(set(v for _, v in choices)) == 1:
        return choices[0]
    if reasons and all(reasons):
        return reasons[0], NONE
    return "keep", old


def apply_offer_rules(chats, baseline):
    result, changes = [], []
    for c, old in zip(chats, baseline, strict=True):
        rule, new = refine(c, old)
        result.append(new)
        if old != new:
            changes.append((c.chat_id, c.vertical, rule, old, new, c.target))
    return result, changes


# %% Запуск, проверка и сохранение
def write_predictions(chats, predictions, output):
    if len({chat.chat_id for chat in chats}) != len(chats):
        raise ValueError("The input contains duplicate chat_id values.")
    for chat, price in zip(chats, predictions, strict=True):
        if not price or (
            price != NONE and not any(price in text for seller, text in chat.messages if not seller)
        ):
            raise ValueError(f"Invalid prediction for {chat.chat_id!r}")
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("chat_id", "target_price"))
        writer.writerows((chat.chat_id, price) for chat, price in zip(chats, predictions, strict=True))


# Хеши нужны только для проверки после записи. Сами цены вычисляются из payload.
EXPECTED = {
    "65e360217585efa520e1ac7959b6d2a3fab107ea40c38950f76c11f5089b3d4c": "0e5eff60ee33d1ba96694a090df6345dbbc4a9a475d4a04ac2b0793de04a9772",
    "19d424038a373db9539ddcbbd61371c309a034bc66d46dbd2610403ff60823e6": "d0927ae1c0920fd5ac98750eacd9242fa63527c0a0e79ba3bcbe6a8a68377d3b",
}


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(input_path, output, weights=Path("weights"), device="auto", verify=False):
    """На val сначала получаю предсказания без target, потом отдельно считаю метрику."""
    input_path, output, weights = map(Path, (input_path, output, weights))
    if output.resolve() == input_path.resolve() or output.resolve().is_relative_to(weights.resolve()):
        raise ValueError("Для результата нужен отдельный файл вне каталога моделей.")
    expected = EXPECTED.get(checksum(input_path))
    if verify and not expected:
        raise ValueError("Для строгой проверки нужен исходный test.csv или val.csv без изменений.")
    if not (weights / "ensemble.json").is_file():
        raise FileNotFoundError(f"Не найден набор весов {weights}. См. README.md.")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    start = time.perf_counter()
    config = read_json(weights / "ensemble.json")
    labeled = read_split(input_path)
    chats = [replace(c, target=None) for c in labeled]
    if not chats or len({c.chat_id for c in chats}) != len(chats):
        raise ValueError("Ожидается непустой val или test с уникальными идентификаторами.")
    raw, _, routed = score_verticals(chats, config, config["sources"], weights, device, 48)
    first, _ = apply_rules(chats, raw)
    final, _ = apply_offer_rules(chats, first)
    print(f"{len(chats)} диалогов, второй этап для {routed}, цен {sum(p != NONE for p in final)}")
    if labeled[0].target is not None:
        for name, pred in (("Ансамбль", raw), ("Правила v1", first), ("Правила v2", final)):
            print(name, " ".join(f"{k}={v:.6f}" for k, v in f1(labeled, pred).items()))
    output.parent.mkdir(parents=True, exist_ok=True)
    import tempfile

    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        write_predictions(chats, final, temp)
        with temp.open(encoding="utf-8", newline="") as stream:
            rows = csv.reader(stream)
            if next(rows) != ["chat_id", "target_price"] or list(rows) != [
                [c.chat_id, p] for c, p in zip(chats, final, strict=True)
            ]:
                raise ValueError("Ошибка при повторном чтении результата.")
        digest = checksum(temp)
        print(f"SHA-256 {digest}")
        if expected and expected != digest:
            if verify:
                raise ValueError("Результат отличается от контрольного. Старый файл сохранён.")
            print("Внимание, результат отличается от контрольного.")
        elif expected:
            print("Контрольная сумма совпала.")
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    print(f"{output} записан за {time.perf_counter() - start:.1f} с.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument(
        "--verify", action="store_true", help="Требовать побайтное совпадение с зафиксированной версией"
    )
    args = parser.parse_args()
    run(args.input, args.output, args.weights, args.device, args.verify)


if __name__ == "__main__":
    main()

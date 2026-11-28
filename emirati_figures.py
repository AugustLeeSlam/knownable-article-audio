"""Arabic speech forms and numeric checks for property prices, areas and dates."""
import re
import unicodedata
from decimal import Decimal

from num2words import num2words
from pyarabic import araby, number

NUMBER = re.compile(r"(?:\d{1,3}(?:[,٬]\d{3})+|\d+)(?:[.٫]\d+)?")
OPERATORS = {"=": "يساوي", "+": "زائد", "×": "في", "÷": "على", "−": "ناقص"}
PERCENT = re.compile(r"[%٪]")
DIALECT = {
    "ميتين": "مئتين", "ميتان": "مئتان", "ميه": "مئة", "مية": "مئة",
    "الفين": "ألفين", "اتنين": "اثنين", "اثنين": "اثنين", "تلاتة": "ثلاثة",
    "خمستعش": "خمسة عشر", "اربعميه": "أربعمائة", "اربعمية": "أربعمائة",
}


def western(text):
    return "".join(str(unicodedata.digit(c)) if c.isdecimal() else c for c in text).replace("٫", ".").replace("٬", ",")


def values(text):
    return [Decimal(western(m[0]).replace(",", "")) for m in NUMBER.finditer(text)]


def cardinal(text):
    text = western(text).replace(",", "")
    whole, dot, fraction = text.partition(".")
    if len(whole) > 1 and whole[0] == "0" and not dot:
        return " ".join(num2words(int(c), lang="ar") for c in whole)
    words = num2words(int(whole), lang="ar").replace(" و ", " و")
    if dot:
        words += " فاصلة " + " ".join(num2words(int(c), lang="ar") for c in fraction)
    return words


def pronounce(token):
    if token in OPERATORS:
        return OPERATORS[token]
    if not NUMBER.search(token):
        return token
    speech = NUMBER.sub(lambda m: " " + cardinal(m[0]) + " ", token)
    speech = PERCENT.sub(" في المئة ", speech)
    speech = speech.replace("/", " على ").replace("−", "سالب ")
    if re.search(r"\d:\d", token):
        speech = speech.replace(":", " و")
    if token.startswith("-"):
        speech = "سالب " + speech.lstrip("-")
    return " ".join(speech.split())


def heard_values(text):
    # Whisper can return Arabic words or either numeral alphabet. Keep numeric
    # and alphabetic runs apart so a spoken date cannot match part of a price.
    text = western(araby.strip_tashkeel(text))
    text = re.sub(r"[\u0621-\u064a]+", lambda m: DIALECT.get(m[0], m[0]), text)
    result = []
    last = 0
    def spelled(fragment):
        for phrase in number.extract_number_phrases(fragment):
            result.append(Decimal(number.text2number(phrase)))
    for m in NUMBER.finditer(text):
        spelled(text[last:m.start()])
        result.extend(values(m[0]))
        last = m.end()
    spelled(text[last:])
    return result


def verified_amount(display, speech, recognized):
    expected = values(display)
    heard = heard_values(recognized)
    if heard == expected:
        return True
    def compact(text):
        return re.sub(r"[^\w]", "", araby.normalize_hamza(araby.strip_tashkeel(western(text))))
    # A zero-padded identifier or a decimal may be spoken digit by digit.
    return bool(expected) and compact(speech) == compact(recognized)

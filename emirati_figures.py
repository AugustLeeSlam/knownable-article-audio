"""Arabic speech forms and numeric checks for property prices, areas and dates."""
import re
import unicodedata
from decimal import Decimal

from num2words import num2words
from pyarabic import araby, number

NUMBER = re.compile(r"(?:\d{1,3}(?:[,٬]\d{3})+|\d+)(?:[.٫]\d+)?")
OPERATORS = {"=": "يساوي", "+": "زائد", "×": "في", "÷": "على", "−": "ناقص"}
PERCENT = re.compile(r"[%٪]")
CLOCK = re.compile(r"(?<!\d)(1[0-2]|[1-9]):(15|30)(?!\d)")
CLOCK_HOURS = ("", "الواحدة", "الثانية", "الثالثة", "الرابعة", "الخامسة", "السادسة",
               "السابعة", "الثامنة", "التاسعة", "العاشرة", "الحادية عشرة", "الثانية عشرة")
DUAL_AMOUNTS = {200: "مئتين", 2000: "ألفين", 2000000: "مليونين", 2000000000: "مليارين"}
DIALECT = {
    "ميتين": "مئتين", "ميتان": "مئتان", "ميه": "مئة", "مية": "مئة",
    "الفين": "ألفين", "اتنين": "اثنين", "اثنين": "اثنين", "تلاتة": "ثلاثة",
    "خمستعش": "خمسة عشر", "اربعميه": "أربعمائة", "اربعمية": "أربعمائة",
    "مائتان": "مئتان", "مائتين": "مئتين", "ثنان": "اثنان", "ثنين": "اثنين",
    "مئتا": "مئتان", "مئتي": "مئتين", "مائتا": "مئتان", "مائتي": "مئتين",
    "ألاف": "آلاف", "الاف": "آلاف", "الف": "ألف", "الفان": "ألفان",
    "اربع": "أربع", "اربعة": "أربعة", "اربعين": "أربعين", "اربعون": "أربعون",
}
HUNDREDS = {"ثلاث": "ثلاثمائة", "أربع": "أربعمائة", "اربع": "أربعمائة", "خمس": "خمسمائة",
            "ست": "ستمائة", "سبع": "سبعمائة", "ثمان": "ثمانمائة", "تسع": "تسعمائة"}
DIALECT.update({stem+suffix:formal for stem, formal in HUNDREDS.items() for suffix in ("مية", "ميه", "مئة")})

GULF_FORMS = {
    "مئتان": "ميتين", "مئتين": "ميتين", "مائتان": "ميتين", "مائتين": "ميتين",
    "مئتا": "ميتين", "مئتي": "ميتين", "مائتا": "ميتين", "مائتي": "ميتين",
    "ألفان": "ألفين", "اثنان": "اثنين", "اثنتان": "اثنتين",
    "عشرون": "عشرين", "ثلاثون": "ثلاثين", "أربعون": "أربعين", "خمسون": "خمسين",
    "ستون": "ستين", "سبعون": "سبعين", "ثمانون": "ثمانين", "تسعون": "تسعين",
}


def conversational_figure(speech, display=""):
    for match in NUMBER.finditer(display):
        numeric = western(match[0]).replace(",", "")
        whole, dot, fraction = numeric.partition(".")
        if dot and 1 < len(fraction) <= 3 and not fraction.startswith("0") and not fraction.endswith("0"):
            spoken = cardinal(whole) + " فاصلة " + cardinal(fraction)
            speech = speech.replace(cardinal(numeric), spoken, 1)
    speech = speech.replace("في المئة", "بالمية")
    speech = re.sub(r"(?<!\w)(ألف|مليون|مليار)(?:اً|ًا)(?!\w)",r"\1",speech)
    def inflect(match):
        conjunction, term = match.groups()
        return conjunction + GULF_FORMS.get(term, term.replace("مائة", "مية"))
    return re.sub(r"(?<!\w)(و?)([\u0621-\u064a]+)(?!\w)", inflect, speech)


def western(text):
    return "".join(str(unicodedata.digit(c)) if c.isdecimal() else c for c in text).replace("٫", ".").replace("٬", ",")


def values(text):
    return [Decimal(western(m[0]).replace(",", "")) for m in NUMBER.finditer(text)]

def scale_groups(display):
    """Return the nonzero denomination groups of a single printed whole amount."""
    numeric = western(display.strip("()[]«»،؛:!؟."))
    if not NUMBER.fullmatch(numeric) or "." in numeric:
        return []
    value = int(numeric.replace(",",""))
    groups = []
    factor = 1
    while value:
        value, part = divmod(value,1000)
        if part:
            groups.append(part*factor)
        factor *= 1000
    return list(reversed(groups))


def cardinal(text):
    text = western(text).replace(",", "")
    whole, dot, fraction = text.partition(".")
    if len(whole) > 1 and whole[0] == "0" and not dot:
        return " ".join(num2words(int(c), lang="ar") for c in whole)
    words = DUAL_AMOUNTS.get(int(whole)) or num2words(int(whole), lang="ar").replace(" و ", " و")
    words = re.sub(r"(?<!\w)(و?(?:ثلاثة|أربعة|خمسة|ستة|سبعة|ثمانية|تسعة|عشرة)) ألف(?!\w)",
                   r"\1 آلاف", words)
    if dot:
        words += " فاصلة " + " ".join(num2words(int(c), lang="ar") for c in fraction)
    return words


def pronounce(token):
    if token in OPERATORS:
        return OPERATORS[token]
    if not NUMBER.search(token):
        return token
    clock = CLOCK.search(western(token))
    if clock:
        hour, minute = map(int, clock.groups())
        return CLOCK.sub(CLOCK_HOURS[hour] + (" والربع" if minute == 15 else " والنصف"), western(token))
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
    # Recognizers sometimes join a dual price to its currency and split the
    # currency itself. Keep every letter of both words when restoring the boundary.
    text = re.sub(r"(?<!\w)([أا]لفين|مليونين|مليارين|مئتين)(?:\s*)د\s*ر\s*ه\s*م(?!\w)",
                  r"\1 درهم", text)
    def variant(m):
        word = m[0]
        if word.startswith("و") and word[1:] in DIALECT:
            return "و" + DIALECT[word[1:]]
        return DIALECT.get(word, word)
    text = re.sub(r"[\u0621-\u064a]+", variant, text)
    def counted_scale(m):
        prior = text[:m.start()].rstrip().rsplit(maxsplit=1)
        if prior and (NUMBER.fullmatch(prior[-1]) or number.extract_number_phrases(prior[-1])):
            return m[1]
        return m[0]
    # Only an explicit preceding count disambiguates the accusative singular
    # from the dual construct when recognition omits the written vowels.
    text = re.sub(r"(?<!\w)(مليار|مليون|ألف)ا(?!\w)", counted_scale, text)
    text = re.sub(r"(?<!\w)(و?)(ثلاث|أربع|اربع|خمس|ست|سبع|ثمان|تسع)(?:ة|ية)?\s+(?:مئة|مائة)(?!\w)",
                  lambda m: m[1] + HUNDREDS[m[2]], text)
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
    plain = araby.strip_tashkeel(recognized)
    if re.search(r"\d[,٬]\d{3}",display):
        plain = re.sub(r"(?<=\d)\s+([,٬])(?=\d{3}(?!\d))",r"\1",plain)
    clock = CLOCK.search(western(display))
    if clock:
        hour, minute = map(int, clock.groups())
        phrase = western(plain)
        written = re.search(r"(?<!\d)(\d{1,2})\s*:\s*(\d{2})(?!\d)", phrase)
        if written:
            return tuple(map(int,written.groups())) == (hour,minute)
        # Require the hour and its spoken quarter or half. An integer such as
        # thirty-six cannot confirm six thirty.
        aliases = {1: ("واحدة","وحدة","واحد"), 6: ("ست","ستة"), 8: ("ثمان","ثمانية","تمانية")}
        hours = [CLOCK_HOURS[hour], str(hour), *aliases.get(hour,())]
        fraction = r"(?:ال)?ربع" if minute == 15 else r"(?:ال)?نص(?:ف)?"
        start = r"(?<!\w)(?:ال)?(?:"+"|".join(map(re.escape,hours))+r")\s+و\s*"
        minutes = r"(?:15|خمس(?:ة)?\s+عشر(?:ة)?)" if minute == 15 else r"(?:30|ثلاث(?:ين|ون))"
        return bool(re.search(start+r"(?:"+fraction+"|"+minutes+r"\s+دقيق(?:ة|ه))(?!\w)",phrase))
    if any(mark in display for mark in (".", "٫")):
        plain = re.sub(r"(?<=\d)\s+([.٫])(?=\d)", r"\1", plain)
    if PERCENT.search(display) and not re.search(r"[%٪]|(?:بالم|في\s*الم)(?:ئة|ائة|ية|يه)", plain):
        return False
    if re.search(r"[-−]\s*\d", display) and not re.search(r"[-−]|سالب|ناقص", plain):
        return False
    heard = heard_values(plain)
    if len(expected) == 1 and expected[0] in DUAL_AMOUNTS and re.search(
        r"(?<!\w)(?:ألفا|الفا|مليونا|مليارا)(?!\w)", plain
    ):
        # An unvowelled accusative singular can have the same spelling as a
        # dual construct. Require an independently recognizable dual or count.
        return False
    if heard == expected:
        return True
    if re.search(r"(?:ألف|آلاف|مليون|ملايين|مليار|مليارات)", plain):
        expanded = NUMBER.sub(lambda m: cardinal(m[0]), plain)
        if heard_values(expanded) == expected:
            return True
    decimal = re.split(r"\s+فاصل[ةه]?\s+", plain, maxsplit=1)
    if len(decimal) == 2 and len(expected) == 1:
        whole, digits = decimal
        parts = heard_values(whole)
        whole_number = int(parts[0]) if len(parts) == 1 and parts[0] == int(parts[0]) else None
        digits = re.split(r"[٪%]|\s+(?:في\s+الم|بالم)", digits)[0].strip()
        units = []
        for word in digits.split():
            part = heard_values(word)
            if len(part) != 1 or not 0 <= part[0] <= 9 or part[0] != int(part[0]):
                break
            units.append(str(int(part[0])))
        else:
            if whole_number is not None and units and Decimal(f"{whole_number}.{''.join(units)}") == expected[0]:
                return True
        fraction = heard_values(digits)
        if whole_number is not None and len(fraction) == 1 and fraction[0] >= 0 and fraction[0] == int(fraction[0]) and not digits.startswith(("صفر", "0", "٠")):
            if Decimal(f"{whole_number}.{int(fraction[0])}") == expected[0]:
                return True
    def compact(text):
        return re.sub(r"[^\w]", "", araby.normalize_hamza(araby.strip_tashkeel(western(text))))
    # A zero-padded identifier or a decimal may be spoken digit by digit.
    return bool(expected) and compact(speech) == compact(recognized)

import re
import unicodedata

from num2words import num2words

_NUMBER_RE = re.compile(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?")
_ORDINAL_RE = re.compile(r"(\d+)\s*([ºª°])")
_PERCENT_RE = re.compile(r"(\d)\s*%")
_MONEY_RE = re.compile(r"r\$\s*([\d.,]+)")
_PUNCT_RE = re.compile(r"[^\w\s]|_")
_SPACES_RE = re.compile(r"\s+")

_SPELLING_VARIANTS = {"nũ": "não"}  # grafia do C-ORAL Brasil (MG)


def _ordinal_to_words(match: re.Match) -> str:
    words = num2words(int(match.group(1)), lang="pt_BR", to="ordinal")
    if match.group(2) == "ª":
        words = " ".join(w[:-1] + "a" if w.endswith("o") else w for w in words.split())
    return words


def _number_to_words(match: re.Match) -> str:
    inteiro, _, decimal = match.group(0).replace(".", "").partition(",")
    words = num2words(int(inteiro), lang="pt_BR")
    if decimal and int(decimal) != 0:
        words += " vírgula " + num2words(int(decimal), lang="pt_BR")
    return words


def numbers_to_words(text: str) -> str:
    text = _MONEY_RE.sub(r"\1 reais", text)
    text = _PERCENT_RE.sub(r"\1 por cento", text)
    text = _ORDINAL_RE.sub(_ordinal_to_words, text)
    text = _NUMBER_RE.sub(_number_to_words, text)
    return text


def normalize(text: str) -> str:
    if text is None:
        return ""
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = numbers_to_words(text)
    text = _PUNCT_RE.sub(" ", text)
    text = _SPACES_RE.sub(" ", text).strip()
    return " ".join(_SPELLING_VARIANTS.get(word, word) for word in text.split())

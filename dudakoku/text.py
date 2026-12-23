"""Text normalisation, tokenizers and error rates.

The models write upper-case words without punctuation. Turkish keeps dotted
and dotless i apart and spells numbers out, because that is what lips say.
"""
import re
import unicodedata
from pathlib import Path

import sentencepiece

from .model import BLANK

# ------------------------------------------------------------ normalisation

TR_LETTERS = "ABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZQWX"
_ONES = ["", "BİR", "İKİ", "ÜÇ", "DÖRT", "BEŞ", "ALTI", "YEDİ", "SEKİZ", "DOKUZ"]
_TENS = ["", "ON", "YİRMİ", "OTUZ", "KIRK", "ELLİ", "ALTMIŞ", "YETMİŞ", "SEKSEN", "DOKSAN"]
_POWERS = ["", "BİN", "MİLYON", "MİLYAR", "TRİLYON"]
_ORDINAL = {"İ": "İNCİ", "I": "INCI", "U": "UNCU", "Ü": "ÜNCÜ",
            "A": "INCI", "E": "İNCİ", "O": "UNCU", "Ö": "ÜNCÜ"}


def number_tr(n):
    """1921 -> BİN DOKUZ YÜZ YİRMİ BİR"""
    if n == 0:
        return "SIFIR"
    words, power = [], 0
    while n:
        n, group = divmod(n, 1000)
        if group:
            hundreds, rest = divmod(group, 100)
            part = []
            if hundreds:
                part += ([] if hundreds == 1 else [_ONES[hundreds]]) + ["YÜZ"]
            part += [w for w in (_TENS[rest // 10], _ONES[rest % 10]) if w]
            if power == 1 and group == 1:
                part = []  # BİN, not BİR BİN
            if power:
                part.append(_POWERS[power])
            words = part + words
        power += 1
    return " ".join(words)


def ordinal_tr(n):
    """3 -> ÜÇÜNCÜ, 4 -> DÖRDÜNCÜ"""
    word = number_tr(n)
    if word.endswith("DÖRT"):
        return word[:-1] + "DÜNCÜ"
    vowel = next(c for c in reversed(word) if c in _ORDINAL)
    suffix = _ORDINAL[vowel]
    return word + (suffix[1:] if word[-1] in _ORDINAL else suffix)


def upper_tr(text):
    return text.replace("i", "İ").replace("ı", "I").upper()


def normalize_tr(text):
    text = unicodedata.normalize("NFC", text)
    # Â, Î, Û are pronounced and seen like A, İ, U
    text = text.translate(str.maketrans("âîûÂÎÛ", "aiuAİU"))
    text = re.sub(r"\s*['’‘`´]\s*", "'", text)            # "Bahçeli 'nin" -> "Bahçeli'nin"
    text = re.sub(r"%\s*(\d)", r" yüzde \1", text)
    text = re.sub(r"(?<=\d)\.(?=\d{3}(\D|$))", "", text)   # 1.250.000 -> 1250000
    text = re.sub(r"(\d+)\.(?=\s+[a-zçğıöşü])", lambda m: " " + ordinal_tr(int(m[1])) + " ", text)
    text = re.sub(r"(\d+)[,.](\d+)", r"\1 virgül \2", text)
    text = re.sub(r"\d{1,15}", lambda m: " " + number_tr(int(m[0])) + "\0", text)
    text = re.sub("\0'?(?=[A-Za-zÇĞİÖŞÜçğıöşü])", "", text).replace("\0", " ")  # 5'inci -> BEŞİNCİ
    text = upper_tr(text).replace("'", "")
    text = "".join(c if c in TR_LETTERS else " " for c in text)
    return " ".join(text.split())


def normalize_en(text):
    text = unicodedata.normalize("NFC", text).replace("’", "'").upper()
    text = re.sub(r"[^A-Z0-9' ]", " ", text)
    return " ".join(text.split())


NORMALIZE = {"tr": normalize_tr, "en": normalize_en}


# --------------------------------------------------------------- tokenizers


class Tokenizer:
    """SentencePiece units with a CTC blank at 0 and a start/end symbol last.

    `units` lists the tokens in order. The English files come from Auto-AVSR,
    the Turkish ones from scripts/train_tokenizer.py.
    """

    def __init__(self, model_path, units_path):
        self.sp = sentencepiece.SentencePieceProcessor(model_file=str(model_path))
        lines = Path(units_path).read_text(encoding="utf-8").splitlines()
        self.pieces = ["<blank>"] + [line.split()[0] for line in lines if line.strip()] + ["<eos>"]
        self.ids = {piece: i for i, piece in enumerate(self.pieces)}
        self.unk = self.ids["<unk>"]

    def __len__(self):
        return len(self.pieces)

    def encode(self, text):
        return [self.ids.get(piece, self.unk) for piece in self.sp.encode(text, out_type=str)]

    def decode(self, ids):
        special = (BLANK, len(self.pieces) - 1)
        text = "".join(self.pieces[i] for i in ids if i not in special)
        return " ".join(text.replace("<unk>", " ").replace("\u2581", " ").split())


# -------------------------------------------------------------- error rates


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]


def error_rates(references, hypotheses):
    """Word and character error rate over a whole set."""
    we = wn = ce = cn = 0
    for ref, hyp in zip(references, hypotheses, strict=True):
        we += edit_distance(ref.split(), hyp.split())
        wn += len(ref.split())
        ce += edit_distance(ref, hyp)
        cn += len(ref)
    return {"wer": we / max(wn, 1), "cer": ce / max(cn, 1), "words": wn}

import pytest

from dudakoku.text import edit_distance, error_rates, normalize_en, normalize_tr, number_tr, ordinal_tr


@pytest.mark.parametrize("n, words", [
    (0, "SIFIR"), (7, "YEDİ"), (10, "ON"), (45, "KIRK BEŞ"), (100, "YÜZ"), (1000, "BİN"),
    (1921, "BİN DOKUZ YÜZ YİRMİ BİR"), (2024, "İKİ BİN YİRMİ DÖRT"),
    (1_001_000, "BİR MİLYON BİN"), (250_000, "İKİ YÜZ ELLİ BİN"),
])
def test_number(n, words):
    assert number_tr(n) == words


@pytest.mark.parametrize("n, word", [
    (1, "BİRİNCİ"), (2, "İKİNCİ"), (3, "ÜÇÜNCÜ"), (4, "DÖRDÜNCÜ"), (6, "ALTINCI"),
    (9, "DOKUZUNCU"), (10, "ONUNCU"), (28, "YİRMİ SEKİZİNCİ"), (40, "KIRKINCI"),
])
def test_ordinal(n, word):
    assert ordinal_tr(n) == word


@pytest.mark.parametrize("raw, want", [
    ("Işık iyi, değil mi?", "IŞIK İYİ DEĞİL Mİ"),
    ("Bahçeli 'nin talimatları", "BAHÇELİNİN TALİMATLARI"),
    ("aynı dönemine göre %33 artış var.", "AYNI DÖNEMİNE GÖRE YÜZDE OTUZ ÜÇ ARTIŞ VAR"),
    ("1.250 lira", "BİN İKİ YÜZ ELLİ LİRA"),
    ("3,5 puan", "ÜÇ VİRGÜL BEŞ PUAN"),
    ("5'inci madde", "BEŞİNCİ MADDE"),
    ("28. madde", "YİRMİ SEKİZİNCİ MADDE"),
    ("Yıl 2024.", "YIL İKİ BİN YİRMİ DÖRT"),
    ("hâlâ kârlı, İnkârın", "HALA KARLI İNKARIN"),
    ("", ""),
])
def test_normalize_tr(raw, want):
    assert normalize_tr(raw) == want


def test_normalize_en():
    assert normalize_en("Don’t stop – it's 5!") == "DON'T STOP IT'S 5"


def test_error_rates():
    assert edit_distance("KITTEN", "SITTING") == 3
    rates = error_rates(["A B C D", "E"], ["A X C", "E"])
    assert rates["wer"] == pytest.approx(2 / 5)

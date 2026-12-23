# dudak-okuma

Kameradan, ses kullanmadan dudak okur ve söyleneni yazar. İngilizce şu an çalışıyor; Türkçe model eğitiliyor.

[English](README.md)

- Konuşurken **canlı yazı**, cümle bitince **daha doğru yazı**. İstersen birini, istersen ikisini kullan; hangisinin ne kadar doğru okuduğunu ölç.
- **Komutlar**: yalnızca kendi listendeki ifadeleri tanır.
- **Yerel**: kamera görüntüsü bilgisayarından çıkmaz. Uygulama yalnızca `127.0.0.1` adresini dinler.

## Kurulum

Apple Silicon ve macOS 15 ya da üstü, veya NVIDIA ekran kartlı Windows/Linux (işlemciyle de çalışır, daha yavaş). Önce [uv](https://docs.astral.sh/uv/getting-started/installation/) kur.

```bash
git clone https://github.com/knkrc/dudak-okuma && cd dudak-okuma
uv venv --python 3.13
uv pip install -r requirements.txt
uv run --no-project python scripts/download_models.py   # yaklaşık 1 GB
uv run --no-project python -m dudakoku.app
```

Sayfa tarayıcında açılır ve kamera izni ister. Yüzün aydınlık olsun, kameraya karşıdan bak.

Modelin bilgisayarında ne kadar hızlı çalıştığını `scripts/benchmark.py` gösterir.

## Doğruluk

| Dil | Test | Canlı | Cümle sonu |
|---|---|---|---|
| İngilizce | LRS3 (Auto-AVSR'ın bildirdiği) | – | %20,3 kelime hatası |
| İngilizce | herkese açık bir konuşma, 97 kelime | %27,8 | %20,6 |
| Türkçe | eğitiliyor | | |

Webcam'de, az ışıkta, yandan bakınca veya el ağza yakınken hata artar. *p*, *b* ve *m* dudakta aynı görünür; bazı kelimeler yalnızca bağlamdan tahmin edilebilir.

## Türkçe eğitim

`scripts/prepare_tr.py`, [TR-LRS v3](https://github.com/esra98/tr-lipreading) veri setini (Meclis yayınlarından 225 saat) dizinler. `scripts/train.py`, İngilizce modeli 12 GB'lık bir ekran kartında Türkçeye uyarlar; istediğin an durdurup sürdürebilirsin. `python scripts/switch.py --lang tr` tek anahtarlı küçük bir pencere açar: kapatınca ilerlemeyi kaydedip ekran kartını boşaltır, açınca kaldığı yerden sürdürür. Veri seti bu depoda yer almaz.

## Adil kullan

Yalnızca izin veren kişilerin dudaklarını oku. Çıktıda hata olur; birinin ne söylediğine kanıt olarak kullanma.

## Kaynaklar ve lisans

Kod Apache 2.0. Model tasarımı ve İngilizce ağırlıklar [Auto-AVSR](https://github.com/mpc001/auto_avsr) projesinden (Ma ve ark., ICASSP 2023) gelir. Ağırlıklar, eğitildikleri veri setlerinin ticari kullanımı kısıtlayan koşullarına tabi olabilir. Türkçe cümleler: [Tatoeba](https://tatoeba.org), CC BY 2.0. Yazı tipi: Bricolage Grotesque, OFL.

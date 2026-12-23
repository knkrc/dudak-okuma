# dudak-okuma

Reads lips from a camera, without sound, and writes what was said. English works today; Turkish is being trained.

[Türkçe](README.tr.md)

- **Live text** while you speak, and a **more accurate text** when the sentence ends. Use either or both, and measure how often each is right.
- **Commands**: recognise only phrases from your own list.
- **Local**: camera pictures never leave your computer. The app listens on `127.0.0.1` only.

## Install

macOS 15 or later on Apple Silicon, or Windows/Linux with an NVIDIA GPU (a CPU works, more slowly). Needs [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/knkrc/dudak-okuma && cd dudak-okuma
uv venv --python 3.13
uv pip install -r requirements.txt
uv run --no-project python scripts/download_models.py   # about 1 GB
uv run --no-project python -m dudakoku.app
```

The page opens in your browser and asks for the camera. Sit facing it, with light on your face.

`scripts/benchmark.py` shows how fast the model is on your computer.

## How it works

1. MediaPipe finds the face. The mouth is turned upright, scaled and cut out as a 96×96 grey picture, 25 times a second.
2. A 3D convolution and a ResNet-18 describe each picture. A Conformer reads the sequence.
3. Live text is the best CTC path over everything seen so far, computed again every 0.16 s, so earlier words get corrected. At the end of the sentence a beam search combines CTC with an attention decoder.

Sentences are found from lip movement alone; the microphone is never opened.

## Accuracy

| Language | Test | Live | Sentence end |
|---|---|---|---|
| English | LRS3 (reported by Auto-AVSR) | – | 20.3 % word errors |
| English | one public speech, 97 words | 27.8 % | 20.6 % |
| Turkish | in training | | |

Expect more errors on a webcam, in poor light, from the side, or with a hand near the mouth. Sounds such as *p*, *b* and *m* look the same on the lips, so some words can only be guessed from context.

## Turkish training

`scripts/prepare_tr.py` indexes [TR-LRS v3](https://github.com/esra98/tr-lipreading) (225 hours from parliament broadcasts) and trains the tokenizer. `scripts/train.py` fine-tunes the English model on a 12 GB GPU and can be stopped and continued at any time:

```bash
python scripts/train.py --run tr --hours 5
```

`python scripts/switch.py` opens a small window with one switch: off saves the state and frees the GPU, on continues.

The dataset is not part of this repository.

## Please use it fairly

Read the lips only of people who agreed to it. The output contains mistakes; never use it as evidence of what someone said.

## Credits and licence

The code is Apache 2.0. The model design and the English weights come from [Auto-AVSR](https://github.com/mpc001/auto_avsr) (Ma et al., ICASSP 2023). The weights are downloaded from its authors and may carry the terms of the datasets they were trained on (LRS2, LRS3, VoxCeleb2, AVSpeech), which limit commercial use. Turkish sentences: [Tatoeba](https://tatoeba.org), CC BY 2.0. English test sentences: Harvard sentences. Typeface: Bricolage Grotesque, OFL.

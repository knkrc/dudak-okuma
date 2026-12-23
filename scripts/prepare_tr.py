"""Index TR-LRS v3 for training, train the Turkish tokenizer, report coverage.

    python scripts/prepare_tr.py

Reads  data/tr-lrs-v3/dataset (github.com/esra98/tr-lipreading) and
       data/tatoeba/tur.tsv.bz2 (tatoeba.org, CC BY 2.0: everyday sentences)
Writes data/index/tr.{npz,bin} and assets/tr/{tokenizer.model,units.txt}
"""
import bz2
import collections
import io
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import sentencepiece

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dudakoku.text import normalize_tr  # noqa: E402

DATA = ROOT / "data/tr-lrs-v3/dataset"
VOCAB = 1000


def read_label(path):
    """Words with their times. A suffix after an apostrophe joins its word."""
    words = []
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        parts = line.rsplit(" ", 3)
        if len(parts) != 4 or not parts[0].strip():
            continue
        word, start, end = parts[0].strip(), float(parts[1]), float(parts[2])
        if words and (word[0] in "'’" or words[-1][0][-1] in "'’"):
            words[-1] = [words[-1][0] + word, words[-1][1], end]
        else:
            words.append([word, start, end])
    return words


def index():
    rows, blob = [], []
    for number, split in enumerate(("train", "val", "test")):
        lines = (DATA / f"tr-lrs-v3-manifests/{split}.tsv").read_text(encoding="utf-8").splitlines()
        header = lines[0].split("\t")
        i_id, i_frames, i_text = (header.index(k) for k in ("utt_id", "num_frames", "text"))
        items = [line.split("\t") for line in lines[1:]]
        with ThreadPoolExecutor(16) as pool:
            labels = list(pool.map(lambda r: read_label(DATA / "tr-lrs-v3" / f"{r[i_id]}.txt"), items))
        for row, words in zip(items, labels):
            text = normalize_tr(" ".join(w for w, _, _ in words))
            rows.append((number, int(row[i_frames]), bool(text)))
            blob.append(json.dumps({"id": row[i_id], "text": text, "words": words},
                                   ensure_ascii=False).encode())
        same = sum(json.loads(b)["text"].replace(" ", "") == r[i_text].replace(" ", "")
                   for r, b in zip(items, blob[-len(items):]))
        print(f"{split}: {len(items)} clips, {sum(int(r[i_frames]) for r in items) / 90000:.1f} h, "
              f"text equal to the authors' apart from spaces: {same / len(items):.1%}", flush=True)
    out = ROOT / "data/index"
    out.mkdir(parents=True, exist_ok=True)
    (out / "tr.bin").write_bytes(b"".join(blob))
    split, frames, usable = (np.array(c) for c in zip(*rows))
    np.savez(out / "tr.npz", split=split.astype(np.int8), frames=frames.astype(np.int32), usable=usable,
             offset=np.concatenate([[0], np.cumsum([len(b) for b in blob])]).astype(np.int64))
    print(f"clips without usable text: {(~usable).sum()}")
    return [json.loads(b)["text"] for b, r in zip(blob, rows) if r[0] == 0]


def everyday():
    with bz2.open(ROOT / "data/tatoeba/tur.tsv.bz2", "rt", encoding="utf-8") as f:
        return [t for t in (normalize_tr(line.rstrip("\n").split("\t")[2]) for line in f) if t]


def coverage(train, daily):
    seen = collections.Counter(w for t in train for w in t.split())
    used = collections.Counter(w for t in daily for w in t.split())
    total = sum(used.values())
    print(f"\ntraining words: {sum(seen.values())}, different: {len(seen)}")
    for least in (1, 10, 50):
        print(f"everyday word use covered by words seen at least {least:>2} times: "
              f"{sum(n for w, n in used.items() if seen[w] >= least) / total:.1%}")
    whole = sum(all(seen[w] >= 10 for w in t.split()) for t in daily) / len(daily)
    print(f"everyday sentences made only of words seen 10+ times: {whole:.1%}")
    rare = [w for w, _ in used.most_common(3000) if seen[w] < 10][:40]
    print("frequent everyday words that are rare in the data:", ", ".join(rare))


def tokenizer(train, daily):
    # Half parliament, half everyday speech, so that units fit both
    random.Random(0).shuffle(daily)
    corpus = train + daily[: len(train)]
    out = ROOT / "assets/tr"
    out.mkdir(parents=True, exist_ok=True)
    model = io.BytesIO()  # a file name would be stored inside the model
    sentencepiece.SentencePieceTrainer.train(
        sentence_iterator=iter(corpus), model_writer=model, vocab_size=VOCAB,
        model_type="unigram", character_coverage=1.0, bos_id=-1, eos_id=-1, unk_id=0,
        num_threads=4, minloglevel=2)
    (out / "tokenizer.model").write_bytes(model.getvalue())
    sp = sentencepiece.SentencePieceProcessor(model_file=str(out / "tokenizer.model"))
    units = [f"{sp.id_to_piece(i)} {i + 1}" for i in range(sp.get_piece_size())]
    (out / "units.txt").write_text("\n".join(units) + "\n", encoding="utf-8", newline="\n")
    print(f"\ntokenizer: {len(units)} units; "
          f"{np.mean([len(sp.encode(t)) / len(t.split()) for t in train[:20000]]):.2f} units per word")
    print(" ".join(sp.encode("ONU ÇOK SEVİYORUM BUGÜN HAVA ÇOK GÜZEL", out_type=str)))


if __name__ == "__main__":
    train, daily = index(), everyday()
    print(f"everyday sentences: {len(daily)}")
    coverage(train, daily)
    tokenizer(train, daily)

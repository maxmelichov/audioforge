# paper/

Material for the audioforge paper: how the system is built, how every head was trained, and how it was evaluated.
Each statement here comes from the project's lab notes and run files. Where the code is public, it is linked.

- [`TRAINING.md`](TRAINING.md): the model, how it is adapted, and every head's recipe and data.
- [Head sizes](#head-sizes) (below): the parameter count of every head we added.
- [`EVALUATION.md`](EVALUATION.md): the test sets, metrics, baselines and headline numbers.

## The method in one paragraph

A voice agent's listening stack usually chains four models: speech recognition, speech detection, speaker tracking
and turn detection. audioforge replaces them with one model. It takes an NVIDIA cache-aware streaming FastConformer
speech recogniser and never changes its weights. Small task heads read its internal layers. One pass over each
160 ms chunk gives:
- live words (the model's own RNNT decoder);
- speech activity every 80 ms;
- a voice print;
- whether the speaker is the enrolled user;
- whether the user's turn is over;
- optionally, the spoken language and perceived voice gender.

Each head reads the encoder block where its information is strongest. The block was picked by a sweep on held-out
data. Speaker identity peaks in the early blocks (4–5) and is gone at the top block.

## Why the encoder stays frozen

Every attempt to fine-tune the encoder for the side tasks made transcription worse. LibriSpeech WER went from
2.05 % to 4.31 % in 500 steps, even at a 20× lower learning rate with a KL anchor to the original model. So
everything the project learns lives in the heads. The transcript is NVIDIA's, unchanged.

## Two cores

| core | NVIDIA model | blocks × width | parameters | licence |
|---|---|---|---|---|
| `115m` (default) | `stt_en_fastconformer_hybrid_large_streaming_multi` | 17 × 512 | ~115M | CC-BY-4.0 |
| `0.6b` | `nemotron-speech-streaming-en-0.6b` | 24 × 1024 | ~618M | NVIDIA Open Model License |

Both run at attention context [70, 1]: 160 ms chunks with 80 ms lookahead. Every head was trained separately for each
core. Unless a line says otherwise, the headline numbers in [`EVALUATION.md`](EVALUATION.md) are the 0.6B's. The
exception is speech detection (AMI F1 0.959), which is the 115M's.

## Head sizes

These are the parameters we added on top of NVIDIA's frozen model. They were counted from the shipped weight files
(`assets/served_heads_v0.4.pt`, `assets/served_heads_0p6b_v0.4.pt`, `assets/tsvad_*.pt`, `assets/voice_gender_*.pt`).
The LID heads are not in `assets/` (they are downloaded), so their sizes come from the training logs. "–" means the
core has no such head.

| head | job | reads (115M / 0.6B) | 115M core | 0.6B core |
|---|---|---|---:|---:|
| `speech` | is anyone speaking (the client's speech probability) | mix of blocks 2–6 / 8–16 | 32,897 | 65,665 |
| `vad` | the quiet gate for the turn rules, TS-VAD and LID | block 4 / mix of 4–24 (GRU) | 32,897 | 90,625 |
| `turn_vad` | the stateless VAD the `assistant` classifier reads | – / block 12 | – | 65,665 |
| `spk` | the 192-d voice print | block 4 / 5 | 496,833 | 956,097 |
| TS-VAD | is it the user or someone else | block 4 / 5 + the print | 260,162 | 358,466 |
| `turn` | per-frame turn head (`balanced`, `steady`) | second pass / top block | 318,151 | 366,721 |
| speaker kernels | condition the 115M's second encoder pass on the user's activity (used by `turn`) | blocks of the second pass | 2,101,248 | – |
| `turn_seg` | end-of-turn classifier v5 (`fast`; `assistant` on the 115M) | block 8 / 12 + VAD, TS-VAD, words | 2,455,303 | 2,587,399 |
| `turn_seg_a` | the 0.6B's `assistant` classifier, trained with real two-party channels | – / block 12 | – | 2,587,399 |
| layer-mix weights | learned block mixes | – | 22 | 11 |
| **total, default heads** | | | **5,697,513 (~5.7M)** | **7,078,048 (~7.1M)** |
| LID (optional) | which language | blocks 8–12 / 16–20 | ~2.37M | ~2.89M |
| voice gender (optional, off by default) | perceived female / male voice | block 4 / 5 | 21,762 | 20,642 |

So the default heads add about 5 % to the 115M model and about 1.1 % to the 0.6B model.

The 115M heads file also holds two heads from the first training stage that the server does not use: an end-of-turn
frame head `eou` (32,897) and our own diarization head `diar` (1,915,780). Room mode uses NVIDIA's diarizer instead,
because ours was not good enough (DER 0.394 vs 0.232).

# paper/

Material for the audioforge paper: how the system is built, how every head was trained, and how it was evaluated.
Each statement here comes from the project's lab notes and run files. Where the code is public, it is linked.

- [`TRAINING.md`](TRAINING.md): the model, how it is adapted, and every head's recipe and data.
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

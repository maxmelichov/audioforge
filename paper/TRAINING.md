# How audioforge was trained

This file covers the model, how it is adapted, and each shipped head's architecture, input block, data, objective
and selection. The shipped builds are heads v0.4 on both cores: `assets/served_heads_v0.4.pt` (115M) and
`assets/served_heads_0p6b_v0.4.pt` (0.6B), plus the TS-VAD, LID and voice-gender files in `assets/`.

## 1. The model

- **Encoder:** NVIDIA cache-aware streaming FastConformer (RNNT decoder; the 115M also has a CTC head).
  - It is loaded without NeMo ([`audioforge/nemo_import.py`](../audioforge/nemo_import.py)). Every NVIDIA tensor is
    read back bit-identical.
  - The filterbank matches NeMo's to within 4e-9.
  - Streaming output equals the masked offline forward to within 2e-6.
- **Streaming setting:** attention context [70, 1], i.e. 160 ms chunks, 80 ms lookahead, 80 ms frames.
- **Never trained.** No encoder or RNNT tensor changes. A served model is the NVIDIA checkpoint plus a heads file. The
  merged model's tensor hash is checked against the hash recorded when the heads were exported.

## 2. How it is adapted

1. **Frozen trunk, trained heads.** Fine-tuning the encoder raised LibriSpeech WER from 2.05 % to 4.31 % in
   500 steps, even at lr × 0.05 with a KL anchor. A LibriSpeech WER gate (0.5 points) guarded every run that
   touched shared tensors.
2. **Layer choice by sweep.** For each head, a probe was trained on every single block, on a softmax mix of all
   blocks, and on the concatenation of the top-3 blocks. Selection used held-out meetings and speakers only.
   Differences under about 0.01 AUC or F1 were treated as noise.
   - 115M: speaker and TS-VAD peak at block 4 (within-meeting EER 20.0 % on AMI); the top block is near chance
     (45.9 %). VAD is flat over blocks 3–10. LID is best in the middle blocks; the turn classifier reads block 8.
   - 0.6B: speaker and TS-VAD peak at block 5 (moved from 11; AMI EER 13.6 % vs 16.2 %). The turn classifier reads
     block 12 and LID blocks 16–20.
3. **Head sizes by measurement.** Candidates train for the same wall-clock budget, and the smallest one within 1 %
   of the best eval loss is kept ([`scripts/sweep_capacity.py`](../scripts/sweep_capacity.py)).
4. **Training on cached features.** The encoder is run once over the training audio, and the block outputs are
   cached (with SpecAugment views where noted). Heads then train on the cache, so the encoder never runs in the
   training loop.
5. **Teachers where they help.** Some heads learn from a stronger model's outputs as soft targets alongside the
   labels. Teachers were kept only when they won on held-out data.
   - Kept: TitaNet-L for the speaker head, AmberNet for LID, and smart-turn v3.2 plus the 115M's own classifier
     for the turn classifier.
   - Rejected: TEN VAD and pyannote for the speech detector; Whisper large-v3 for LID.

## 3. The heads

Block numbers and sizes are given as 115M [0.6B]. All sizes in one table: [README.md, Head sizes](README.md#head-sizes).

### 3.1 Speech detector (`speech`): "is anyone speaking?"
- **Architecture:** stateless `FrameHead`, Linear(D, 64) → SiLU → Linear(64, 1) on a learned softmax mix of blocks
  2–6 [8–16]. 33K [66K] parameters. Code: [`audioforge/heads/audio.py`](../audioforge/heads/audio.py).
- **Data:**
  - 1,200 AMI train windows of 20 s;
  - 600 ICSI windows from 12 train meetings;
  - 1,200 otoSpeech user-channel clips of 40 s, clean and as quiet noisy channels;
  - noise-only room-tone negatives.
- **Batch mix:** AMI 0.35, ICSI 0.25, oto 0.15, quiet oto 0.10, room tone 0.15. Crops are 32 frames, with one
  SpecAugment view of the AMI and ICSI windows.
- **Objective:** BCE on hard frame labels, 3,000 steps, with feature dropout, noise and time masks.
  - TEN VAD and pyannote soft targets were tried. They were at or below hard labels on held-out data, so the
    shipped head uses **hard labels only**.
- **Selection:** early stopping on held-out mean AUC (AMI TS3011b and ES2015c; ICSI Bro026 and Bmr022; held-out oto;
  room tone as extra negatives).
- **Calibration:** a logit shift (+0.7 [+0.4]) that maximises mean F1 at 0.5 on held-out data, folded into the bias.

### 3.2 VAD for the turn rules (`vad`)
- 115M: a block-4 MLP on AMI, which gates the turn rules, TS-VAD and LID.
- 0.6B: a causal GRU-64 frame head (90.6K parameters) on a mix of blocks 4/8/12/16/20/24.
  - Data: 1,200 AMI train windows plus two SpecAugment re-encoded views, and 25 % room-tone negatives.
  - The `assistant` preset adds `turn_vad`, a stateless block-12 MLP (65.7K parameters).
  - `turn_vad` is trained like 3.1 plus real two-party channels (see 3.5). On those channels there is no loss where
    only the other party speaks, because their crosstalk is neither the user's speech nor silence.

### 3.3 Speaker head: the voice print
- **Architecture:** attentive statistics pooling on block 4 [5], then a projection to a 192-d embedding
  (`SpeakerHead`, 0.50M [0.96M] parameters).
- **Objective:** distillation into TitaNet-L's embedding space with a cosine loss plus a relational (pairwise
  similarity) loss, and AAM-softmax on AMI speaker ids. Recipe: [`recipes/spk_relational_titanet.yaml`](../recipes/spk_relational_titanet.yaml).
- **Data:** single-speaker segments from AMI train, ICSI train and LibriSpeech train-clean-100. The 0.6B head trained
  for 4,000 steps on crop-level targets.
- **Score:** within-meeting EER on enrolment clips from held-out meetings.
- **Voice print at serve time:** at least 5 s of the user's clean speech (10 s for meetings), embedded by this head.
  A print belongs to one core.

### 3.4 Target-speaker VAD (TS-VAD): "is it the user?"
- **Architecture:** block 4 [5] features projected to 128, FiLM-conditioned on the 192-d print, a frame-level cosine
  pre-net, a causal GRU, and two sigmoid outputs [P(user), P(someone else)], so overlap is represented.
  - A learned null vector turns it into a plain VAD when no one is enrolled, as in Personal VAD 2.0.
  - 0.26M [0.36M] parameters. Code: [`audioforge/heads/tsvad.py`](../audioforge/heads/tsvad.py).
- **Data:** cached features of 16 s crops (12 s hop) from 12 AMI and 12 ICSI train meetings.
  - Each (meeting, speaker) has an enrolment pool of 32 single-speaker clips of 1–5 s, embedded by the speaker head.
  - The 0.6B version adds 30 simulated LibriSpeech conversations in 30 % of batches.
- **Sampling:**
  - The target is a speaker active in the crop (p 0.8), else any enrollable speaker.
  - The enrolment clip never overlaps the crop (±1 s).
  - The print is dropped with p 0.15, in which case the target becomes any speech.
- **Objective:** BCE on both outputs, with overlap frames weighted ×2.5. AdamW 2e-3, one-cycle, batch 64, 3,000 steps,
  AMI and ICSI balanced.
- **Selection:** frame F1 on the target column for held-out meetings (AMI EN2003a, ICSI Bsr001). The chosen
  configuration was then retrained on all 24 meetings.

### 3.5 End-of-turn classifier (v5, `turn_seg` / `turn_seg_a`): the `fast` and `assistant` presets
- **Architecture:** a segment classifier (`SegTurn`, [`audioforge/heads/turn_seg.py`](../audioforge/heads/turn_seg.py)),
  2.5M parameters [2.6M].
  - Input: a 100-frame window of block 8 [12], the VAD, P(user), P(other), and the words so far (RNNT tokens plus
    time since the last token).
  - Body: 2 bidirectional Transformer layers (d 256), attention pooling, and smart-turn's MLP classifier.
  - It is asked at each quiet frame.
- **Training samples are (clip, frame) pairs:**
  - Positives: the first 12 frames after an audible end of turn, and every frame after a complete smart-turn clip.
  - Negatives: every frame of an in-turn pause of at least 160 ms, quiet dips inside turns, the first 8 frames after
    a mid-sentence cut, and every frame after an incomplete smart-turn clip.
  - Per-kind batch weights: ends 1, pauses 1.5, dips 0.5, cuts 0.7, smart-turn 0.5.
- **Data:**
  - otoSpeech: 2,974 windows of 40 s (188 conversations; the evaluation conversations are excluded by id).
  - AMI train: 900 turn windows. ICSI train: 885 turn windows (12 + 12 meetings).
  - smart-turn v3.2 `human_5_all` **train**: 3,463 clips, used twice: once with the clip as the voice print, once as
    the benchmark feeds them (3 s of digital silence, no print). Its 399 test clips are held out everywhere.
  - 7,626 synthetic mid-sentence cuts: training utterances cut at an energy minimum inside running speech, then padded
    with the clip's own quietest audio. The classifier thus sees a real mid-sentence stop followed by room tone.
  - 0.6B `assistant` (`turn_seg_a`) only: 3,349 more windows of 40 s (about 37 h) of real two-party channels.
    - 703 AMI individual-headset windows from 45 train meetings, plus a level-varied copy.
    - 768 otoSpeech-280h raw-channel windows from 64 train sessions, plus level-varied and telephone-codec copies
      (G.711 μ-law and 8 kHz Opus).
- **Objective:** BCE with smart-turn's per-batch positive weight, plus soft-target terms.
  - Smart-turn v3.2's own score at its call frames, weight 0.5.
  - A language-model completeness target on the text branch, weight 0.3. It comes from Qwen2.5-7B: log P(sentence-final
    punctuation | words so far), calibrated to P(end). It is used only in training.
  - For `turn_seg_a`: also distillation from the 115M's shipped classifier on every new window.
- **Settings:**
  - lr 1e-4, dropout 0.2, 3,000 steps, batch 256.
  - P(user) and P(other) are zeroed on 25 % of samples, so a session with no enrolled user works.
  - The checkpoint is chosen by best validation AUC, followed by temperature and bias calibration on the validation
    split.
- **Ablations (115M):**
  - Text adds 3.3 points on smart-turn clips and makes `assistant` 95 ms faster.
  - The smart-turn and LM teachers each move held-out results by at most 0.005.
  - Prosody features hurt on calls.
  - Block 8 beat block 4 on calls (quiet-frame AUC 0.73 vs 0.68; partly seed noise).
- **Selection of the serving rule:** each preset is a rule over the classifier's probability, a VAD or energy quiet
  clock, and a fallback timer. The rule was picked from a grid on held-out audio only, by a criterion fixed before
  scoring.
  - `balanced` / `fast` must be no worse on false interruptions and missed ends on every held-out scope; among those,
    the fastest.
  - `assistant` must have accuracy and false fires no worse than the baseline; among those, the fastest.
  - The 0.6B `assistant` rule: the classifier is asked after at least 160 ms of energy-quiet or VAD < 0.4, fires at
    p > 0.9 (re-asked), with a 3.44 s fallback.

### 3.6 Per-frame turn head: the `balanced` and `steady` presets
- 115M: a GRU turn head (0.32M parameters) on a second, speaker-conditioned pass of the encoder, fed the user's TS-VAD
  activity through speaker kernels (2.10M parameters). The encoder's own weights stay frozen; the kernels are the
  only added layers inside that pass.
- 0.6B: the same head type without the second pass, which would need backprop through all 24 × 1024 blocks.
  - It reads the top block, the TS-VAD columns and the words (0.37M parameters).
  - It was trained heads-only on cached inputs with the served objective.
- Serving rule `vad_head`: VAD silence AND the head's probability, a VAD-silence fallback, and the user's TS-VAD
  silence while someone else has the floor.

### 3.7 Language ID (optional)
- **Architecture:** `LanguageHead` on a mix of blocks 8–12 [16–20], with causal attentive pooling over VAD-gated frames
  and hidden size 1024. 2.37M [2.89M] parameters.
- **Data:** FLEURS train for 17 languages, every train utterance (FLEURS speakers are disjoint across train, dev and
  test). Extra English data: LibriSpeech train-clean-100 plus AMI and ICSI single-speaker segments.
- **Objective:** CE plus 0.8 × T² × KL to AmberNet's window-level posteriors (T = 2), class-balanced batches,
  8,000 steps.
  - Whisper large-v3 as a second teacher cost 1.5–1.8 points on dev, so it was not used.
- **Selection:** FLEURS dev picks the step. FLEURS test is run once per shipped head.

### 3.8 Perceived voice gender (optional, off by default)
- **Architecture:** `VoiceGenderHead` on the speaker head's tap, block 4 [5]: LayerNorm, linear, causal attentive
  statistics pooling over VAD-gated frames, and a linear classifier. 21.8K [20.6K] parameters.
- **Data:** LibriSpeech train-clean-100 (251 readers, labels from SPEAKERS.TXT; dev-clean for selection) and FLEURS
  train/dev, using the manifest's gender field.
- It outputs probabilities for the two classes the data annotate. It is a perceived vocal characteristic, not gender
  identity, and is not meant for decisions about people.

## 4. Data and licences

Only data whose licence allows training a commercial model is used. Nothing is trained or selected on a test split.
Each new source was split once by recording into train, held-out (selection) and never-touched (reporting) parts.

| dataset | licence | used for |
|---|---|---|
| AMI (headset mix; individual headsets) | CC BY 4.0 | VAD, speech, speaker, TS-VAD, turn heads |
| ICSI | ICSI release terms (research) | VAD, speech, speaker, TS-VAD, turn heads |
| LibriSpeech | CC BY 4.0 | speaker, TS-VAD simulation, extra English for LID, voice gender, WER gate |
| otoSpeech-full-duplex (141h processed; 280h raw channels) | CC BY 4.0 | speech detector, turn heads |
| smart-turn v3.2 human_5_all train | BSD-2-Clause | turn classifier (test split held out) |
| FLEURS (17 languages) | CC BY 4.0 | LID, voice gender |
| AppTek Call-Center Dialogues | CC BY-SA 4.0 (card excludes training) | held-out selection and reporting only |

Teachers and their terms:
- TitaNet-L (CC BY 4.0): speaker head.
- AmberNet (NGC Terms of Use): LID head. The LID head is optional and inherits these terms.
- smart-turn v3.2 (BSD-2-Clause): turn classifier.
- Qwen2.5-7B-Instruct (Apache-2.0): training-only completeness target.

## 5. Compute

Everything was trained on one Apple-silicon laptop (Apple M5, MPS or CPU), one job at a time, from cached encoder
features.
- Most heads train in minutes. The TS-VAD head takes about 3.3 min on 2 CPU threads.
- Building the feature caches dominates the cost. For example, the 0.6B's LID cache of 42,913 rows took 62 min.

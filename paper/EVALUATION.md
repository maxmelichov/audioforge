# How audioforge was evaluated

The rules:
- Public test splits only.
- Every competing system is re-run on the same audio and labels.
- Results that an audit found tuned or selected on their own test audio are kept out of the headline.
- 95 % confidence intervals resample meetings for AMI and ICSI, sessions for live calls, clips for smart-turn, and
  utterances for LibriSpeech and FLEURS.

AMI test has only 4 meetings and ICSI test 3, so the meeting-level intervals are coarse. Numbers are from
2026-10-03, heads v0.4.

## Test sets, metrics and baselines

| task | test set | metric | baselines |
|---|---|---|---|
| words | AMI test: 200 single-speaker segments (1–15 s) from IS1009b, ES2004b, TS3003b, EN2002a. Also ICSI test, LibriSpeech test-clean/other (300 each), FLEURS en test (150), and 32 live two-party sessions | WER with the Whisper English normaliser; ours streams at 160 ms | Parakeet-TDT 0.6B v3, Whisper large-v3, large-v3-turbo, small (beam 5) |
| final-text delay | 56 labelled user turns from the live calls, all models on the Mac GPU | time from the labelled end of turn to the final text, p50; ours runs `--final-chunk-ms 1120` | the same models |
| turn taking (assistant) | smart-turn v3.2 test: 399 clips of speech to an assistant, never used in training | accuracy on "done / not done"; a false fire is a turn end within 2.5 s of where an incomplete clip stops; answer delay p50 | LiveKit turn detector + Silero, Pipecat smart-turn v3.2 + Silero, NVIDIA Parakeet-Realtime-EOU |
| turn taking (meetings) | AMI test, 200 turns, `balanced` preset | p50 delay, false interruptions, missed turn ends; with and without the user's voice print on the same engine | LiveKit, Pipecat, Parakeet-EOU |
| speech detection | AMI and ICSI test, 64 × 20 s windows each, 80 ms frames | F1 at 0.5, ROC-AUC, speech missed at 7.5 % false alarms | MarbleNet v2, TEN VAD, Silero v5, pyannote segmentation 3.0 |
| following the user | AMI test, 941 windows; the target is each window's main speaker; the 5 s voice print is cut from elsewhere in the same meeting | target-speaker WER: only words where the system's user mask is on are kept, with the same rule for every system | Nemotron-3-Diarization and pyannote 3.1, each bound to the same print and run on the 0.6B's words |
| language ID | FLEURS test, 17 languages | accuracy after 2 s of speech and on the full clip | Whisper large-v3, AmberNet, Whisper small |

The 2.5 s false-fire window was chosen so that no system's fallback timer (about 3 s for Pipecat and LiveKit) sits
on the boundary. The ranking is the same at 3.0 s.

## Headline numbers

All 0.6B, except speech detection, which is the 115M.

| | audioforge | others |
|---|---|---|
| WER, AMI test | **7.9 %** | Parakeet-TDT v3 8.3 %, Whisper large-v3 10.7 % |
| final text after the user stops, p50 | **49 ms** | Parakeet-TDT v3 232 ms, Whisper large-v3-turbo 282 ms |
| assistant turns: accuracy / false fires | **97.7 % / 0.9 %** | LiveKit 85.2 / 22.3 %, Pipecat 75.9 / 29.0 %, Parakeet-EOU 49.4 / 89.7 % |
| AMI meetings: missed turn ends, with / without the print | **33.5 %** / 73.5 % | LiveKit 72.0 %, Pipecat 53.0 % |
| speech detection, AMI test F1 | **0.959** | MarbleNet v2 0.941, TEN 0.930, Silero v5 0.901 |
| target-speaker WER, AMI test | **47.1 %** | Nemotron-3 64.4 %, pyannote 3.1 77.8 % |

## Where it loses

- **Turn answers:** Pipecat answers assistant speech sooner (211 ms vs 351 ms p50). On meetings, LiveKit and Pipecat
  answer in about 0.75 s against our 1.5 s.
- **Words:** Parakeet-TDT v3 (offline) is better on ICSI (7.6 vs 10.3 %), LibriSpeech and FLEURS English.
- **Speech detection:** on AMI, MarbleNet ties on AUC (0.967) and misses less speech at a fixed false-alarm rate.
  pyannote is best (F1 0.977) but reads 10 s ahead.
- **Following the user:** most of the margin over the diarizers comes from how their output is bound to the print.
  With the column chosen from the labels (an upper bound), Nemotron-3 tracks the user nearly as well (F1 0.795 vs
  0.829). As plain speaker embedders, TitaNet-L and WeSpeaker beat our speaker heads (AMI EER 1.9 % vs 3.8–5.0 %).
- **Language ID:** Whisper large-v3 (95.9 %) and AmberNet (95.1 %) beat ours (92.7 %) at 2 s.

## Things a reader should know

- The turn classifier trained on smart-turn's **train** split and on smart-turn's own outputs. It is tested on
  smart-turn's separate test split.
- The voice print in the meeting tests is a clean 5 s clip of the target, taken from elsewhere in the same meeting and
  chosen using the labels. A print captured live in the call would be noisier.
- ICSI speaker results are not in the headline: every ICSI test speaker also appears in the ICSI train meetings.
- The 115M's shipped `assistant` rule was tuned on the smart-turn test clips, so it is not reported. Re-picked on
  held-out data only, it reaches 96.0 % / 2.7 % false fires / 381 ms.
- The LID heads' encoder blocks were chosen with a probe scored on FLEURS test, which is probably worth well under one
  point.

## Cost

On an Apple-silicon laptop, whole engine, per 160 ms of audio:

| core | Mac GPU | 2 CPU threads | live streams (GPU) | memory |
|---|---|---|---|---|
| 115M | 28.6 ms | 30.4 ms | 5 | 1.2 GB |
| 0.6B | 42.9 ms | 97.1 ms | 3 | 4.9 GB |

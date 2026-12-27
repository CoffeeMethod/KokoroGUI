# ArkTTS, KokoroGUI's fork

The model code for Audio8 TTS, kept here so it can be read, tested and updated with the app.

- **Source:** the Python files of [Edge0/Audio8-TTS-Preview-0.6b](https://huggingface.co/Edge0/Audio8-TTS-Preview-0.6b)
  (Audio8 until the organization renamed itself) at commit `bb62f7fb854fc206ed4cfbbbda953ae3496fa3cd`.
- **License:** Apache-2.0, the same as this project. The text is in the repository's [LICENSE](../../../LICENSE).
- **Weights:** not included. `loading.py` downloads them from that commit on first use.

## Why a fork

The original runs through transformers with `trust_remote_code=True`, so the app executed whatever Python the pinned
commit held, and a transformers update could break it. transformers 5 did: it builds a model without values and fills
in what the weights file has. The two position tables aren't in the file, so they stayed at zero, nothing raised, and
the model spoke gibberish.

## What changed

- The model is plain PyTorch. The transformers base classes, its generation hooks and the training code are gone.
- The weights load with `strict=True`, so a tensor that doesn't match the code is an error.
- `tokenizer.json` is read with `tokenizers`, not rebuilt by transformers.
- `codec.pth` comes from the pinned commit. The original always took it from the main branch. It is still opened with
  `weights_only=True`.
- `torch.jit.script` (removed in torch 2.16) and the deprecated weight norm are gone.
- One text at a time. The original could batch; the app never did.

With the same seed, the fork produces the same codes as the original on transformers 4.57.6.

## Updating

Nothing here follows upstream by itself. To take a new commit, read its diff on the Hub first, port what matters, and
change `REVISION` in `loading.py`. If the weights changed, `TTS_MODEL_ID` in `kokoro_gui/engines/audio8_tts.py` has to
change too, which marks every Audio8 clip stale.

After that, or after a torch update, run the test that has Whisper listen to the result:

```bash
python -m pytest -m integration tests/integration/test_real_audio8.py -s
```

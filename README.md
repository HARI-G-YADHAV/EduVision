# 🎥 EduVision

Turn lecture videos into searchable text: transcribe, summarize, translate, and quiz — all from a single Streamlit page, with speech recognition that runs fully offline.

Upload a recorded lecture, and EduVision extracts the audio, transcribes it with Vosk, condenses it with your choice of three summarization backends, then optionally translates the summary into seven languages or generates a question-and-answer pair from it.

---

## Features

- **Offline transcription** — Vosk runs locally, so no audio ever leaves your machine.
- **Three summarization backends**, switchable from the sidebar at runtime:
  - `transformers` — abstractive summarization with `facebook/bart-large-cnn`
  - `sumy` — fast extractive summarization (LSA)
  - `custom` — a T5-small fine-tuned on CNN/DailyMail, trained via the included notebook
- **Multilingual output** — translate summaries into Spanish, French, German, Hindi, Japanese, Malayalam, or Simplified Chinese.
- **Q&A generation** — extract an answer to the summary's main topic using a question-answering pipeline.
- **Downloadable results** — save the transcription and summary as `.txt` files.
- **Reproducible training** — the full fine-tuning pipeline (EDA, outlier removal, training, ROUGE evaluation) ships as a notebook.

---

## Tech stack

| Layer | Technology |
|---|---|
| UI | Streamlit |
| Audio extraction | ffmpeg (via `subprocess`) |
| Speech recognition | Vosk (`vosk-model-small-en-us-0.15`) |
| Summarization | Hugging Face Transformers (BART, T5), Sumy |
| Translation | googletrans |
| Concept maps | NetworkX + Pyvis |
| Training | PyTorch, Hugging Face Datasets, rouge-score |

---

## How it works

```
 video file (.mp4/.avi/.mov/.mkv)
        │
        ▼
 ┌──────────────────┐
 │  AudioExtractor  │  ffmpeg → 16 kHz mono 16-bit PCM WAV
 └──────────────────┘
        │
        ▼
 ┌──────────────────┐
 │ VoskTranscriber  │  offline speech recognition → raw transcript
 └──────────────────┘
        │
        ▼
 ┌──────────────────┐
 │    Summarizer    │  transformers │ sumy │ custom
 └──────────────────┘
        │
        ├──────────► Translation (7 languages)
        └──────────► Q&A generation
```

Each stage is a self-contained class in [backend/](backend/), orchestrated by `process_video()` in [app.py](app.py).

---

## Prerequisites

- **Python 3.12** (the project was developed and tested on 3.12)
- **ffmpeg** — installed as a *system package*, not via pip. `AudioExtractor` invokes the `ffmpeg` binary directly:

  ```bash
  # Debian / Ubuntu
  sudo apt install ffmpeg

  # macOS
  brew install ffmpeg

  # Windows (winget)
  winget install ffmpeg
  ```

  Verify with `ffmpeg -version` before running the app.
- **~4 GB of free disk space** for PyTorch and the summarization models on first run.

---

## Setup

```bash
# 1. Clone
git clone https://github.com/HARI-G-YADHAV/EduVision.git
cd EduVision

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

The first launch also downloads NLTK's `punkt` tokenizer into `~/nltk_data` automatically.

---

## Environment configuration

EduVision runs offline and needs **no credentials** for its default configuration — the models it uses are public.

[.env.example](.env.example) documents the optional overrides (Hugging Face token for gated models, model paths, temp directories). To use them:

```bash
cp .env.example .env
```

`.env` is git-ignored. Never commit real tokens.

---

## Models

Model weights are **not** stored in this repository — they are large and freely regenerable.

**Vosk (speech recognition)** — handled for you. On first run, `download_vosk_model()` fetches `vosk-model-small-en-us-0.15` (~40 MB) from [alphacephei.com](https://alphacephei.com/vosk/models) and extracts it to `models/`. Nothing to do manually.

**`my_summarizer/` (the `custom` option)** — not included, and not required. Two choices:

- **Skip it** — pick `transformers` or `sumy` in the sidebar. Both work out of the box.
- **Regenerate it** — run [notebooks/train_summarizer.ipynb](notebooks/train_summarizer.ipynb) end to end. It fine-tunes `t5-small` on CNN/DailyMail and saves the result to `./my_summarizer`, which is exactly where `CustomSummarizer` looks for it. A GPU is strongly recommended; the notebook was authored in Google Colab.

> Selecting `custom` without those weights present raises an error at load time. Use one of the other two backends until you've generated them.

---

## Running the app

```bash
streamlit run app.py
```

Streamlit opens `http://localhost:8501` in your browser.

### Usage

1. Upload a video file (`.mp4`, `.avi`, `.mov`, `.mkv`).
2. Choose a summarization method in the sidebar.
3. Click **🔍 Process Video** and watch the progress bar (audio extraction → transcription → summarization).
4. Read or download the transcription and summary.
5. Optionally tick **Generate Questions and Answers**, or expand **🌍 Translate Summary** and select target languages.

The uploaded video and its extracted audio are deleted automatically once processing completes.

---

## Project structure

```
EduVision/
├── app.py                          # Streamlit UI and pipeline orchestration
├── backend/
│   ├── audio_extractor.py          # ffmpeg → 16 kHz mono WAV
│   ├── transcriber.py              # Vosk offline speech recognition
│   ├── summarizer.py               # Transformers / Sumy / custom T5 summarizers
│   ├── quiz_generator.py           # T5-based question generation
│   └── map_generator.py            # NetworkX + Pyvis concept maps
├── notebooks/
│   └── train_summarizer.ipynb      # Fine-tuning pipeline + ROUGE evaluation
├── models/                         # Vosk model (auto-downloaded, git-ignored)
├── my_summarizer/                  # Fine-tuned T5 (generated, git-ignored)
├── temp_audio/                     # Extracted audio scratch space (git-ignored)
├── requirements.txt
├── .env.example
└── LICENSE
```

`quiz_generator.py` and `map_generator.py` are standalone modules not yet wired into the UI — they're available for extending the app.

---

## Troubleshooting

**`ffmpeg: command not found` / audio extraction fails**
ffmpeg isn't on your `PATH`. Install it as a system package (see [Prerequisites](#prerequisites)) — `pip install ffmpeg-python` only provides Python bindings, not the binary itself.

**`Audio file must be WAV format mono PCM`**
The ffmpeg conversion didn't produce the expected format. Check that your source video actually contains an audio track.

**`Vosk model not found`**
The automatic download was interrupted. Delete `models/` and restart the app, or download the model manually from [alphacephei.com/vosk/models](https://alphacephei.com/vosk/models) and extract it to `models/vosk-model-small-en-us-0.15`.

**Translation returns `[Translation error: ...]`**
`googletrans` depends on an unofficial endpoint and needs a live internet connection; it can break when Google changes their API. Everything else in the pipeline runs offline.

**First run is very slow**
Expected — `facebook/bart-large-cnn` is roughly 1.6 GB and downloads on first use. It's cached afterwards.

---

## License

Released under the [MIT License](LICENSE).

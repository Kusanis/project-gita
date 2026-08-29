---
title: Sit with Krishna
emoji: 🪔
colorFrom: yellow
colorTo: gray
sdk: gradio
sdk_version: 6.26.0
app_file: app.py
pinned: false
license: mit
short_description: Gita guidance chatbot (verse + counsel)
---

# Sit with Krishna

Gradio chatbot over a local RAG index of the Bhagavad Gita. Bring a real situation; a verse is quoted when the text supports it, then counsel in plain language.

## Free ZeroGPU Spaces

Free accounts often only get **ZeroGPU**. That is fine for this app.

The chat handler is wrapped with `@spaces.GPU`, which ZeroGPU requires at startup. You do **not** need a paid CPU plan.

If you still see `No @spaces.GPU function detected`, push the latest `gradio_gita.py` (with the decorator) and **Factory reboot** the Space.

## Deploy on Hugging Face Spaces

### 1. Create the Space

1. Open [huggingface.co/new-space](https://huggingface.co/new-space)
2. **SDK**: Gradio  
3. **Hardware**: ZeroGPU (free) or CPU if you have it
4. Create the Space

### 2. Push this `backend/` folder as the Space root

```powershell
cd "c:\Users\brahm\Downloads\Project Mahabharat\backend"

copy "..\God-Talks-with-Arjuna_-The-Bhagavad-Gita-PDFDrive.com-.pdf" .
copy requirements-space.txt requirements.txt

git lfs install
git lfs track "*.pdf"
git add .gitattributes app.py gradio_gita.py requirements.txt app README.md
git add "God-Talks-with-Arjuna_-The-Bhagavad-Gita-PDFDrive.com-.pdf"
git remote add space https://huggingface.co/spaces/USER/SPACE
git branch -M main
git commit -m "Gita Gradio Space (ZeroGPU)"
git push space main
```

### 3. Add the Groq secret

Space → **Settings → Variables and secrets → New secret**

| Name | Value |
|------|--------|
| `GROQ_API_KEY` | your key from [console.groq.com](https://console.groq.com/keys) |

Optional: `GROQ_MODEL`, `EMBEDDING_MODEL`, `RERANK_MODEL`.

### 4. First boot

The UI comes up quickly; the PDF index builds in the background. The first message may wait for indexing and for ZeroGPU to attach a card (~1–3 minutes).

### Local check

```powershell
cd backend
.\.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:7860

# Mahabharata RAG Chat

Local web app that ports the Colab notebook (`Untitled67.ipynb`) into a FastAPI backend and a React chat UI. The corpus is `Mahabharat.txt`. Retrieval uses ChromaDB with `sentence-transformers/all-MiniLM-L6-v2`. Generation uses Groq (`openai/gpt-oss-120b`).

## Project layout

```
Project Mahabharat/
├── Mahabharat.txt              # source corpus
├── Untitled67.ipynb            # original Colab prototype
├── backend/
│   ├── requirements.txt
│   ├── .env.example
│   ├── app/
│   │   ├── main.py             # FastAPI: /chat and /health
│   │   ├── config.py
│   │   ├── schemas.py
│   │   └── rag/
│   │       ├── ingest.py       # read + chunk (1000 / 150)
│   │       ├── embeddings.py   # HuggingFace MiniLM
│   │       ├── store.py        # Chroma persist + index
│   │       └── chain.py        # retriever k=4 + Groq prompt
│   └── chroma_db/              # created on first run
└── frontend/
    ├── package.json
    ├── vite.config.js
    └── src/App.jsx
```

## Run locally

**1. Backend** (from the project root, PowerShell):

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# Edit .env and set GROQ_API_KEY
uvicorn app.main:app --reload --app-dir . --host 127.0.0.1 --port 8000
```

The first start downloads the embedding model and indexes the text into `backend/chroma_db`. Later starts reuse that index.

**2. Frontend** (second terminal):

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. Vite proxies `/chat` to FastAPI on port 8000.

## Voice chat

Use **Chrome or Edge** (live speech recognition is not available in Firefox/Safari).

- **Mic button** next to the text box: speak one question. The sage answers in the transcript and reads it aloud.
- **Voice chat** in the header: hands-free loop — listen → answer → speak → listen again. Click it again to stop.
- **Listen** on a sage reply: replay that answer.

Spoken replies use Microsoft **Ryan (UK)** — `en-GB-RyanNeural` — via Edge TTS on the backend. Install the extra package once:

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
pip install edge-tts
```

Then restart uvicorn. Allow microphone access when the browser asks. Live speech recognition still needs Chrome or Edge.

## API

`POST /chat` body: `{ "question": "..." }`  
Response: `{ "answer": "...", "sources": [{ "index": 1, "content": "..." }] }`

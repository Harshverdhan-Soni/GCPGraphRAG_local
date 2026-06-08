# GCP-GraphRAG — Complete Setup Guide
## New Workstation Configuration (Windows)

---

## What You Will Set Up

```
GCPGraphRAG/
├── gcp_graphrag/        ← Python backend (FastAPI server)
└── gcp_graphrag_ui/     ← React frontend (browser UI)
```

**Stack after setup:**
- **Embedding**: Sentence-Transformers (multilingual, 400MB)
- **Generation**: phi3:mini via Ollama (local LLM, 2.2GB)
- **Vector DB**: FAISS (local, no cloud needed)
- **Storage**: SQLite (local, no cloud needed)

---

## PHASE 1 — Install Prerequisites

### 1.1 Python 3.11+

1. Open Microsoft Store → search "Python 3.11" → Install
   *OR* download from https://www.python.org/downloads/
2. During installation — check ✅ **"Add Python to PATH"**
3. Verify in PowerShell:
   ```powershell
   python --version
   # Expected: Python 3.11.x or higher
   ```

---

### 1.2 Node.js 18+

1. Go to https://nodejs.org → Download **LTS version**
2. Run installer with default settings
3. Verify:
   ```powershell
   node --version    # Expected: v18.x or higher
   npm --version     # Expected: 9.x or higher
   ```

---

### 1.3 Git

1. Go to https://git-scm.com/download/win
2. Download and install with default settings
3. Verify:
   ```powershell
   git --version    # Expected: git version 2.x
   ```

---

### 1.4 Ollama (Local LLM Engine)

1. Go to https://ollama.com/download/windows
2. Download and run the installer
3. Ollama starts automatically in the system tray
4. Verify in PowerShell:
   ```powershell
   ollama --version    # Expected: ollama version 0.x
   ```

---

### 1.5 Tesseract OCR (for reading text from images)

> Skip if you don't have image files in your corpus

1. Go to: https://github.com/UB-Mannheim/tesseract/wiki
2. Download: `tesseract-ocr-w64-setup-5.x.x.exe`
3. Install to default path: `C:\Program Files\Tesseract-OCR\`
4. Verify:
   ```powershell
   & "C:\Program Files\Tesseract-OCR\tesseract.exe" --version
   # Expected: tesseract 5.x.x
   ```

---

## PHASE 2 — Clone the Repository

```powershell
# Navigate to where you want the project (e.g. D:\Projects)
cd D:\Projects

# Clone
git clone https://github.com/Harshverdhan-Soni/GCPGraphRAG.git

# Enter the project
cd GCPGraphRAG

# Verify structure
ls
# Should show: gcp_graphrag/  gcp_graphrag_ui/  README.md  SETUP.md  LICENSE
```

---

## PHASE 3 — Set Up Python Backend

### 3.1 Create Virtual Environment

```powershell
cd gcp_graphrag

# Create virtual environment
python -m venv venv

# Activate it
venv\Scripts\activate

# You should see (venv) prefix in your prompt:
# (venv) PS D:\Projects\GCPGraphRAG\gcp_graphrag>
```

> **Important:** Always activate the venv before running the server!

---

### 3.2 Install Python Dependencies

```powershell
# Make sure venv is active (see (venv) prefix)
pip install -r requirements.txt
```

This installs (~5-10 minutes depending on internet speed):
- FastAPI + Uvicorn (web server)
- Sentence-Transformers (embedding model)
- FAISS (vector search)
- Watchdog (file system watcher)
- PyPDF, python-docx (document reading)
- Pytesseract (OCR)
- And more...

---

### 3.3 Download the Embedding Model

Run once to cache the model (~420MB download):

```powershell
# Make sure venv is active
python -c "
from sentence_transformers import SentenceTransformer
print('Downloading embedding model...')
model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')
print('Done! Model cached successfully.')
"
```

Expected output:
```
Downloading embedding model...
Done! Model cached successfully.
```

---

### 3.4 Download the LLM Model

Choose based on your RAM:

```powershell
# Check your available RAM first
Get-CimInstance Win32_OperatingSystem | Select-Object `
  @{N='Total GB';E={[math]::Round($_.TotalVisibleMemorySize/1MB,1)}}, `
  @{N='Free GB';E={[math]::Round($_.FreePhysicalMemory/1MB,1)}}
```

| Total RAM | Recommended Model | Command |
|-----------|------------------|---------|
| 16 GB+    | phi3:mini (best) | `ollama pull phi3:mini` |
| 8 GB      | phi3:mini (close apps first) | `ollama pull phi3:mini` |
| 4–6 GB    | tinyllama (lightweight) | `ollama pull tinyllama` |

```powershell
# Run your chosen command (downloads in background)
ollama pull phi3:mini
# OR
ollama pull tinyllama
```

---

### 3.5 Allow PowerShell Scripts (one-time)

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
# Type Y and press Enter when prompted
```

---

## PHASE 4 — Set Up React Frontend

```powershell
# Open a NEW PowerShell window (keep backend terminal open later)
cd D:\Projects\GCPGraphRAG\gcp_graphrag_ui

# Install JavaScript dependencies (~2-5 minutes)
npm install

# Verify installation
ls node_modules | Measure-Object
# Should show hundreds of modules
```

---

## PHASE 5 — Start the Application

### 5.1 Start Backend (Terminal 1)

```powershell
# Terminal 1
cd D:\Projects\GCPGraphRAG\gcp_graphrag

# Activate virtual environment
venv\Scripts\activate

# Start server
powershell -ExecutionPolicy Bypass -File .\start_server.ps1
```

**Wait for this output:**
```
Starting GCP-GraphRAG server...
  Embedding  : Sentence-Transformers [cached, offline]
  Generation : phi3:mini via Ollama
  Ollama     : running

API  : http://localhost:8000
UI   : http://localhost:3000
Docs : http://localhost:8000/docs

INFO: Uvicorn running on http://127.0.0.1:8000
```

---

### 5.2 Start Frontend (Terminal 2)

```powershell
# Terminal 2 — new PowerShell window
cd D:\Projects\GCPGraphRAG\gcp_graphrag_ui
npm start
```

**Wait for:**
```
Compiled successfully!
You can now view gcp-graphrag-ui in the browser.
  Local: http://localhost:3000
```

Browser should open automatically at **http://localhost:3000**

---

## PHASE 6 — Verify Everything Works

### 6.1 Check the UI

You should see:
- ✅ Green dot in header (API connected)
- ✅ Model selector in sidebar showing "Sentence-Transformers" and "TinyLlama / Phi3 Mini"
- ✅ Ingest monitor shows 0/0

### 6.2 Load Demo Corpus

1. Click **"⊞ Corpus 0"** in the header
2. Click **"↺ Load Demo Corpus"**
3. Close the modal
4. Wait for Ingest bar to show 8/8

### 6.3 Run a Test Query

Type in the query box:
```
What are drone regulations in India?
```

Click **▶ Run**

**Expected:**
- Progress bar moves through stages (Embed → Retrieve → Graph → GAT → Prune → Generate)
- Evidence chunks appear with relevance scores
- Generated response appears (not "stub response")

---

## PHASE 7 — Add Your Own Documents

### 7.1 Auto-ingest (Recommended)

Simply copy files to the watch folder — they embed automatically:

```powershell
# The watch folder (created automatically on first server start)
D:\Projects\GCPGraphRAG\gcp_graphrag\corpus\files\

# Supported formats:
# Text:  .pdf .docx .txt .md .html .csv .json
# Image: .jpg .jpeg .png .webp .gif .bmp
# Audio: .mp3 .wav .m4a .ogg .flac
```

Watch the **INGEST** counter in the header update in real-time.

### 7.2 Upload via UI

1. Click **"⊞ Corpus"**
2. Click **"UPLOAD FILES"** tab
3. Drag & drop files or click to browse
4. Set source name and language
5. Click **"⬆ Upload N file(s) & Index"**

---

## PHASE 8 — Configure Model Preset

### 8.1 Switch Preset in UI

In the sidebar under **"Quick Presets"**:
- Click **"⚡ Balanced"** → sentence-transformers + phi3:mini (~6GB)
- Click **"🇮🇳 Indian"** → MuRIL + tinyllama (~4GB) — for Hindi/Tamil
- Click **"🪶 Lightweight"** → sentence-transformers + tinyllama (~3GB)

### 8.2 Change Default Model

Edit `start_server.ps1` line 22:
```powershell
$env:OLLAMA_MODEL = "phi3:mini"   # change to tinyllama, mistral, llama3
```

---

## Every Day Usage

### Start the Application

```powershell
# Terminal 1 — Backend
cd D:\Projects\GCPGraphRAG\gcp_graphrag
venv\Scripts\activate
powershell -ExecutionPolicy Bypass -File .\start_server.ps1

# Terminal 2 — Frontend
cd D:\Projects\GCPGraphRAG\gcp_graphrag_ui
npm start
```

### Stop the Application

```powershell
# In both terminals press:
Ctrl + C
```

---

## Troubleshooting

### ❌ "venv is not activated" — No (venv) prefix

```powershell
cd D:\Projects\GCPGraphRAG\gcp_graphrag
venv\Scripts\activate
```

---

### ❌ "Cannot find module server" — Wrong directory

```powershell
# Make sure you are INSIDE gcp_graphrag, not GCPGraphRAG
cd D:\Projects\GCPGraphRAG\gcp_graphrag
```

---

### ❌ "model requires more system memory"

phi3:mini needs 5GB free RAM. Either:
1. Close Chrome, VS Code, and all other apps
2. Or switch to tinyllama:
   ```powershell
   # Edit start_server.ps1 line 22:
   $env:OLLAMA_MODEL = "tinyllama"
   ```

---

### ❌ Red dot in UI (API not connected)

Backend not running. Start it:
```powershell
cd D:\Projects\GCPGraphRAG\gcp_graphrag
venv\Scripts\activate
powershell -ExecutionPolicy Bypass -File .\start_server.ps1
```

---

### ❌ Getting old/wrong answers

FAISS index is stale. Rebuild it:
1. Open Corpus Manager (click "⊞ Corpus")
2. Click **"⟳ Rebuild Index"**

---

### ❌ Stub response (chunks but no LLM answer)

Ollama timed out or model not loaded:
```powershell
# Check Ollama is running
ollama list
# Should show phi3:mini or tinyllama

# If not, pull again
ollama pull phi3:mini
```

---

### ❌ Hindi query gets English response

1. Check language dropdown shows "hi" (auto-detected when you type Hindi)
2. tinyllama is English-only — switch to phi3:mini for Hindi responses

---

### ❌ Image content shows as binary/hex

Re-ingest the image after updating `corpus/ingest.py`:
1. Delete old image chunk from Corpus Manager
2. Re-upload the image — OCR will extract text automatically

---

## Quick Reference Card

| Task | Command |
|------|---------|
| Activate venv | `venv\Scripts\activate` |
| Start backend | `powershell -ExecutionPolicy Bypass -File .\start_server.ps1` |
| Start frontend | `npm start` (in gcp_graphrag_ui/) |
| Pull new model | `ollama pull phi3:mini` |
| Check RAM | `Get-CimInstance Win32_OperatingSystem \| Select TotalVisibleMemorySize,FreePhysicalMemory` |
| Rebuild index | Corpus Manager → ⟳ Rebuild Index |
| Wipe corpus | `del corpus\data\corpus.db`, `del corpus\data\*.npy`, `del corpus\data\*.index` |
| View API docs | http://localhost:8000/docs |
| View UI | http://localhost:3000 |

---

## Model RAM Reference

| Model | Size | RAM Needed | Pull Command |
|-------|------|-----------|--------------|
| tinyllama | 637 MB | 2 GB | `ollama pull tinyllama` |
| phi3:mini | 2.2 GB | 5 GB | `ollama pull phi3:mini` |
| phi3 | 2.7 GB | 5.5 GB | `ollama pull phi3` |
| mistral | 4.1 GB | 6 GB | `ollama pull mistral` |
| llama3 | 4.7 GB | 8 GB | `ollama pull llama3` |
| gemma2 | 5.5 GB | 8 GB | `ollama pull gemma2` |

---

*GCP-GraphRAG v2.0 — Harshverdhan Soni, 2025*
*Repository: https://github.com/Harshverdhan-Soni/GCPGraphRAG*

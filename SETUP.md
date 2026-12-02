# Barangay Assistant: Web Front End Setup

A browser chat interface (dark, monospace, coral accent, in the style of the Odysseus screenshot)
for your `lgu_assistantv1.py` RAG engine. Your engine code is **not modified**. `server.py` imports it
and serves the page.

```
Browser  <--->  server.py (Flask)  <--->  lgu_assistantv1.py  <--->  Ollama (gemma3:4b)
 static/*        :8000                     PDFs + embeddings          :11434
```

## What is in this package

| File | Purpose |
|---|---|
| `server.py` | Flask server. Loads your engine in the background and streams answers to the page. |
| `static/index.html`, `style.css`, `app.js` | The front end. No libraries, no CDN, works offline. |
| `requirements.txt` | Python packages for the engine and the server. |
| `run.bat` / `run.sh` | One-click launchers (create the venv, install, start). |

**Put all of these inside your `INTSYS1-AI-Chat` folder**, next to `lgu_assistantv1.py`:

```
INTSYS1-AI-Chat/
├── lgu_assistantv1.py
├── barangay-rag-knowledge-base/
├── server.py            <- new
├── requirements.txt     <- new
├── run.bat, run.sh      <- new
└── static/              <- new
    ├── index.html
    ├── style.css
    └── app.js
```

---

## Windows 10/11

### 1. Install Python 3.12
1. Download **Python 3.12.x** from <https://www.python.org/downloads/windows/>.
2. In the installer, tick **"Add python.exe to PATH"**, then click *Install Now*.
3. Check in a new PowerShell window: `py -3.12 --version`

> Use 3.12 (the version your `test_kb_accuracy.py` already uses). Newer versions sometimes lack
> prebuilt `torch` wheels.

### 2. Install Ollama and download the model
1. Install Ollama from <https://ollama.com/download/windows>. It starts in the system tray.
2. In PowerShell:
   ```powershell
   ollama pull gemma3:4b
   ollama list
   ```
   `gemma3:4b` must appear in the list.

### 3. Copy the front-end files
Extract the zip **into** the `INTSYS1-AI-Chat` folder (so `server.py` sits next to `lgu_assistantv1.py`).

### 4a. Easiest: double-click `run.bat`
The first run creates `.venv`, installs the packages (several minutes), starts the server and opens
your browser at <http://127.0.0.1:8000>.

### 4b. Manual (PowerShell, from inside the project folder)
```powershell
cd C:\path\to\INTSYS1-AI-Chat
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python server.py
```
Then open <http://127.0.0.1:8000>.

If `Activate.ps1` says *"running scripts is disabled"*, run this once and retry:
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```
(or skip activation and call `.venv\Scripts\python.exe server.py` directly).

---

## Arch Linux

### 1. Install system packages
```bash
sudo pacman -Syu
sudo pacman -S python python-pip unzip
```

### 2. Install Ollama and download the model
```bash
sudo pacman -S ollama            # CPU
# sudo pacman -S ollama-cuda     # NVIDIA GPU instead
# sudo pacman -S ollama-rocm     # AMD GPU instead

sudo systemctl enable --now ollama
systemctl status ollama          # should say "active (running)"

ollama pull gemma3:4b
ollama list
```

### 3. Copy the front-end files
```bash
cd ~/path/to/INTSYS1-AI-Chat
unzip -o ~/Downloads/barangay-frontend.zip
```

### 4a. Easiest
```bash
./run.sh
```
(If it says permission denied: `chmod +x run.sh`.) The first run creates `.venv`, installs packages,
starts the server and tries to open your browser at <http://127.0.0.1:8000>.

### 4b. Manual
```bash
cd ~/path/to/INTSYS1-AI-Chat
python -m venv .venv
source .venv/bin/activate          # fish shell: source .venv/bin/activate.fish
python -m pip install --upgrade pip
pip install -r requirements.txt
python server.py
```

**Optional, saves about 2 GB of disk:** on Linux, `pip` downloads the CUDA build of PyTorch by default.
The embedding model here is tiny and runs fine on CPU, so install the CPU build first:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```
(Ollama uses its own GPU support. This only affects the embedding step.)

---

## First start: what you will see

1. The terminal prints `Open in your browser : http://127.0.0.1:8000`.
2. The page opens at once and shows **"Loading knowledge base..."** while the engine reads the PDFs and
   builds embeddings. The **first run downloads `BAAI/bge-small-en-v1.5`** (about 130 MB), so you need
   internet once. It is cached afterwards.
3. The status pill turns green: **"Online - N files, N records"**. Ask a question.

If the pill says **"Ollama is not running"** or **"Model gemma3:4b not installed"**, fix that (see
Troubleshooting). The page rechecks every few seconds, so no refresh is needed.

---

## Using the interface

| Feature | How |
|---|---|
| Ask | Type and press **Enter** (Shift+Enter = new line). |
| Quick questions | Sidebar **Quick Ask**, hero chips, or the **^** button by the input. |
| Follow-ups | "what about the treasurer?" works. Your engine's follow-up rewriting is used, and the page shows *Understood as:*. |
| Sources | Chips under each answer open the PDF/text file the answer came from. **Sources / Hidden** toggles them. |
| Chats | Saved in **this browser** (localStorage). Search with **Ctrl+K**, delete with the trash icon. |
| Sidebar | **Ctrl+B** toggles it. On phones it is a slide-in drawer. |
| Theme | Sidebar, bottom: dark / light. |
| Type `new` | Same as your terminal version: forgets earlier questions in that chat. |

Answers can take **10-90 seconds** depending on your CPU/GPU (the page shows a live timer). Only one
question is processed at a time. Extra visitors wait in line.

---

## Let phones / other PCs on the same Wi-Fi use it

Start the server on all network interfaces:

```powershell
# Windows PowerShell
$env:BARANGAY_HOST="0.0.0.0"; python server.py
```
```bash
# Arch
BARANGAY_HOST=0.0.0.0 ./run.sh
```
The terminal prints a line like `Other devices (LAN) : http://192.168.1.23:8000`. Open that address on
the other device.

- **Windows:** when Windows Firewall asks, allow **Private networks**.
- **Arch:** if you run a firewall, open the port, e.g. `sudo ufw allow 8000/tcp` or
  `sudo firewall-cmd --add-port=8000/tcp`.

Only do this on a network you trust. There is no login.

---

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `BARANGAY_HOST` | `127.0.0.1` | `0.0.0.0` = reachable from other devices |
| `BARANGAY_PORT` | `8000` | Web port |
| `LGU_LLM_MODEL` | `gemma3:4b` | Read by `lgu_assistantv1.py` (e.g. `llama3:8b`) |
| `LGU_NUM_CTX` | `10240` | Read by `lgu_assistantv1.py` |
| `LGU_NUM_GPU` | unset | `0` = CPU only (read by `lgu_assistantv1.py`) |

Windows PowerShell: `$env:LGU_LLM_MODEL="llama3:8b"; python server.py`
Arch: `LGU_LLM_MODEL=llama3:8b ./run.sh`

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| Pill: **Ollama is not running** | Windows: start *Ollama* from the Start menu. Arch: `sudo systemctl start ollama`. |
| Pill: **Model gemma3:4b not installed** | `ollama pull gemma3:4b` |
| Pill stuck on **Loading knowledge base...** | Watch the terminal. First run needs internet to download the embedding model. |
| Pill: **Failed to load** | Read the traceback in the terminal. Usually a missing package: `pip install -r requirements.txt` |
| `ModuleNotFoundError: lgu_assistantv1` | `server.py` is not in the same folder as `lgu_assistantv1.py`. |
| `pip install` fails on `torch` / Python 3.13+ | Use Python 3.12. On Arch: `sudo pacman -S uv`, then `uv venv --python 3.12 .venv`, `source .venv/bin/activate`, `uv pip install -r requirements.txt`. On Windows: install 3.12 and recreate `.venv` with `py -3.12`. |
| `Address already in use` | Another program uses port 8000. Start with `BARANGAY_PORT=8001` (Windows: `$env:BARANGAY_PORT="8001"`). |
| Answers are very slow | Normal on CPU. Try `ollama ps` to see whether the GPU is used. Smaller `LGU_NUM_CTX` is faster but may cut the prompt (see the comment in `lgu_assistantv1.py`). |
| Chat history vanished | It lives in the browser. A different browser, device or "clear site data" starts empty. |
| Page looks old after editing CSS/JS | Hard refresh: **Ctrl+Shift+R**. |

---

## Customising

- **Colours / fonts:** the tokens at the top of `static/style.css` (`--accent`, `--bg`, `--side`, ...).
  Light theme is the `[data-theme="light"]` block.
- **Name, tagline, footer note:** `static/index.html` (search for "Barangay Assistant").
- **Quick-ask questions:** the `QUICK` array near the top of `static/app.js`. Add one object per
  question: `{ icon, label, q }`. Keep them to questions your knowledge base can answer (see `TESTS` in
  `test_kb_accuracy.py`).
- **Add knowledge:** drop new files into `barangay-rag-knowledge-base/` and restart `server.py`.

Your terminal version still works exactly as before: `python lgu_assistantv1.py`.

> `server.py` uses Flask's built-in server. That is fine for a class demo or a single barangay-hall PC.
> For heavier public use, put it behind a proper production setup.

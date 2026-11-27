# Local demo guide

From the repository root on Windows:

```powershell
python -m pip install -e ".[dev,retrieval,ui]"
python -m pytest tests -q
python debug_p3.py
python -m uvicorn src.api.main:app --reload --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
python -m streamlit run src\ui\streamlit_app.py
```

The dashboard opens at `http://127.0.0.1:8501`. It uses the existing FastAPI
chat service and keeps the prototype in DEMO/MOCK MODE: retrieval and source
metadata are real local results, while answer generation and claim scoring are
deterministic demo components. The clinical workspace has Home, Health Chat,
Knowledge Sources, Conversation History, and Settings sections. Settings offer
Light, Dark, and System appearance plus English, हिन्दी, and Roman Hinglish UI
labels. Preferences and conversation history are Streamlit-session scoped, not
saved to a database. System appearance follows the browser/OS color preference.
Choose English, हिन्दी, or Roman Hinglish from the language selector in the
sidebar; English is the default. The preference controls all localized UI text,
fixed greetings/abstentions/disclaimers, and response framing. The demo does
not translate retrieved medical excerpts, so cited evidence remains
in its recorded English wording. This is not full medical-answer translation.
The Home page includes a procedural WebGL anatomical explorer: drag or touch
to rotate, scroll or use zoom buttons, and select a region for general
educational context and a suggested question. Front/side view, rotation pause,
and reset controls are available. The model is generated from local geometric
primitives (no downloaded model or third-party runtime CDN) and is illustrative
only; it does not scan, measure, or diagnose. Browsers without WebGL show a
fallback message.

The Knowledge Sources page reads `/sources`, which groups real records from
`kb/chunks.jsonl`; it does not list uploaded-but-unindexed files. A confirmed
conversation clear removes the browser-session conversation and asks the API to
forget its in-memory patient ledger. The API ledger itself is lost if the API
process restarts.

The query pipeline accepts and detects English, Hindi, and Roman Hinglish. The
selected response language is sent to the API; the deterministic demo keeps
retrieved medical excerpts in English and localizes only fixed guidance and
response framing. Source titles, citations, and provenance stay in their
recorded form. Do not interpret the anatomical explorer or its scan-line
animation as a diagnostic scan.

Suggested checks:

- Supported: `What home care is mentioned for a cough?`
- Roman Hinglish: `Mujhe khansi hai, ghar par kya kar sakta hoon?`
- Unsupported: `How does a warp-drive engine work?`
- Meaningless input: `ttt`

The UI should show citations only from real chunks attached to supported KB
responses and a visible safe abstention for unsupported or meaningless input.
The default site is DEMO/MOCK MODE for generation and claim scoring; retrieval is
local. Try the Settings page in both themes, each language mode, and use
Conversation History to reopen or clear the current session's conversations.

Optional PDF/FAISS support is not needed for the default demo:

```powershell
python -m pip install -e ".[pdf]"
```

Only PDFs with reviewed provenance should be converted into trusted chunks. Do not put private patient documents or secrets in the repository.

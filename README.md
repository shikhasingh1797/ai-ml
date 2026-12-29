# ShopEasy customer support agent

FastAPI service for policy questions, order tracking and return requests. The evaluation date defaults to 20 December 2026.

**Data scope** — The five existing orders are demonstration records. The Markdown files contain the supplied assignment rules. Standard shipping takes 3–5 business days. Express shipping costs ₹99. Warranty excludes water and physical damage.

## Run locally

Use Python 3.11 (tested) or 3.12. From the project directory in PowerShell run the following on a fresh checkout.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
.\.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
.\.venv\Scripts\python.exe -m uvicorn app.main:app
```

The model download needs internet once. The service loads cached weights only. It also accepts a local model directory at `.cache/MiniLM`. If neither is available, it searches the policy text.

For an existing installation, skip environment creation and model download. Run the last command only if the server is stopped.

Edit the private `.env` file to enable Gemini with LOCAL_ONLY=false and GOOGLE_API_KEY. Set GEMINI_MODEL to a model available to your account. Leave the key blank or set LOCAL_ONLY=true to avoid sending messages to Gemini. ASSIGNMENT_DATE accepts YYYY-MM-DD. Restart after changing configuration or policies.

## API

Wait for Uvicorn to report startup complete. Loading PyTorch and initializing the index can take several minutes on a cold machine. Open http://127.0.0.1:8000/docs for interactive documentation. GET /health reports service status and whether the FAISS index is ready.

POST /chat accepts a session_id (1–128 characters) and message (1–2000 characters). Keep the same session ID for follow-ups.

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/chat -ContentType application/json -Body '{"session_id":"session123","message":"Where is my order ORD1002?"}'
```

```json
{
  "answer": "ORD1002 — Running shoes (₹2400) was shipped.",
  "session_id": "session123",
  "tools_used": ["get_order_details"],
  "sources_used": []
}
```

Invalid input returns 422. Missing order IDs and business rejections are normal chat responses. Unexpected storage or workflow failures return 503.

## Architecture

```text
FastAPI → session lock → LangGraph route (Gemini proposal + local rules)
                           ├─ clarification / decline
                           ├─ order lookup → orders.json
                           └─ policy search ← optional order lookup
                                  ├─ grounded excerpts + source
                                  └─ eligibility → question / rejection / returns.json
```

LangChain splits each Markdown file at section headings. MiniLM encodes the chunks and question as normalized vectors. FAISS ranks them by inner product, equivalent to cosine similarity here. The service rebuilds the small index once per process and writes vectorstore/policies.faiss. Topic and section filtering keep unrelated terms out. If encoding or search fails, word overlap ranks the same passages. Gemini receives the retrieved text for policy answers. The service checks the returned passages against the originals and falls back to source text on a mismatch.

Gemini receives function declarations and proposes a function name. LangGraph routes the turn using that proposal and explicit customer intent. Python supplies order IDs and conditions from the session and executes tools. The model has no direct write access. Missing credentials, timeouts and quota errors leave the local rules active.

## Returns and memory

Delivery is day zero. Day 7 for electronics and day 15 for clothing and footwear are included. Electronics require both unused condition and original packaging. Clothing and footwear require attached tags. Accessories below ₹500 fail. For delivered accessories costing ₹500 or more the brief gives no additional restriction. Cancelled, undelivered and future-dated deliveries fail. Refunds go to the original payment method within 5–7 business days after pickup.

The agent asks one condition question at a time and collects a reason. Try “I want to return ORD1001, the earbuds don't fit well”, then “yes” twice. The tool rechecks eligibility, locks the file, checks duplicates and replaces the JSON atomically. This example writes a real local record.

A session stores the order ID, policy topic, pending question, reason and condition responses. Changing orders clears the previous item's details. A per-session lock serializes turns. Run a single worker because memory lives in the process and resets on restart.

## Tests

```powershell
$env:PYTHONUTF8='1'
.\.venv\Scripts\python.exe -m pytest -qs --tb=short
```

The first ten cases match the assignment questions. Additional tests cover API documentation, input errors, session isolation, eligibility boundaries, persisted return fields, unique IDs, duplicates and policy details. No paid API key is required. There is no OpenAI dependency.

See [captured output](outputs/test_results.txt). Tests use temporary order and return files, a fixed date, local responses and a simulated Gemini SDK call. The FAISS check skips if the model cannot load. A live Gemini request requires a valid account and quota.

## Limits and next steps

This is a local demonstration. Session IDs do not authenticate customers. Add identity and order ownership checks before deployment. Move records to a transactional database and use shared session storage with expiry for multiple workers. The local parser handles common English phrases and can miss ambiguous wording. Extend it with reviewed conversation examples. Keep customer records and real test transcripts out of Git.

## Interview notes

- **What is RAG?** Retrieval-augmented generation finds relevant document sections before asking a model to answer. Here the response also names the Markdown file.
- **What is an embedding?** A numeric representation of meaning. MiniLM maps each passage to 384 numbers so similar questions and passages can be compared.
- **Why FAISS?** It provides fast local vector search. Exact search is easy to verify for eight small sections.
- **Why LangGraph?** It makes the route, optional lookup and retrieval steps explicit and testable.
- **How does function calling work?** Gemini returns a structured function choice. The router checks the user's intent and selects the Python path. Only validated returns reach the write tool.
- **Why FastAPI?** Pydantic validates requests and responses, and FastAPI generates an interactive API reference.
- **How does memory resolve “it”?** The session supplies the previous order ID when the new message omits it.
- **How do you prevent incorrect returns?** Compute elapsed days from delivery, enforce category rules and ask for missing facts. A negative condition blocks the return.
- **What if Gemini goes offline?** Local routing and extractive policy answers still work. Order and eligibility calculations use Python in both modes.
- **How do you prevent duplicate writes?** Check the order ID while holding a file lock, then replace the file before releasing it.
- **How would you measure retrieval quality?** Label relevant sections for paraphrased questions and measure how often the correct section appears among the top results. Test citation accuracy separately.

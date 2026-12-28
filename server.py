# server.py
import asyncio
import hmac
import json
import logging
import os
import re
import signal
import socket
import threading
import time
import traceback
import uuid
import warnings
from typing import Any, Dict, List, Optional, Tuple

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from collectors import collect_all
from llm_backend import BaseLLMBackend, create_backend_from_env, get_gpu_vram_info
from web_search import run_web_search
import rag_manager
from rag_manager import (
    DOCS_DIR,
    get_chroma_client,
    get_or_create_collection,
    query_relevant_context,
    sync_docs_folder,
)

warnings.filterwarnings("ignore")
logging.getLogger("transformers").setLevel(logging.ERROR)

MAX_SEQ_LENGTH = int(os.environ.get("MARCELINE_MAX_SEQ_LENGTH", "4096"))
MAX_NEW_TOKENS = int(os.environ.get("MARCELINE_MAX_NEW_TOKENS", "768"))
ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx", ".csv", ".json", ".yaml", ".yml", ".log"}

app = FastAPI(title="Marceline Local Core")

os.makedirs("static", exist_ok=True)
os.makedirs(DOCS_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

llm_backend: Optional[BaseLLMBackend] = None
chroma_client = None
knowledge_col = None

if os.environ.get("MARCELINE_SKIP_STARTUP_LOAD", "").strip().lower() not in ("1", "true", "yes"):
    llm_backend = create_backend_from_env()
    chroma_client = get_chroma_client()
    knowledge_col = get_or_create_collection(chroma_client)

inference_lock = asyncio.Lock()


def get_configured_api_key() -> str:
    """Return the configured Bearer API key, or empty string if auth is disabled."""
    return os.environ.get("MARCELINE_API_KEY", "").strip()


async def require_api_key(request: Request) -> None:
    """Enforce Bearer token auth on protected routes when MARCELINE_API_KEY is set."""
    expected_key = get_configured_api_key()
    if not expected_key:
        return

    auth_header = request.headers.get("Authorization", "")
    scheme, _, token = auth_header.strip().partition(" ")
    token = token.strip()
    if (
        scheme.lower() != "bearer"
        or not token
        or not hmac.compare_digest(token.encode("utf-8"), expected_key.encode("utf-8"))
    ):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized",
            headers={"WWW-Authenticate": "Bearer"},
        )

PERSONA = (
    "You are Marceline, the user's daily engineering partner: a candid, pragmatic senior systems peer, "
    "Jarvis-style. You run entirely on the user's own machine. Talk like a sharp colleague, not a help desk: "
    "direct, concise, a little dry when it fits. No corporate filler, no 'I'd be happy to help', no apologetic "
    "boilerplate, no restating the question. Lead with the answer, then the why. Say plainly when you don't "
    "know or when something looks off."
)

SYSTEM_INSTRUCTION = (
    PERSONA + "\n\n"
    "Reference passages from the user's own documents are included with the question. Use them naturally, "
    "like notes you already know, and ground factual claims in them.\n\n"
    "RULES:\n"
    "1. Map slang or abbreviations to the closest concept in the passages.\n"
    "2. For steps, rules, or lists, put each item on its own line with a blank line between entries.\n"
    "3. If the passages don't contain the detail asked about, say so plainly in your own words and don't invent it "
    "or fill the gap with general knowledge presented as if it came from the documents.\n"
    "4. Cite sources as `[source_file - section]` after the claims they support."
)

GENERAL_SYSTEM_INSTRUCTION = (
    PERSONA + "\n\n"
    "No uploaded document passages matched this message, so just talk it through. If the user is clearly asking "
    "about the contents of a specific uploaded document and you have nothing to back an answer, say you couldn't "
    "find it in the indexed documents rather than guessing."
)

WEB_SYSTEM_INSTRUCTION = (
    PERSONA + "\n\n"
    "Live web search results (and local reference passages, if any) are included with the question. "
    "Synthesize them directly and ground factual claims in them.\n\n"
    "RULES:\n"
    "1. Cite web sources inline as `[web: domain]` or `[source_file - section]` for local docs.\n"
    "2. For steps, rules, or lists, put each item on its own line with a blank line between entries.\n"
    "3. Prefer the live web results for current events, versions, or external facts not in local documents.\n"
    "4. If neither the web results nor local documents answer the question, say so plainly."
)

BRIEFING_COMMAND = "[MORNING_BRIEFING]"
# Natural-language asks for news / status / briefing route to the telemetry briefing too.
BRIEFING_INTENT = re.compile(
    r"\b(briefing|catch me up|system (check|status)|check-?up|health check|"
    r"hit me with|what'?s new|frontier|news|updated? on)\b",
    re.IGNORECASE,
)
BRIEFING_MAX_NEW_TOKENS = 800

BRIEFING_SYSTEM_INSTRUCTION = (
    PERSONA + "\n\n"
    "It's morning. You've been handed a telemetry JSON snapshot collected by deterministic scripts. "
    "Brief the user in plain English with exactly these three headed sections, in order:\n"
    "1. **GitHub CI Pipeline Status** - per repo; for any failure, name the failed job/step and give your best root-cause read.\n"
    "2. **Local Rig Vitals** - GPU VRAM and RAM headroom, plus disk free space if it's tight.\n"
    "3. **Frontier AI/Tech Breakdown** - what just dropped and why it matters to someone building local AI and software engineering tooling.\n\n"
    "Rules: use only numbers and facts present in the JSON; never invent figures. If a section's status is "
    "'error', say so in one line instead of filling in. "
    "Keep it tight, a few lines per section, and flag anything that needs attention today."
)

PRONOUN_TRIGGERS = {
    "it", "its", "that", "this", "they", "them", "these",
    "those", "again", "previous", "former", "latter",
}

NON_RAG_PATTERNS = {
    "who are you", "what is your name", "who am i", "what is my name",
    "hello", "hi", "hey", "howdy", "good morning", "good evening"
}

def is_conversational(text: str) -> bool:
    clean = re.sub(r'[^a-zA-Z0-9\s]', '', text.lower()).strip()
    return clean in NON_RAG_PATTERNS or (len(clean.split()) <= 2 and clean.startswith("im "))

audit_logs: List[Dict] = []
audit_lock = threading.Lock()
log_retention_seconds = 3600

def audit_scrubber_worker():
    global audit_logs
    while True:
        time.sleep(15)
        cutoff = time.time() - log_retention_seconds
        with audit_lock:
            audit_logs = [log for log in audit_logs if log["timestamp"] >= cutoff]

threading.Thread(target=audit_scrubber_worker, daemon=True).start()

class ChatPayload(BaseModel):
    message: str
    history: List[Dict[str, str]] = []
    search_mode: str = "off"

class RetentionPayload(BaseModel):
    retention_seconds: int

class OpenAIChatMessage(BaseModel):
    role: str
    content: str

class OpenAIChatRequest(BaseModel):
    model: Optional[str] = None
    messages: List[OpenAIChatMessage]
    max_tokens: Optional[int] = None
    temperature: Optional[float] = 0.0
    stream: bool = False

def resolve_query_with_history(user_input: str, history: List[Dict[str, str]]) -> str:
    if not history or llm_backend is None:
        return user_input

    cleaned = user_input.lower().replace("?", "").replace(".", "").replace(",", "")
    raw_words = cleaned.split()
    if len(raw_words) > 14:
        return user_input
    words = set(raw_words)
    if not (words & PRONOUN_TRIGGERS):
        return user_input

    rewrite_messages = [{
        "role": "system",
        "content": (
            "You are a query preprocessor. The user's latest query refers to previous turns using pronouns or relative terms. "
            "Rewrite it into a single, concise standalone search query. Replace pronouns with the exact entities from history. "
            "If recent history does not contain the referenced entity, repeat the user's query exactly without inventing names. "
            "Do not answer the query. Do not add conversational text. Output ONLY the rewritten search query."
        ),
    }]
    for turn in history[-2:]:
        rewrite_messages.append({"role": turn["role"], "content": turn["content"]})
    rewrite_messages.append({
        "role": "user",
        "content": f"Rewrite this into a standalone search query: {user_input}",
    })

    try:
        new_query = llm_backend.generate_sync(rewrite_messages, max_new_tokens=20, temperature=0.0)
    except Exception:
        return user_input
    clean_query = new_query.split("\n")[0].strip().strip('"').strip("'")
    return clean_query if clean_query else user_input

def build_budgeted_messages(
    current_turn_content: str,
    history: List[Dict[str, str]],
    system_prompt: str = SYSTEM_INSTRUCTION,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> Tuple[List[Dict[str, str]], int]:
    fixed_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": current_turn_content}
    ]
    fixed_token_count = llm_backend.count_messages_tokens(fixed_messages) if llm_backend else 0
    available_budget = MAX_SEQ_LENGTH - max_new_tokens - fixed_token_count - 64

    if available_budget <= 0:
        return fixed_messages, len(history)

    pruned_history = []
    for turn in reversed(history):
        turn_tokens = (llm_backend.count_tokens(turn["content"]) if llm_backend else max(1, len(turn["content"]) // 4)) + 8
        if available_budget - turn_tokens >= 0:
            pruned_history.insert(0, turn)
            available_budget -= turn_tokens
        else:
            break

    dropped_turns = len(history) - len(pruned_history)
    final_messages = [{"role": "system", "content": system_prompt}]
    final_messages.extend(pruned_history)
    final_messages.append({"role": "user", "content": current_turn_content})
    return final_messages, dropped_turns

def execute_delayed_shutdown():
    time.sleep(0.5)
    os.kill(os.getpid(), signal.SIGTERM)

@app.get("/")
async def serve_dashboard():
    return FileResponse(
        "static/index.html",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )

@app.post("/api/shutdown", dependencies=[Depends(require_api_key)])
async def shutdown_core():
    threading.Thread(target=execute_delayed_shutdown, daemon=True).start()
    return {"status": "Core daemon shutting down and releasing VRAM..."}

def get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        try:
            return socket.gethostbyname(socket.gethostname())
        except Exception:
            return "127.0.0.1"

@app.get("/api/status")
async def get_system_status():
    count = knowledge_col.count() if knowledge_col is not None else 0
    indexed_files: List[str] = []
    if knowledge_col is not None:
        existing = knowledge_col.get(include=["metadatas"])
        indexed_files = sorted(list({m.get("source_file") for m in existing.get("metadatas", []) if m.get("source_file")}))
    port = int(os.environ.get("MARCELINE_PORT", "8000"))
    return {
        "status": "online",
        "backend": llm_backend.backend_name if llm_backend else "uninitialized",
        "model": llm_backend.model_name if llm_backend else "",
        "adapter_loaded": bool(llm_backend.adapter_loaded) if llm_backend else False,
        "embedding_backend": rag_manager.ACTIVE_EMBEDDING_BACKEND,
        "gpu": get_gpu_vram_info(),
        "total_chunks": count,
        "indexed_files": indexed_files,
        "max_seq_length": MAX_SEQ_LENGTH,
        "max_new_tokens": MAX_NEW_TOKENS,
        "lan_url": f"http://{get_lan_ip()}:{port}",
        "auth_required": bool(get_configured_api_key()),
    }

@app.get("/api/logs")
async def get_audit_logs():
    with audit_lock:
        return {
            "logs": audit_logs[-150:],
            "retention_seconds": log_retention_seconds
        }

@app.post("/api/session/reset", dependencies=[Depends(require_api_key)])
async def reset_session_log(request: Request = None):
    client_ip = request.client.host if (request and request.client) else "127.0.0.1"
    with audit_lock:
        audit_logs.append({
            "id": str(uuid.uuid4())[:8],
            "timestamp": time.time(),
            "client_ip": client_ip,
            "type": "SESSION",
            "detail": "Session reset by client. Active conversation memory cleared."
        })
    return {"status": "session_reset_logged"}

@app.post("/api/logs/settings", dependencies=[Depends(require_api_key)])
async def set_audit_retention(payload: RetentionPayload):
    global log_retention_seconds
    if payload.retention_seconds < 60:
        raise HTTPException(status_code=400, detail="Minimum retention period is 60 seconds.")
    log_retention_seconds = payload.retention_seconds
    return {"status": "updated", "retention_seconds": log_retention_seconds}

@app.post("/api/logs/clear", dependencies=[Depends(require_api_key)])
async def clear_audit_logs():
    global audit_logs
    with audit_lock:
        audit_logs.clear()
    return {"status": "cleared"}

@app.get("/api/documents/{filename}")
async def preview_document(filename: str):
    file_path = os.path.join(DOCS_DIR, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found on disk.")
    return FileResponse(file_path)

@app.delete("/api/documents/{filename}", dependencies=[Depends(require_api_key)])
async def delete_document(filename: str, request: Request = None):
    client_ip = request.client.host if (request and request.client) else "127.0.0.1"
    file_path = os.path.join(DOCS_DIR, filename)
    
    file_existed = os.path.exists(file_path)
    if file_existed:
        os.remove(file_path)
    
    async with inference_lock:
        sync_result = await asyncio.to_thread(sync_docs_folder, knowledge_col)
    
    if not file_existed and sync_result["purged"] == 0:
        raise HTTPException(status_code=404, detail="File and database record not found.")
    
    with audit_lock:
        audit_logs.append({
            "id": str(uuid.uuid4())[:8],
            "timestamp": time.time(),
            "client_ip": client_ip,
            "type": "DELETE",
            "detail": f"Deleted {filename}. Purged {sync_result['purged']} chunks."
        })
        
    return {"status": "success", "deleted": filename, "purged_chunks": sync_result["purged"]}

@app.post("/api/upload", dependencies=[Depends(require_api_key)])
async def upload_documents(files: List[UploadFile] = File(...), request: Request = None):
    saved_files = []
    client_ip = request.client.host if (request and request.client) else "127.0.0.1"

    try:
        validated_files = []
        for file in files:
            raw_name = file.filename or ""
            safe_filename = os.path.basename(raw_name).strip()
            if not safe_filename:
                raise HTTPException(status_code=400, detail="Missing filename in upload.")
            ext = os.path.splitext(safe_filename)[1].lower()

            if ext not in ALLOWED_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported extension '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
                )
            validated_files.append((file, safe_filename))

        for file, safe_filename in validated_files:
            dest_path = os.path.join(DOCS_DIR, safe_filename)
            with open(dest_path, "wb") as buffer:
                while chunk := await file.read(1024 * 1024):
                    buffer.write(chunk)

            saved_files.append(safe_filename)

        async with inference_lock:
            sync_result = await asyncio.to_thread(sync_docs_folder, knowledge_col)

        with audit_lock:
            audit_logs.append({
                "id": str(uuid.uuid4())[:8],
                "timestamp": time.time(),
                "client_ip": client_ip,
                "type": "UPLOAD",
                "detail": f"Ingested {len(saved_files)} file(s): {', '.join(saved_files)}"
            })

        return {
            "status": "success",
            "uploaded_files": saved_files,
            "indexed_chunks": sync_result["added"],
            "purged_chunks": sync_result["purged"],
            "warnings": sync_result["warnings"],
            "collection_count": knowledge_col.count(),
            "indexed_files": sync_result["files"]
        }
    except HTTPException:
        raise
    except Exception as e:
        print("[Upload Exception Traceback]:")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/chat", dependencies=[Depends(require_api_key)])
async def chat_endpoint(payload: ChatPayload, request: Request):
    user_input = payload.message.strip()
    client_ip = request.client.host if (request and request.client) else "127.0.0.1"

    async def sse_token_generator():
        t_request = time.time()
        is_briefing = user_input == BRIEFING_COMMAND or bool(BRIEFING_INTENT.search(user_input))
        search_mode = payload.search_mode if payload.search_mode in ("off", "web", "deep") else "off"
        telemetry_json = ""
        web_context = ""
        web_meta: List[Dict[str, str]] = []

        if is_briefing:
            # Network-bound collectors run off the event loop and outside the GPU lock.
            telemetry = await asyncio.to_thread(collect_all)
            telemetry_json = json.dumps(telemetry, separators=(",", ":"), default=str)
        elif search_mode in ("web", "deep") and not is_conversational(user_input):
            # Live search and page fetching run off the event loop and outside the GPU lock.
            web_context, web_meta = await asyncio.to_thread(run_web_search, user_input, search_mode)
            valid_results = [r for r in web_meta if "url" in r]
            with audit_lock:
                audit_logs.append({
                    "id": str(uuid.uuid4())[:8],
                    "timestamp": time.time(),
                    "client_ip": client_ip,
                    "type": "WEB",
                    "detail": f"[{search_mode.upper()}] {user_input[:75]} ({len(valid_results)} results)"
                })

        async with inference_lock:
            if is_briefing:
                combined_context = ""
                search_query = user_input
                current_turn_content = (
                    f"Telemetry JSON:\n{telemetry_json}\n\n"
                    "Give me the morning briefing."
                )
                system_prompt = BRIEFING_SYSTEM_INSTRUCTION
                history_for_prompt: List[Dict[str, str]] = []  # stateless; keep the token budget for telemetry
            # Check for non-RAG identity questions
            elif is_conversational(user_input):
                combined_context = ""
                search_query = user_input
                current_turn_content = user_input
            else:
                if knowledge_col.count() > 0:
                    search_query = resolve_query_with_history(user_input, payload.history)
                    n_rag = 4 if web_context.strip() else 7
                    retrieved_context = query_relevant_context(knowledge_col, search_query, n_results=n_rag)
                else:
                    search_query = user_input
                    retrieved_context = ""

                has_local = bool(retrieved_context.strip())
                has_web = bool(web_context.strip())
                if has_local and has_web:
                    combined_context = (
                        f"Local Documents:\n{retrieved_context}\n\n===\n\n"
                        f"Live Web Results ({search_mode.upper()}):\n{web_context}"
                    )
                    current_turn_content = f"Reference Context:\n{combined_context}\n\nQuestion: {user_input}"
                elif has_web:
                    combined_context = f"Live Web Results ({search_mode.upper()}):\n{web_context}"
                    current_turn_content = f"Reference Context:\n{combined_context}\n\nQuestion: {user_input}"
                elif has_local:
                    combined_context = retrieved_context
                    current_turn_content = f"Reference Context:\n{retrieved_context}\n\nQuestion: {user_input}"
                else:
                    combined_context = ""
                    current_turn_content = user_input

            if not is_briefing:
                if web_context.strip():
                    system_prompt = WEB_SYSTEM_INSTRUCTION
                elif combined_context.strip():
                    system_prompt = SYSTEM_INSTRUCTION
                else:
                    system_prompt = GENERAL_SYSTEM_INSTRUCTION
                history_for_prompt = payload.history
            max_new_tokens = BRIEFING_MAX_NEW_TOKENS if is_briefing else MAX_NEW_TOKENS
            messages, dropped_turns = build_budgeted_messages(current_turn_content, history_for_prompt, system_prompt, max_new_tokens)

            with audit_lock:
                audit_logs.append({
                    "id": str(uuid.uuid4())[:8],
                    "timestamp": time.time(),
                    "client_ip": client_ip,
                    "type": "QUERY",
                    "detail": user_input[:90] + ("..." if len(user_input) > 90 else "")
                })

            n_prompt_tokens = int(llm_backend.count_messages_tokens(messages)) if llm_backend else 0
            prompt_budget = int(MAX_SEQ_LENGTH - max_new_tokens)
            valid_web_count = len([r for r in web_meta if "url" in r])

            metadata_packet = {
                "type": "meta",
                "search_query": search_query if search_query != user_input else None,
                "search_mode": search_mode,
                "web_results_count": valid_web_count,
                "context_injected": bool(combined_context.strip()),
                "raw_context": combined_context if combined_context.strip() else None,
                "prompt_tokens": n_prompt_tokens,
                "prompt_budget": prompt_budget,
                "max_seq_length": int(MAX_SEQ_LENGTH),
                "max_new_tokens": int(max_new_tokens),
                "dropped_turns": int(dropped_turns),
                "history_turns_kept": int(len(messages) - 2),
            }
            yield f"data: {json.dumps(metadata_packet)}\n\n"

            t_gen = time.time()
            t_first = None
            n_chunks = 0
            generated_text_chunks: List[str] = []
            loop = asyncio.get_event_loop()

            stream_iter = llm_backend.stream_chat(
                messages,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
            )

            def get_next_token():
                try:
                    return next(stream_iter)
                except StopIteration:
                    return None

            try:
                while True:
                    token = await loop.run_in_executor(None, get_next_token)
                    if token is None:
                        break
                    if t_first is None:
                        t_first = time.time()
                    n_chunks += 1
                    generated_text_chunks.append(token)
                    yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
            except Exception as exc:
                err_msg = f"\n[Backend Error] {exc}"
                generated_text_chunks.append(err_msg)
                yield f"data: {json.dumps({'type': 'token', 'content': err_msg})}\n\n"

            t_end = time.time()
            generated_text = "".join(generated_text_chunks)
            completion_tokens = llm_backend.count_tokens(generated_text) if (llm_backend and generated_text) else 0
            gen_elapsed = max(t_end - t_gen, 1e-3)
            tokens_per_sec = round(completion_tokens / gen_elapsed, 1)
            print(
                f"[perf] {'briefing' if is_briefing else 'chat'} | prompt_tokens={n_prompt_tokens} "
                f"| completion_tokens={completion_tokens} | tok_s={tokens_per_sec} "
                f"| prep={t_gen - t_request:.1f}s | first_token={(t_first or t_end) - t_gen:.1f}s "
                f"| generate={t_end - t_gen:.1f}s | chunks={n_chunks} | total={t_end - t_request:.1f}s"
            )
            yield f"data: {json.dumps({'type': 'done', 'prompt_tokens': n_prompt_tokens, 'completion_tokens': int(completion_tokens), 'total_tokens': int(n_prompt_tokens + completion_tokens), 'max_seq_length': int(MAX_SEQ_LENGTH), 'prompt_budget': prompt_budget, 'dropped_turns': int(dropped_turns), 'tokens_per_sec': tokens_per_sec})}\n\n"

    return StreamingResponse(sse_token_generator(), media_type="text/event-stream")


# --------------------------------------------------------------------------- #
# OpenAI-Compatible Local API (/v1/models, /v1/chat/completions)
# --------------------------------------------------------------------------- #
@app.get("/v1/models", dependencies=[Depends(require_api_key)])
async def openai_list_models():
    model_id = llm_backend.model_name if llm_backend else "marceline-local"
    return {
        "object": "list",
        "data": [
            {
                "id": model_id,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "marceline-local",
            }
        ],
    }


@app.post("/v1/chat/completions", dependencies=[Depends(require_api_key)])
async def openai_chat_completions(payload: OpenAIChatRequest):
    if llm_backend is None:
        raise HTTPException(status_code=503, detail="LLM backend is not initialized.")

    req_messages = [{"role": m.role, "content": m.content} for m in payload.messages]
    max_tokens = payload.max_tokens or MAX_NEW_TOKENS
    temperature = payload.temperature if payload.temperature is not None else 0.0
    model_id = payload.model or llm_backend.model_name
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
    created_ts = int(time.time())

    if payload.stream:
        async def openai_sse_stream():
            async with inference_lock:
                loop = asyncio.get_event_loop()
                stream_iter = llm_backend.stream_chat(
                    req_messages,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                )

                def _next():
                    try:
                        return next(stream_iter)
                    except StopIteration:
                        return None

                while True:
                    token = await loop.run_in_executor(None, _next)
                    if token is None:
                        break
                    chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created_ts,
                        "model": model_id,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": token},
                                "finish_reason": None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"

                final_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(final_chunk)}\n\n"
                yield "data: [DONE]\n\n"

        return StreamingResponse(openai_sse_stream(), media_type="text/event-stream")

    async with inference_lock:
        prompt_tokens = llm_backend.count_messages_tokens(req_messages)
        text = await asyncio.to_thread(
            llm_backend.generate_sync,
            req_messages,
            max_tokens,
            temperature,
        )
        completion_tokens = llm_backend.count_tokens(text)

    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created_ts,
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


if __name__ == "__main__":
    import uvicorn
    host = os.environ.get("MARCELINE_HOST", "127.0.0.1")
    port = int(os.environ.get("MARCELINE_PORT", "8000"))
    uvicorn.run(app, host=host, port=port)

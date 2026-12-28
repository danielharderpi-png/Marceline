# rag_manager.py

import hashlib
import csv
import io
from itertools import zip_longest
import logging
import os
import re
from typing import List, Tuple
import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from docx import Document
from pypdf import PdfReader

try:
    import torch
    from transformers import AutoModel, AutoTokenizer
    _HAS_TORCH_EMBEDDINGS = True
except ImportError:
    torch = None
    AutoModel = None
    AutoTokenizer = None
    _HAS_TORCH_EMBEDDINGS = False

DB_DIR = "./chroma_db"
DOCS_DIR = "./docs"
EMBED_MODEL_DIR = "./models/all-MiniLM-L6-v2"
MAX_COSINE_DISTANCE = 0.95
BATCH_SIZE = 64
PLAIN_TEXT_EXTENSIONS = {".json", ".yaml", ".yml", ".log"}
ACTIVE_EMBEDDING_BACKEND = "uninitialized"
CSV_BLOCK_WORDS = 300

class LocalAirGapEmbeddings:
    """Offline embedding generator conforming to ChromaDB's EmbeddingFunction interface."""
    def __init__(self, model_dir: str = EMBED_MODEL_DIR):
        if not _HAS_TORCH_EMBEDDINGS:
            raise RuntimeError("PyTorch and transformers are required for LocalAirGapEmbeddings.")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_dir, local_files_only=True).to(self.device)

        # Accelerate GPU embedding generation via FP16
        if self.device == "cuda":
            self.model = self.model.half()

        self.model.eval()

    def name(self) -> str:
        return "local_airgap_minilm"

    def embed_query(self, input):
        return self(input)

    def embed_documents(self, input):
        return self(input)

    def __call__(self, input):
        if isinstance(input, str):
            input = [input]

        encoded = self.tokenizer(
            input,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**encoded)
            token_embeddings = outputs.last_hidden_state
            if self.device == "cuda":
                input_mask_expanded = encoded["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).half()
            else:
                input_mask_expanded = encoded["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()

            sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            pooled = sum_embeddings / sum_mask
            normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)

        # ChromaDB strictly requires standard float32 numbers
        return normalized.float().cpu().tolist()


def get_embedding_function():
    global ACTIVE_EMBEDDING_BACKEND
    if _HAS_TORCH_EMBEDDINGS and os.path.isdir(EMBED_MODEL_DIR):
        emb = LocalAirGapEmbeddings(EMBED_MODEL_DIR)
        ACTIVE_EMBEDDING_BACKEND = f"local_minilm_{emb.device}"
        return emb
    ACTIVE_EMBEDDING_BACKEND = "chromadb_onnx_minilm"
    return DefaultEmbeddingFunction()

def get_chroma_client():
    return chromadb.PersistentClient(path=DB_DIR)

def get_or_create_collection(client, collection_name: str = "marceline_knowledge"):
    emb_fn = get_embedding_function()
    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=emb_fn,
        metadata={"hnsw:space": "cosine"}
    )

def compute_file_hash(file_path: str) -> str:
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(8192):
            hasher.update(chunk)
    return hasher.hexdigest()

def chunk_text(text: str, chunk_size: int = 350, overlap: int = 60) -> List[str]:
    """Splits text into sliding window word chunks."""
    words = text.split()
    if len(words) <= chunk_size:
        return [text.strip()] if text.strip() else []

    chunks = []
    step = max(chunk_size - overlap, 1)
    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks

def format_table_for_rag(table_text: str) -> str:
    """Generic table serializer: Binds headers to each row."""
    lines = [line.strip() for line in table_text.strip().split("\n") if line.strip()]
    if len(lines) < 2 or "|" not in lines[0]:
        return table_text

    headers = [h.strip() for h in lines[0].split("|") if h.strip()]
    formatted_rows = []

    data_lines = lines[1:]
    if data_lines and ("---" in data_lines[0] or ":---" in data_lines[0]):
        data_lines = data_lines[1:]

    for line in data_lines:
        cells = [c.strip() for c in line.split("|") if c.strip()]
        if len(cells) == len(headers):
            row_repr = ", ".join([f"{h}: {c}" for h, c in zip(headers, cells)])
            formatted_rows.append(row_repr)
        else:
            formatted_rows.append(line)

    return "\n".join(formatted_rows)

def read_text_with_fallback(file_path: str) -> str:
    with open(file_path, "rb") as f:
        raw = f.read()

    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def format_csv_for_rag(csv_text: str) -> List[str]:
    rows = csv.reader(io.StringIO(csv_text, newline=""))
    headers = [header.strip() for header in next(rows, [])]

    blocks = []
    block_lines = []
    block_words = 0

    for cells in rows:
        if not any(cell.strip() for cell in cells):
            continue

        pairs = zip_longest(headers, cells, fillvalue="")
        line = ", ".join(f"{header}: {cell.strip()}" for header, cell in pairs)
        line_words = len(line.split())

        if block_lines and block_words + line_words > CSV_BLOCK_WORDS:
            blocks.append("\n".join(block_lines))
            block_lines = []
            block_words = 0

        block_lines.append(line)
        block_words += line_words

    if block_lines:
        blocks.append("\n".join(block_lines))

    return blocks

def extract_text_from_file(file_path: str) -> Tuple[List[dict], List[str]]:
    ext = os.path.splitext(file_path)[1].lower()
    pages_or_sections = []
    warnings_list = []

    if ext == ".txt":
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            raw_text = f.read()

        if not raw_text.strip():
            warnings_list.append(f"'{os.path.basename(file_path)}' is an empty text file.")
            return pages_or_sections, warnings_list

        section_pattern = re.compile(
            r'(?=\n(?:'
            r'#{1,4}\s+[^\n]+|'
            r'[0-9]{1,3}\.\s+[A-Z][^\n]+|'
            r'(?:[A-Z][A-Za-z0-9_\s]{2,40}\n)?---\s*TABLE\s*---|'
            r'Appendix\s+[A-Z0-9]:[^\n]+'
            r'))',
            re.MULTILINE
        )

        parts = section_pattern.split(raw_text)
        if len(parts) > 1:
            for part in parts:
                part_clean = part.strip()
                if not part_clean:
                    continue
                first_line = part_clean.split("\n")[0].strip()
                clean_title = re.sub(r'^[#0-9.\s-]+', '', first_line)[:65].strip()
                sec_title = clean_title if clean_title else "Section"

                if "--- TABLE ---" in part_clean or "|" in part_clean:
                    part_clean = format_table_for_rag(part_clean)

                pages_or_sections.append({"content": part_clean, "section": sec_title})
        else:
            paragraphs = [p.strip() for p in raw_text.split("\n\n") if p.strip()]
            cur_block = []
            block_idx = 1
            for p in paragraphs:
                cur_block.append(p)
                combined = " ".join(cur_block)
                if len(combined.split()) >= 300:
                    chunks = chunk_text(combined, chunk_size=350, overlap=60)
                    for sub_chunk in chunks:
                        pages_or_sections.append({
                            "content": sub_chunk,
                            "section": f"Section_{block_idx}"
                        })
                        block_idx += 1
                    cur_block = []
            if cur_block:
                combined = " ".join(cur_block)
                chunks = chunk_text(combined, chunk_size=350, overlap=60)
                for sub_chunk in chunks:
                    pages_or_sections.append({
                        "content": sub_chunk,
                        "section": f"Section_{block_idx}"
                    })
                    block_idx += 1

    elif ext == ".md":
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            raw_text = f.read().strip()

        if not raw_text:
            warnings_list.append(f"'{os.path.basename(file_path)}' is empty.")
        else:
            sections = re.split(r'\n(?=#{1,3}\s+)', raw_text)
            for idx, sec in enumerate(sections):
                sec_clean = sec.strip()
                if not sec_clean:
                    continue
                first_line = sec_clean.split("\n")[0].replace("#", "").strip()
                sec_title = first_line if first_line else f"Section_{idx + 1}"
                if "|" in sec_clean:
                    sec_clean = format_table_for_rag(sec_clean)
                pages_or_sections.append({"content": sec_clean, "section": sec_title})

    elif ext == ".pdf":
        try:
            reader = PdfReader(file_path)
            extracted_any = False
            for idx, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                if text.strip():
                    extracted_any = True
                    pages_or_sections.append({"content": text.strip(), "section": f"Page_{idx + 1}"})
            if not extracted_any:
                warnings_list.append(
                    f"'{os.path.basename(file_path)}' contains 0 extractable characters. Scan requires OCR."
                )
        except Exception as e:
            warnings_list.append(f"Failed to parse PDF '{os.path.basename(file_path)}': {str(e)}")

    elif ext == ".docx":
        try:
            doc = Document(file_path)
            full_text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
            if full_text.strip():
                pages_or_sections.append({"content": full_text, "section": "main_body"})
            else:
                warnings_list.append(f"'{os.path.basename(file_path)}' contains no text paragraphs.")
        except Exception as e:
            warnings_list.append(f"Failed to read Word document '{os.path.basename(file_path)}': {str(e)}")
    elif ext == ".csv":
        try:
            blocks = format_csv_for_rag(read_text_with_fallback(file_path))
            for number, block in enumerate(blocks, start=1):
                pages_or_sections.append({"content": block, "section": f"Rows_block_{number}"})
            if not blocks:
                warnings_list.append(f"'{os.path.basename(file_path)}' contains no data rows.")
        except csv.Error as e:
            warnings_list.append(f"Failed to parse CSV '{os.path.basename(file_path)}': {e}")

    elif ext in PLAIN_TEXT_EXTENSIONS:
        chunks = chunk_text(read_text_with_fallback(file_path))
        for number, chunk in enumerate(chunks, start=1):
            pages_or_sections.append({"content": chunk, "section": f"Section_{number}"})
        if not chunks:
            warnings_list.append(f"'{os.path.basename(file_path)}' is empty.")

    return pages_or_sections, warnings_list

def sync_docs_folder(collection, folder_path: str = DOCS_DIR) -> dict:
    if not os.path.exists(folder_path):
        os.makedirs(folder_path, exist_ok=True)
        return {"added": 0, "purged": 0, "warnings": [], "files": []}

    supported_extensions = {".txt", ".md", ".pdf", ".docx", ".csv", ".json", ".yaml", ".yml", ".log"}
    disk_files = {}
    for name in os.listdir(folder_path):
        fpath = os.path.join(folder_path, name)
        if not os.path.isfile(fpath):
            continue
        if os.path.splitext(name)[1].lower() not in supported_extensions:
            continue
        disk_files[name] = {
            "path": fpath,
            "hash": compute_file_hash(fpath)
        }

    sync_warnings = []
    existing = collection.get(include=["metadatas"])
    existing_ids = existing.get("ids", [])
    existing_metas = existing.get("metadatas", [])

    # If docs directory is completely empty, purge all lingering ChromaDB records
    if not disk_files:
        purged_count = len(existing_ids)
        if existing_ids:
            collection.delete(ids=existing_ids)
        return {
            "added": 0,
            "purged": purged_count,
            "warnings": ["No documents found in docs directory."],
            "files": []
        }

    stale_ids = []
    indexed_file_hashes = {}
    for cid, meta in zip(existing_ids, existing_metas):
        fname = meta.get("source_file")
        fhash = meta.get("file_hash")

        if fname not in disk_files or disk_files[fname]["hash"] != fhash:
            stale_ids.append(cid)
        else:
            indexed_file_hashes[fname] = fhash

    if stale_ids:
        collection.delete(ids=stale_ids)

    total_added = 0
    for fname, info in disk_files.items():
        if fname in indexed_file_hashes:
            continue

        extracted, doc_warnings = extract_text_from_file(info["path"])
        if doc_warnings:
            sync_warnings.extend(doc_warnings)

        if not extracted:
            continue

        batch_ids = []
        batch_docs = []
        batch_metas = []
        global_chunk_idx = 0  # Guarantees strictly unique IDs across the entire file

        for sec in extracted:
            is_table = any(marker in sec["content"] for marker in [": ", "|", "--- TABLE ---"])
            chunks = [sec["content"]] if is_table and len(sec["content"].split()) < 700 else chunk_text(sec["content"])
            clean_sec = re.sub(r'[^a-zA-Z0-9_-]', '_', sec['section'])[:30]

            for chunk in chunks:
                doc_id = f"{fname}_{clean_sec}_chunk_{global_chunk_idx}"
                global_chunk_idx += 1
                
                batch_ids.append(doc_id)
                batch_docs.append(chunk)
                batch_metas.append({
                    "source_file": fname,
                    "section": sec["section"],
                    "file_hash": info["hash"]
                })

                if len(batch_ids) >= BATCH_SIZE:
                    collection.upsert(
                        ids=batch_ids,
                        documents=batch_docs,
                        metadatas=batch_metas
                    )
                    total_added += len(batch_ids)
                    batch_ids.clear()
                    batch_docs.clear()
                    batch_metas.clear()

        if batch_ids:
            collection.upsert(
                ids=batch_ids,
                documents=batch_docs,
                metadatas=batch_metas
            )
            total_added += len(batch_ids)

    return {
        "added": total_added,
        "purged": len(stale_ids),
        "warnings": sync_warnings,
        "files": sorted(list(disk_files.keys()))
    }

def query_relevant_context(
    collection,
    query_text: str,
    n_results: int = 7,
    distance_threshold: float = MAX_COSINE_DISTANCE
) -> str:
    results = collection.query(
        query_texts=[query_text],
        n_results=n_results,
        include=["documents", "metadatas", "distances"]
    )

    docs = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    formatted_chunks = []
    for doc, meta, dist in zip(docs, metadatas, distances):
        if dist > distance_threshold:
            continue

        source = meta.get("source_file", "unknown")
        section = meta.get("section", "unspecified")
        formatted_chunks.append(f"[{source} - {section}]:\n{doc}")

    return "\n\n---\n\n".join(formatted_chunks) if formatted_chunks else ""

if __name__ == "__main__":
    client = get_chroma_client()
    col = get_or_create_collection(client)
    res = sync_docs_folder(col)
    print(f"Sync complete. Indexed {res['added']} chunks across {len(res['files'])} file(s).")
import os
import re
import time
import httpx
import anthropic
import PyPDF2
import numpy as np
import faiss
from pathlib import Path
from urllib.parse import urljoin
from flask import Flask, request, jsonify, send_from_directory, Response
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

load_dotenv(override=True)

SERP_API_KEY = os.getenv("SERP_API_KEY")

TOP_VENUES = {
    "neurips", "nips", "icml", "iclr", "acl", "emnlp", "naacl", "cvpr",
    "iccv", "eccv", "nature", "science", "ieee", "acm", "ijcai", "aaai",
    "kdd", "www", "sigir", "cell", "pnas", "jmlr", "tacl", "uai",
    "aistats", "interspeech", "coling", "eacl", "findings", "mlsys",
}

app = Flask(__name__)


def fetch_page(query, start, num):
    resp = httpx.get(
        "https://serpapi.com/search.json",
        params={
            "engine": "google_scholar",
            "q": query,
            "num": num,
            "start": start,
            "api_key": SERP_API_KEY,
        },
        timeout=20,
    )
    resp.raise_for_status()
    return resp.json().get("organic_results", [])


def parse_paper(r, position):
    pub_info = r.get("publication_info", {})
    summary = pub_info.get("summary", "")

    authors_raw = pub_info.get("authors", [])
    if authors_raw:
        authors = ", ".join(a.get("name", "") for a in authors_raw)
    else:
        authors = summary.split(" - ")[0].strip() if " - " in summary else ""

    year = ""
    venue = ""
    parts = summary.split(" - ", 1)
    if len(parts) == 2:
        venue_year = parts[1]
        m = re.search(r"\b(19|20)\d{2}\b", venue_year)
        if m:
            year = m.group()
        venue = re.sub(r",?\s*\b(19|20)\d{2}\b.*$", "", venue_year).strip()

    citations = 0
    cited_by = r.get("inline_links", {}).get("cited_by", {})
    if cited_by:
        citations = cited_by.get("total", 0) or 0

    # PDF link from SerpAPI resources (Google Scholar surfaces these directly)
    pdf_url = ""
    for res in r.get("resources", []):
        if res.get("file_format", "").upper() == "PDF" or \
                re.search(r"\.pdf($|\?)", res.get("link", ""), re.IGNORECASE):
            pdf_url = res.get("link", "")
            break

    return {
        "title": r.get("title", ""),
        "authors": authors,
        "snippet": r.get("snippet", ""),
        "url": r.get("link", ""),
        "pdf_url": pdf_url,
        "year": year,
        "venue": venue,
        "citations": citations,
        "position": position,
    }


def score_paper(paper, query_words):
    score = 0

    # Relevance (0-25)
    title_lower = paper["title"].lower()
    snippet_lower = paper["snippet"].lower()
    q_len = max(len(query_words), 1)
    title_hits = sum(1 for w in query_words if w in title_lower)
    snippet_hits = sum(1 for w in query_words if w in snippet_lower)
    score += min(25, (title_hits / q_len) * 17 + (snippet_hits / q_len) * 8)

    # Top venue (0-25)
    text = (paper["title"] + " " + paper["snippet"] + " " + paper["venue"]).lower()
    if any(v in text for v in TOP_VENUES):
        score += 25

    # Recency (0-25)
    if paper["year"] and paper["year"].isdigit():
        age = 2026 - int(paper["year"])
        score += max(0, 25 - age * 2)

    # Citations (0-25)
    c = paper.get("citations", 0) or 0
    if c >= 10000:
        score += 25
    elif c >= 1000:
        score += 20
    elif c >= 100:
        score += 13
    elif c >= 10:
        score += 6
    elif c >= 1:
        score += 2

    return round(score, 1)


DOWNLOADS_DIR = Path(__file__).parent / "downloads"
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; ResearchBot/1.0)",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/pdf,*/*;q=0.8",
}


def semantic_scholar_pdf(title):
    """Query Semantic Scholar's free API for an open-access PDF URL."""
    try:
        resp = httpx.get(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            params={"query": title, "limit": 1, "fields": "title,openAccessPdf"},
            timeout=10,
        )
        if resp.status_code == 429:
            time.sleep(3)
            resp = httpx.get(
                "https://api.semanticscholar.org/graph/v1/paper/search",
                params={"query": title, "limit": 1, "fields": "title,openAccessPdf"},
                timeout=10,
            )
        resp.raise_for_status()
        papers = resp.json().get("data", [])
        if papers and papers[0].get("openAccessPdf"):
            return papers[0]["openAccessPdf"]["url"]
    except Exception:
        pass
    return None


def openalex_pdf(title):
    """Query OpenAlex API for an open-access PDF URL."""
    try:
        resp = httpx.get(
            "https://api.openalex.org/works",
            params={"filter": f"title.search:{title}", "select": "open_access", "per_page": 1},
            headers={"User-Agent": "ResearchBot/1.0"},
            timeout=10,
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
        if results and results[0].get("open_access", {}).get("oa_url"):
            return results[0]["open_access"]["oa_url"]
    except Exception:
        pass
    return None


def find_pdf_url(url, title="", pdf_url=""):
    """Return a direct PDF URL for the given paper page, or None if not found."""
    # 1. PDF URL already known from SerpAPI resources
    if pdf_url:
        return pdf_url

    # 2. ArXiv: abs → pdf
    m = re.match(r"https?://arxiv\.org/abs/(.+)", url)
    if m:
        return f"https://arxiv.org/pdf/{m.group(1)}"

    # 3. Semantic Scholar open-access lookup (free, no key required)
    if title:
        ss_url = semantic_scholar_pdf(title)
        if ss_url:
            return ss_url

    # 4. OpenAlex open-access lookup (free, no key required)
    if title:
        oa_url = openalex_pdf(title)
        if oa_url:
            return oa_url

    # 3. Page scraping
    try:
        with httpx.Client(timeout=20, follow_redirects=True, headers=HEADERS) as client:
            resp = client.get(url)
            content_type = resp.headers.get("content-type", "")

            if "application/pdf" in content_type or url.lower().endswith(".pdf"):
                return url

            soup = BeautifulSoup(resp.text, "html.parser")

            # citation_pdf_url meta tag
            meta = soup.find("meta", attrs={"name": "citation_pdf_url"})
            if meta and meta.get("content"):
                return meta["content"]

            # Links ending in .pdf
            for a in soup.find_all("a", href=True):
                href = a["href"]
                if re.search(r"\.pdf($|\?)", href, re.IGNORECASE):
                    return urljoin(url, href)

            # Links with download/pdf keywords
            for a in soup.find_all("a", href=True):
                href = a["href"]
                text = a.get_text().lower().strip()
                if any(kw in text for kw in ["download pdf", "full text", "view pdf"]) \
                        or ("download" in href and "pdf" in href):
                    return urljoin(url, href)
    except Exception:
        pass

    return None


@app.route("/download", methods=["POST"])
def download():
    data = request.get_json()
    url = (data or {}).get("url", "").strip()
    title = (data or {}).get("title", "paper").strip()
    pdf_url_hint = (data or {}).get("pdf_url", "").strip()

    if not url:
        return jsonify({"error": "url is required"}), 400

    try:
        pdf_url = find_pdf_url(url, title, pdf_url_hint)
        if not pdf_url:
            return jsonify({"error": "No open-access PDF found for this paper"}), 404

        with httpx.Client(timeout=30, follow_redirects=True, headers=HEADERS) as client:
            pdf_resp = client.get(pdf_url)
            pdf_resp.raise_for_status()
            content_type = pdf_resp.headers.get("content-type", "")
            if "application/pdf" not in content_type and not pdf_url.lower().endswith(".pdf"):
                return jsonify({"error": "No PDF found for this paper"}), 404

        fname = re.sub(r"[^\w\s-]", "", title)[:80].strip().replace(" ", "_") + ".pdf"

        DOWNLOADS_DIR.mkdir(exist_ok=True)
        filepath = DOWNLOADS_DIR / fname

        # Skip network download if already saved
        if filepath.exists():
            content = filepath.read_bytes()
        else:
            content = pdf_resp.content
            filepath.write_bytes(content)

        return Response(
            content,
            mimetype="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )
    except httpx.HTTPStatusError as e:
        return jsonify({"error": f"HTTP {e.response.status_code}: access denied"}), 502
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/downloads")
def list_downloads():
    DOWNLOADS_DIR.mkdir(exist_ok=True)
    files = []
    for f in sorted(DOWNLOADS_DIR.glob("*.pdf"), key=lambda x: x.stat().st_mtime, reverse=True):
        st = f.stat()
        files.append({
            "filename": f.name,
            "title": f.stem.replace("_", " "),
            "size": st.st_size,
            "downloaded_at": st.st_mtime,
        })
    return jsonify(files)


@app.route("/files/<path:filename>")
def serve_file(filename):
    return send_from_directory(DOWNLOADS_DIR, filename)


def extract_pdf_text(filepath, max_chars=3000):
    try:
        with open(filepath, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            text = ""
            for page in reader.pages:
                text += (page.extract_text() or "") + "\n"
                if len(text) >= max_chars:
                    break
        return text[:max_chars].strip()
    except Exception:
        return ""


def extract_pdf_text_full(filepath):
    """Extract full text from all pages of a PDF."""
    try:
        with open(filepath, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            pages = []
            for page in reader.pages:
                pages.append(page.extract_text() or "")
        return "\n".join(pages).strip()
    except Exception:
        return ""


# Regex for academic section headers: "1. Introduction", "2 Related Work", "3.1 Methods"
_SECTION_RE = re.compile(
    r'(?m)^(?:\d+\.?\d*)\s+[A-Z][^\n]{2,60}$'
)


def _split_sentences(text):
    """Split text into sentences on . ! ? boundaries."""
    return re.split(r'(?<=[.!?])\s+', text.strip())


def _pack_sentences(sentences, title, max_words, overlap_words=100):
    """Group sentences into chunks not exceeding max_words, with up to overlap_words overlap."""
    chunks = []
    current, count = [], 0
    for sent in sentences:
        w = len(sent.split())
        if count + w > max_words and current:
            chunks.append({"title": title, "text": " ".join(current)})
            # Build overlap: take sentences from the end of current chunk
            # until we reach overlap_words
            overlap, o_count = [], 0
            for s in reversed(current):
                sw = len(s.split())
                if o_count + sw > overlap_words:
                    break
                overlap.insert(0, s)
                o_count += sw
            current = overlap + [sent]
            count = o_count + w
        else:
            current.append(sent)
            count += w
    if current:
        chunks.append({"title": title, "text": " ".join(current)})
    return chunks


def chunk_text(text, title="", max_words=500):
    """
    Split PDF text into chunks of at most max_words words.
    Tries section-based splitting first; falls back to sentence splitting.
    """
    # Try splitting on section headers
    splits = _SECTION_RE.split(text)
    headers = _SECTION_RE.findall(text)

    sections = []
    if len(headers) > 0:
        # Pair each header with its body
        # splits[0] is preamble before first header
        if splits[0].strip():
            sections.append(splits[0].strip())
        for header, body in zip(headers, splits[1:]):
            sections.append((header + "\n" + body).strip())
    else:
        sections = [text]

    chunks = []
    for section in sections:
        if not section:
            continue
        words = section.split()
        if len(words) <= max_words:
            chunks.append({"title": title, "text": section})
        else:
            # Section too long — split by sentences
            sentences = _split_sentences(section)
            chunks.extend(_pack_sentences(sentences, title, max_words))

    return chunks


# Lazy-loaded embedding model (loaded once on first use)
_embed_model = None

def _get_embed_model():
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embed_model


# Index cache: keyed by (filepath, mtime) tuples so any download or
# selection change automatically triggers a rebuild.
_index_cache = {}  # {cache_key: (vec_index, bm25_index, chunk_store)}

def _cache_key(pdf_paths):
    return tuple(sorted((str(p), p.stat().st_mtime) for p in pdf_paths))

def get_or_build_index(pdf_paths):
    key = _cache_key(pdf_paths)
    if key not in _index_cache:
        _index_cache.clear()  # keep only one index in memory at a time
        _index_cache[key] = build_index(pdf_paths)
    return _index_cache[key]


def build_index(pdf_paths):
    """
    Extract, chunk, and embed all PDFs.
    Returns (faiss_index, bm25_index, chunk_store).

    chunk_store is a list of dicts:
        {"title": str, "text": str, "chunk_idx": int}
    Index position i in faiss_index and bm25_index corresponds to chunk_store[i].
    """
    model = _get_embed_model()
    chunk_store = []

    for pdf_path in pdf_paths:
        title = Path(pdf_path).stem.replace("_", " ")
        text = extract_pdf_text_full(pdf_path)
        if not text:
            continue
        chunks = chunk_text(text, title=title)
        for idx, chunk in enumerate(chunks):
            chunk_store.append({
                "title": chunk["title"],
                "text": chunk["text"],
                "chunk_idx": idx,
            })

    if not chunk_store:
        return None, None, []

    texts = [c["text"] for c in chunk_store]

    # --- Vector index (FAISS cosine similarity) ---
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    embeddings = embeddings.astype(np.float32)
    faiss.normalize_L2(embeddings)
    vec_index = faiss.IndexFlatIP(embeddings.shape[1])
    vec_index.add(embeddings)

    # --- BM25 index (keyword-based) ---
    tokenized = [t.lower().split() for t in texts]
    bm25_index = BM25Okapi(tokenized)

    return vec_index, bm25_index, chunk_store


def retrieve_hybrid_per_paper(question, vec_index, bm25_index, chunk_store, top_k=5, rrf_k=60):
    """
    Hybrid RRF retrieval returning top_k chunks PER PAPER.
    Scores all chunks globally (vector + BM25), then selects the top_k
    within each paper independently.
    Returns: {paper_title: [chunk_dicts]} ordered by RRF score.
    """
    model = _get_embed_model()
    n = len(chunk_store)

    # --- Global vector ranking (score all chunks once) ---
    q_emb = model.encode([question], convert_to_numpy=True).astype(np.float32)
    faiss.normalize_L2(q_emb)
    _, vec_indices = vec_index.search(q_emb, n)
    vec_rank = {int(idx): rank for rank, idx in enumerate(vec_indices[0]) if idx < n}

    # --- Global BM25 ranking ---
    q_tokens = question.lower().split()
    bm25_scores = bm25_index.get_scores(q_tokens)
    bm25_rank = {i: rank for rank, i in enumerate(np.argsort(bm25_scores)[::-1])}

    # --- RRF score for every chunk ---
    rrf_scores = {}
    for i in range(n):
        rrf_scores[i] = (
            1.0 / (rrf_k + vec_rank.get(i, n)) +
            1.0 / (rrf_k + bm25_rank.get(i, n))
        )

    # --- Group by paper, take top_k per paper ---
    papers = {}
    for i, chunk in enumerate(chunk_store):
        papers.setdefault(chunk["title"], []).append(i)

    results = {}
    for title, indices in papers.items():
        top_ids = sorted(indices, key=lambda i: rrf_scores[i], reverse=True)[:top_k]
        results[title] = [chunk_store[i] for i in top_ids]

    return results


MAX_HISTORY_CHARS = 6000  # ~1500 tokens; summarize older turns beyond this


def trim_history(history, client):
    """
    If total history exceeds MAX_HISTORY_CHARS, summarize the older portion
    with claude-haiku and keep the most recent 4 messages intact.
    Returns a (possibly shortened) history list.
    """
    total = sum(len(m["content"]) for m in history)
    if total <= MAX_HISTORY_CHARS:
        return history

    # Keep last 4 messages (2 turns) verbatim; summarize everything before
    keep = history[-4:] if len(history) >= 4 else history
    older = history[:-4] if len(history) >= 4 else []

    if not older:
        return keep

    older_text = "\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in older
    )
    summary_resp = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=300,
        messages=[{
            "role": "user",
            "content": (
                f"Summarize this research Q&A conversation in 3-5 sentences, "
                f"preserving the key questions asked and findings discussed:\n\n{older_text}"
            ),
        }],
    )
    summary = summary_resp.content[0].text
    return [
        {"role": "user", "content": f"[Summary of earlier conversation: {summary}]"},
        {"role": "assistant", "content": "Understood, I have the context from our earlier discussion."},
    ] + keep


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    question = (data or {}).get("question", "").strip()
    selected = (data or {}).get("files", [])  # list of filenames chosen by user
    history = (data or {}).get("history", [])  # [{role, content}, ...] from frontend
    if not question:
        return jsonify({"error": "question is required"}), 400
    if not ANTHROPIC_API_KEY:
        return jsonify({"error": "ANTHROPIC_API_KEY not configured"}), 500

    DOWNLOADS_DIR.mkdir(exist_ok=True)
    if selected:
        pdf_paths = [DOWNLOADS_DIR / f for f in selected if (DOWNLOADS_DIR / f).exists()]
    else:
        pdf_paths = sorted(DOWNLOADS_DIR.glob("*.pdf"))
    if not pdf_paths:
        return jsonify({"error": "No papers selected. Please check at least one paper."}), 400

    # Get or build FAISS + BM25 index (cached by file selection + mtimes)
    vec_index, bm25_index, chunk_store = get_or_build_index(pdf_paths)
    if not chunk_store:
        return jsonify({"error": "Could not extract text from selected papers."}), 400

    # Retrieve top-5 chunks per paper via hybrid search (BM25 + vector, RRF fusion)
    per_paper = retrieve_hybrid_per_paper(question, vec_index, bm25_index, chunk_store, top_k=5)

    # Build context: one section per paper, each with its top-5 chunks
    paper_sections = []
    for title, chunks in per_paper.items():
        chunk_texts = "\n\n".join(c["text"] for c in chunks)
        paper_sections.append(f"### {title}\n{chunk_texts}")
    context = "\n\n---\n\n".join(paper_sections)

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    # System prompt applied once across all turns
    system_prompt = (
        "You are a research assistant helping a user explore a set of downloaded research papers. "
        "Each user message provides retrieved sections from the papers relevant to their question. "
        "Answer each question per paper with a clear heading for each one. "
        "You have access to the full conversation history — use it to understand follow-up questions, "
        "resolve pronouns (e.g. 'that method', 'those papers'), and build on previous answers. "
        "Answer only from the retrieved sections provided. "
        "If a paper's sections lack enough information, say so clearly."
    )

    # Trim history if too long, then build multi-turn messages
    history = trim_history(history, client)

    # Current user message: RAG context + question only (no system instructions — those are in system=)
    current_user_msg = (
        f"Here are the most relevant sections retrieved from the selected papers:\n\n"
        f"<retrieved_sections>\n{context}\n</retrieved_sections>\n\n"
        f"Question: {question}"
    )
    messages = history + [{"role": "user", "content": current_user_msg}]

    msg = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=2048,
        system=system_prompt,
        messages=messages,
    )
    return jsonify({"answer": msg.content[0].text})


@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/search", methods=["POST"])
def search():
    data = request.get_json()
    query = (data or {}).get("query", "").strip()
    if not query:
        return jsonify({"error": "query is required"}), 400
    if not SERP_API_KEY:
        return jsonify({"error": "SERP_API_KEY not configured"}), 500

    # Fetch 50 papers in parallel: 3 pages (20 + 20 + 10)
    pages = [(0, 20), (20, 20), (40, 10)]
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {start: executor.submit(fetch_page, query, start, num)
                   for start, num in pages}
        raw = []
        for start, _ in pages:
            raw.extend(futures[start].result())

    # Parse and deduplicate
    seen = set()
    papers = []
    for i, r in enumerate(raw):
        title = r.get("title", "")
        if title and title not in seen:
            seen.add(title)
            papers.append(parse_paper(r, i))

    # Score and sort
    query_words = set(query.lower().split())
    for p in papers:
        p["score"] = score_paper(p, query_words)
    papers.sort(key=lambda p: p["score"], reverse=True)

    # Split into 5 tabs of 10
    tabs = [papers[i:i + 10] for i in range(0, 50, 10)]
    while len(tabs) < 5:
        tabs.append([])

    return jsonify({"tabs": tabs[:5], "total": len(papers)})


if __name__ == "__main__":
    app.run(debug=True, port=5001)

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph
from openai import APIError, APIStatusError, OpenAI
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, util
from tavily import TavilyClient

# ==========================================
# 1. LOAD CONFIGURATION
# ==========================================

# Read provider settings from .env so the model and API keys can be changed
# without editing the graph code.
load_dotenv()

MODEL = os.getenv("MODEL", "gemini-3.1-flash-lite")
BASE_URL = os.getenv(
    "BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"
)
API_KEY = os.getenv("API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
DOCUMENTS_FOLDER = Path(__file__).resolve().parent / "documents"

if not API_KEY:
    raise RuntimeError("Set API_KEY in your .env file before starting the agent.")

# The OpenAI client also works with compatible providers when BASE_URL is changed.
client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
# Web and PDF search are optional; each tool reports if its own setup is unavailable.
tavily = TavilyClient(api_key=TAVILY_API_KEY) if TAVILY_API_KEY else None


# ==========================================
# 2. SET UP DOCUMENT RETRIEVAL (RAG)
# ==========================================


@dataclass
class PDFChunk:
    """One searchable text piece, with the PDF and page it came from."""

    text: str
    source: str
    page: int


class LocalPDFIndex:
    """Use sentence-transformers to find PDF passages about a question."""

    def __init__(self, chunks: list[PDFChunk]) -> None:
        self.chunks = chunks
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        # Convert every chunk to a vector once; reuse these vectors for each search.
        self.vectors = self.model.encode(
            [chunk.text for chunk in chunks],
            convert_to_tensor=True,
            show_progress_bar=False,
        )

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        source_path: str | None = None,
    ) -> list[PDFChunk]:
        """Return the closest chunks, optionally restricted to one PDF."""
        candidate_indexes = [
            index
            for index, chunk in enumerate(self.chunks)
            if source_path is None or chunk.source == source_path
        ]
        if not candidate_indexes:
            return []

        query_vector = self.model.encode(
            query,
            convert_to_tensor=True,
            show_progress_bar=False,
        )
        candidate_vectors = self.vectors[candidate_indexes]
        scores = util.cos_sim(query_vector, candidate_vectors)[0]
        best_positions = scores.topk(min(k, len(candidate_indexes))).indices.tolist()
        return [self.chunks[candidate_indexes[position]] for position in best_positions]


pdf_index: LocalPDFIndex | None = None


def load_documents() -> LocalPDFIndex | None:
    """Read local PDFs and build an in-memory search index."""
    if not DOCUMENTS_FOLDER.is_dir():
        print(f"PDF folder not found: {DOCUMENTS_FOLDER}")
        return None

    try:
        pdf_files = sorted(DOCUMENTS_FOLDER.glob("*.pdf"))
        if not pdf_files:
            print("No PDF files found; document search is unavailable.")
            return None

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100,
        )
        chunks = []
        page_count = 0
        for pdf_path in pdf_files:
            reader = PdfReader(str(pdf_path))
            source_path = str(pdf_path.resolve())
            for page_number, page in enumerate(reader.pages, start=1):
                page_count += 1
                page_text = page.extract_text() or ""
                for text in splitter.split_text(page_text):
                    if text.strip():
                        chunks.append(PDFChunk(text, source_path, page_number))

        if not chunks:
            print("No extractable PDF text found; document search is unavailable.")
            return None

        print(f"Indexed {page_count} PDF pages from {len(pdf_files)} files.")
        return LocalPDFIndex(chunks)
    except Exception as error:
        print(f"Document setup failed; continuing without PDF search: {error}")
        return None


# ==========================================
# 3. DEFINE THE SEARCH TOOLS
# ==========================================


def search_web(query: str) -> list[tuple[str, str, str]]:
    """Search Tavily and return results as (title, text, URL)."""
    if tavily is None:
        print("Web search unavailable; set TAVILY_API_KEY in .env.")
        return []

    try:
        # Keep the title, summary, and URL that the researcher needs for citations.
        response = tavily.search(query=query, max_results=5)
        return [
            (
                item.get("title", "Untitled"),
                item.get("content", ""),
                item.get("url", ""),
            )
            for item in response.get("results", [])
        ]
    except Exception as error:
        print(f"Web search failed; continuing without web results: {error}")
        return []


def search_documents(
    query: str, source_path: str | None = None
) -> list[tuple[str, str, str]]:
    """Find relevant PDF chunks, optionally limiting search to one named PDF."""
    if pdf_index is None:
        print("PDF search unavailable; add PDFs to the documents folder.")
        return []

    try:
        matches = pdf_index.similarity_search(
            query,
            k=4,
            source_path=source_path,
        )
        return [
            (Path(chunk.source).name, chunk.text, f"page {chunk.page}")
            for chunk in matches
        ]
    except Exception as error:
        print(f"PDF search failed; continuing without document results: {error}")
        return []


def find_requested_pdf(question: str) -> str | None:
    """Return the path for a PDF whose full title appears in the question."""
    question = question.lower()
    for pdf_path in DOCUMENTS_FOLDER.glob("*.pdf"):
        if pdf_path.stem.lower() in question:
            return str(pdf_path.resolve())
    return None


# ==========================================
# 4. DEFINE LANGGRAPH STATE
# ==========================================


# LangGraph passes this state from node to node. The chat loop also carries the
# conversation and latest research into the next call to the graph.
class AgentState(TypedDict):
    """The information passed between graph nodes and chat turns."""

    question: str  # The latest question entered by the user.
    history: list[dict[str, str]]  # Earlier user/assistant messages for context.
    should_research: bool  # Planner's decision for this turn.
    use_web: bool  # Whether this turn should call Tavily.
    use_documents: bool  # Whether this turn should search local PDFs.
    document_source: str | None  # Exact PDF path when the user names a file.
    research: str  # Evidence text collected by the researcher node.
    sources: list[str]  # Numbered references matching the evidence.
    answer: str  # Final response produced by the responder node.


# ==========================================
# 5. NODE 1: PLANNER
# ==========================================


def planner_node(state: AgentState) -> dict[str, object]:
    """Choose follow-up, PDF-only, web-only, or explicitly combined research."""
    # Follow-ups reuse the previous turn's evidence and source selection without
    # spending another search request.
    follow_up_starts = (
        "what about",
        "tell me more",
        "can you explain",
        "elaborate",
        "why is",
    )
    question = state["question"].lower().strip()
    is_follow_up = bool(state["history"]) and question.startswith(follow_up_starts)

    if is_follow_up:
        plan = {
            "should_research": False,
            "use_web": state["use_web"],
            "use_documents": state["use_documents"],
            "document_source": state["document_source"],
        }
    else:
        document_terms = ("pdf", "document", "file", "report", "uploaded")
        document_source = find_requested_pdf(state["question"])
        wants_documents = (
            document_source is not None
            or any(term in question for term in document_terms)
        )
        # Only search online as well when the user clearly asks to include web
        # information alongside a PDF/document request.
        wants_both = wants_documents and any(
            term in question for term in ("web", "online", "internet")
        )
        plan = {
            "should_research": True,
            "use_web": not wants_documents or wants_both,
            "use_documents": wants_documents,
            "document_source": document_source,
        }

    if plan["document_source"]:
        pdf_label = Path(plan["document_source"]).name
    elif plan["use_documents"]:
        pdf_label = "all local PDFs"
    else:
        pdf_label = "not used"

    print(
        "[Planner] "
        f"web={plan['use_web']}, "
        f"PDFs={plan['use_documents']}, "
        f"selected_pdf={pdf_label}"
    )
    return plan


# ==========================================
# 6. NODE 2: RESEARCHER
# ==========================================


def researcher_node(state: AgentState) -> dict[str, object]:
    """Call only the tools selected by the planner and number their results."""
    results = []
    if state["use_web"]:
        print("[Tool Called] Tavily web search")
        results.extend(search_web(state["question"]))
    if state["use_documents"]:
        selected_pdf = state["document_source"]
        label = Path(selected_pdf).name if selected_pdf else "local PDFs"
        print(f"[Tool Called] PDF search: {label}")
        results.extend(search_documents(state["question"], selected_pdf))

    # Keep evidence and references in the same order so [n] points to source [n].
    passages = []
    citations = []

    for number, (title, content, location) in enumerate(results, start=1):
        passages.append(f"[{number}] {content}")
        citations.append(f"[{number}] {title} - {location}")

    research = "\n\n".join(passages) or "No research results were found."
    return {"research": research, "sources": citations}


# ==========================================
# 7. NODE 3: RESPONDER
# ==========================================


def responder_node(state: AgentState) -> dict[str, object]:
    """Build the model prompt, produce the answer, and update chat history."""
    # Combine the question, evidence, and references so the model can cite its
    # sources and explain when the retrieved information is not enough.
    source_list = "\n".join(state["sources"]) or "No sources were found."
    prompt = (
        f"Question: {state['question']}\n\n"
        f"Research:\n{state['research']}\n\n"
        f"Sources:\n{source_list}\n\n"
        "Answer clearly using the research. Cite sources as [1], [2]. "
        "Do not invent sources, and explain if the evidence is insufficient."
    )

    # Send earlier turns first, then the current research prompt, to preserve context.
    request_succeeded = True
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful research assistant.",
                },
                *state["history"],
                {"role": "user", "content": prompt},
            ],
        )
        answer = response.choices[0].message.content or ""
    except APIStatusError as error:
        request_succeeded = False
        if error.status_code == 404:
            answer = (
                f"Model or API endpoint not found. Check MODEL ({MODEL}) "
                f"and BASE_URL ({BASE_URL}) in .env."
            )
        elif error.status_code == 503:
            answer = (
                "The AI service is temporarily unavailable (503). "
                "Please try again shortly; your previous conversation is still available."
            )
        else:
            answer = f"The AI request failed with status {error.status_code}: {error}"
    except APIError as error:
        request_succeeded = False
        answer = f"Could not connect to the AI service: {error}"

    if request_succeeded:
        # Include references only when the model produced an answer.
        if state["sources"]:
            answer += "\n\nSources:\n" + source_list

        # Save both sides of this exchange for the next turn.
        history = state["history"] + [
            {"role": "user", "content": state["question"]},
            {"role": "assistant", "content": answer},
        ]
    else:
        # Do not let a transient API failure become part of the model's context.
        history = state["history"]

    return {"answer": answer, "history": history}


# ==========================================
# 8. BUILD LANGGRAPH WORKFLOW
# ==========================================


def choose_next_node(state: AgentState) -> str:
    """Use the planner's decision to route to research or directly to the answer."""
    return "researcher" if state["should_research"] else "responder"


# Register the three functions as graph nodes and connect their execution order.
graph = StateGraph(AgentState)
graph.add_node("planner", planner_node)
graph.add_node("researcher", researcher_node)
graph.add_node("responder", responder_node)

graph.add_edge(START, "planner")
# The planner's flag chooses whether to research or reuse the existing context.
graph.add_conditional_edges(
    "planner",
    choose_next_node,
    {
        "researcher": "researcher",
        "responder": "responder",
    },
)
graph.add_edge("researcher", "responder")
graph.add_edge("responder", END)

app = graph.compile()


# ==========================================
# 9. RUN THE CHAT PROGRAM
# ==========================================


def run_chat() -> None:
    """Run the chat and carry its recent conversation state between turns."""
    global pdf_index
    # Prepare PDF search once; each new question can then reuse the same index.
    pdf_index = load_documents()

    # Keep state in memory while this chat runs so follow-ups can reuse it.
    history: list[dict[str, str]] = []
    use_web = False
    use_documents = False
    document_source: str | None = None
    research = ""
    sources: list[str] = []
    print("Research Agent ready. Type 'quit' to exit.")

    while True:
        question = input("\nYou: ").strip()
        if question.lower() == "quit":
            print("\nAI: Bye!!! Have a great day! 😊")
            break
        if not question:
            continue

        # Each invocation gets a complete starting state. The planner changes the
        # routing flag; research results replace these saved values for new topics.
        result = app.invoke(
            {
                "question": question,
                "history": history,
                "should_research": True,
                "use_web": use_web,
                "use_documents": use_documents,
                "document_source": document_source,
                "research": research,
                "sources": sources,
                "answer": "",
            }
        )
        # Save the graph's updates for the next invocation. Keep only the latest
        # ten messages (about five exchanges) to limit prompt history.
        history = result["history"][-10:]
        use_web = result["use_web"]
        use_documents = result["use_documents"]
        document_source = result["document_source"]
        research = result["research"]
        sources = result["sources"]
        print(f"\nAI: {result['answer']}")


if __name__ == "__main__":
    # Defining/importing this file builds the graph; running it starts the chat loop.
    run_chat()

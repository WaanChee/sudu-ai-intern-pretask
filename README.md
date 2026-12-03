# AI Research Agent

A command-line research assistant built with Python and LangGraph. It can search
the web with Tavily, retrieve relevant passages from local PDFs, cite its sources,
and use recent conversation turns as context.

## Requirements

- Python 3.10 or newer
- A Gemini API key (or another OpenAI-compatible provider)
- A Tavily API key for web searches

## Setup

1. Open a terminal in the project folder and create a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   In Git Bash, activate it with:

   ```bash
   source .venv/Scripts/activate
   ```

2. Install the project packages:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Create a `.env` file in the project folder with your API settings:

   ```dotenv
   API_KEY=your_gemini_api_key
   BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
   MODEL=gemini-3.1-flash-lite
   TAVILY_API_KEY=your_tavily_api_key
   ```

   Keep `.env` private; do not commit real API keys. `TAVILY_API_KEY` is only
   needed for web searches. The model API key is required to generate answers.

4. Put any PDFs you want to search in the `documents` folder. On startup, the
   program extracts and chunks their text, then embeds the chunks for local
   similarity search. The embedding model may need to download the first time.

## Run

From the project folder:

```powershell
python main3.py
```

Type `quit` to end the chat.

## How source selection works

- Mention a PDF, document, file, or report to search local PDFs without calling
  web search. Include the PDF's title to restrict retrieval to that file.
- A general research question uses web search.
- Ask for both, for example, "Compare my Enneagram PDF with online sources," to
  use both tools.
- Start a follow-up with a phrase such as “Tell me more” to reuse the previous
  answer and research without another search.

The graph has three nodes: **planner** chooses a route, **researcher** calls the
selected search tool(s), and **responder** writes an answer with citations.
Conversation history and the latest research are kept in memory for the current
chat session; they are not saved after the program exits.

## Notes

- Web results require a working Tavily API key and internet access.
- If the model returns a 404, check `MODEL`, `BASE_URL`, and `API_KEY` in `.env`.
- `main3.py` uses `pypdf` and `sentence-transformers` directly for PDF retrieval.
  The `faiss-cpu`, `langchain-community`, and `langchain-huggingface` requirements
  remain for the older `main2.py` script.

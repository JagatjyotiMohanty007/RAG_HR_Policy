# RAG_HR_Policy

A local, single-user Streamlit document assistant. Python 3.12 recommended.

## Windows
Extract the ZIP and double-click Start-Windows.bat. It uses Python on PATH, creates a virtual environment, installs dependencies and starts the app on localhost. Keep the console open. Stop with Ctrl+C.

## Manual setup
From the folder containing streamlit_app.py run

    python -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    .venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.address 127.0.0.1

On Linux/macOS replace .venv\Scripts\python.exe with .venv/bin/python.

## Try it
1. Choose Groq and paste your key from https://console.groq.com/keys in the sidebar. Alternatively copy .env.example to .env and set GROQ_API_KEY. Choose a model available to your account. Use Custom for a different chat model ID.
2. For local generation instead, install Ollama from https://ollama.com and run `ollama pull llama3.2:3b`. Start Ollama, choose Ollama and detect installed models. Select a chat model.
3. Keep Local term counts for offline lexical retrieval. For semantic + keyword search, first run `ollama pull nomic-embed-text` and select Ollama hybrid before indexing. Ollama must be running for hybrid queries even when Groq generates the answer. Re-index to change an existing file's encoder.
4. Upload sample.txt and click Index files. Ask “When is the Orion review meeting?” Check Tuesday at 10 AM against passage [1]. Ask "What is the cafeteria menu?" to exercise the no-match response.
5. Upload PDF, DOCX, UTF-8 TXT or Markdown files up to 20 MB each. Select one or more saved documents. Use Manage saved documents to remove an index. A matching filename replaces its prior passages only after confirmation and successful processing.

## Design and limits
The app package replaces the original six scripts and fixes the retrevial.py spelling to retrieval.py. The pipeline extracts PDF pages separately and keeps DOCX body paragraphs and table rows. It splits by boundaries at up to 900 characters with 140 characters of overlap. SQLite stores text, filename, page, passage number, encoder and vectors in data/library.sqlite3. Original binaries are not saved. Existing legacy databases are untouched. Re-upload legacy documents once.

Search scans selected passages and combines cosine similarity (70%) and query term coverage (30%). Hybrid mode uses a heuristic similarity cutoff of 0.45 for passages with no matching terms. Local term counts can miss synonyms. Scores from mixed encoders are approximate. The model receives only the top passages plus the question and instructions. Summary requests cover retrieved excerpts only. Check citations against the displayed excerpts, since generation can make mistakes. Blank pages are skipped. Scans require separate OCR.

Treat the database as sensitive plaintext. Anyone with access to this installation can read saved passages. Use locally only. Groq sends retrieved content and questions to the cloud. Ollama sends inputs to OLLAMA_HOST, which defaults to localhost. Use a trusted server. Chat history is session-only. Each query is standalone.

## Tests
Run `python -m unittest -v` using the virtual environment. Tests use temporary SQLite storage and mock provider responses. No API keys or model downloads are required for tests.
<img width="932" height="476" alt="image" src="https://github.com/user-attachments/assets/ae4994d3-8910-4278-9cc6-4f9901472f07" />

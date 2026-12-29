# AI Document Assistant

Ask questions about PDF, DOCX, TXT and MD files, from your computer or Google Drive.

## Run it
Use Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create `.streamlit/secrets.toml` next to `app.py` (get a key at https://console.groq.com):

```toml
GROQ_API_KEY = "your-key-here"
```

Add `.streamlit/secrets.toml` to `.gitignore`. Then:

```bash
streamlit run app.py
```

The first run downloads the embedding model (about 90 MB), and installing PyTorch can take a while.
On Streamlit Community Cloud, choose Python 3.12 and paste the key under the app's **Secrets**.

## How it works
1. **Extract**: one function per file type. Filename is kept, plus page number for PDFs.
2. **Chunk**: 800 characters with 150 overlap, each with its metadata.
3. **Embed**: `all-MiniLM-L6-v2` turns chunks into vectors, stored in a FAISS index.
4. **Search**: hybrid score = 0.7 × semantic + 0.3 × keyword.
5. **Answer**: the top 5 chunks go to Groq (`openai/gpt-oss-120b`), followed by the sources.

Documents are processed only when you click **Process documents**. Results are kept in
`st.session_state`; the model and embeddings are cached. They are lost when the app restarts.

## Google Drive
Share the file or folder as **Anyone with the link**. Private files are not supported.
Very large folders, or Google's download limits, can make loading fail.

## Limits
- Scanned (image-only) PDFs need OCR, which is not included.
- Page numbers are only available for PDFs.
- The embedding model works best with English.
- Retrieved text is sent to Groq, so check that this is acceptable for private documents.
- Model names change: check https://console.groq.com/docs/deprecations and edit `GROQ_MODEL` if needed.

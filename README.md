<div align="center">

<img src="docs/banner.svg" width="900" alt="DocChat: ask your documents, check every answer">

<br>

<img src="https://img.shields.io/badge/Python-3.10+-4F46E5?style=flat-square&labelColor=232326" alt="Python 3.10+">
<img src="https://img.shields.io/badge/Streamlit-1.68+-4F46E5?style=flat-square&labelColor=232326" alt="Streamlit 1.68+">
<img src="https://img.shields.io/badge/Model-Gemini-4F46E5?style=flat-square&labelColor=232326" alt="Google Gemini">

<p>
<a href="#getting-started"><b>Getting started</b></a> &nbsp;·&nbsp; <a href="#features"><b>Features</b></a> &nbsp;·&nbsp; <a href="#privacy"><b>Privacy</b></a> &nbsp;·&nbsp; <a href="#troubleshooting"><b>Troubleshooting</b></a> &nbsp;·&nbsp; <a href="#reference"><b>Reference</b></a> &nbsp;·&nbsp; <a href="#development"><b>Development</b></a>
</p>

<br>

<img src="docs/chat.png" width="900" alt="An answer with numbered citations and the passages behind them">

</div>

<br>

## Getting started

You need **Python 3.10+** and a free [Gemini API key](https://aistudio.google.com/apikey).
Open a terminal in the project folder.

**1. Install**

Windows:

```bash
python -m venv Env
Env\Scripts\activate
pip install -r requirements.txt
```

macOS or Linux:

```bash
python3 -m venv Env
source Env/bin/activate
pip install -r requirements.txt
```

**2. Run**

```bash
streamlit run app.py
```

**3. Use**

| Step | Where | What to do |
|:---:|---|---|
| 1 | **Settings** | Paste your Gemini key |
| 2 | **Library** | Add files, web pages or notes |
| 3 | **Chat** | Ask a question, then open **Sources** to check the answer |

## Features

<table>
<tr>
<td align="center" width="33%">
<br>
<img src="docs/icons/cite.svg" width="40" alt="">
<br><br>
<b>Cited answers</b>
<br>
<sub>See the passage behind each claim, with its page and section.</sub>
<br><br>
</td>
<td align="center" width="33%">
<br>
<img src="docs/icons/files.svg" width="40" alt="">
<br><br>
<b>Many formats</b>
<br>
<sub>PDF, Office, EPUB, web pages, code, images and audio.</sub>
<br><br>
</td>
<td align="center" width="33%">
<br>
<img src="docs/icons/search.svg" width="40" alt="">
<br><br>
<b>Hybrid search</b>
<br>
<sub>Matches meaning as well as exact names and numbers.</sub>
<br><br>
</td>
</tr>
<tr>
<td align="center" width="33%">
<br>
<img src="docs/icons/base.svg" width="40" alt="">
<br><br>
<b>Knowledge bases</b>
<br>
<sub>Keep projects apart and choose which documents to use.</sub>
<br><br>
</td>
<td align="center" width="33%">
<br>
<img src="docs/icons/chat.svg" width="40" alt="">
<br><br>
<b>Saved chats</b>
<br>
<sub>Pin them, delete them or export to Markdown.</sub>
<br><br>
</td>
<td align="center" width="33%">
<br>
<img src="docs/icons/globe.svg" width="40" alt="">
<br><br>
<b>18 answer languages</b>
<br>
<sub>Interface in 6 languages, with right-to-left support.</sub>
<br><br>
</td>
</tr>
</table>

<table>
<tr>
<td width="50%"><img src="docs/library.png" alt="The Library page with three documents"></td>
<td width="50%"><img src="docs/light.png" alt="A cited answer in the light theme"></td>
</tr>
<tr>
<td align="center"><sub>Your library</sub></td>
<td align="center"><sub>Light theme</sub></td>
</tr>
</table>

## How it works

```mermaid
flowchart LR
    A[Your content] --> B[Split into passages] --> C[(Knowledge base)]
    Q[Your question] --> D[Find relevant passages]
    C --> D --> E[Gemini writes a cited answer]
```

## Privacy

Your questions, document text, scans, images and audio are sent to Google Gemini. On the free tier,
Google may use them to improve its products, so **do not add confidential material**.

DocChat has no login. It is meant for one person on their own computer.

## Troubleshooting

| Problem | What to try |
|---|---|
| The key is rejected | Copy it again from Google AI Studio and paste it in **Settings** |
| Rate limit or quota reached | Wait a minute, or add fewer documents at once. Free keys also have daily limits |
| The chat model is not available | Choose another model in **Settings** |
| A web page has no readable text | It may need JavaScript. Save its text and add it as a note |
| An intranet address is blocked | Set `RAG_ALLOW_PRIVATE_URLS=1` if you trust the address |
| Nothing relevant is found | Rephrase, switch on more documents, or lower **Match strictness** |

## Reference

<details>
<summary>Configuration</summary>

| Environment variable | Default | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | none | API key, instead of entering it in Settings |
| `GEMINI_CHAT_MODEL` | `gemini-3.5-flash-lite` | Default chat model |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model for new knowledge bases |
| `GEMINI_EMBEDDING_DIM` | `768` | Embedding size for new knowledge bases |
| `RAG_DATA_DIR` | `knowledge_bases` | Where knowledge bases, chats and preferences are saved |
| `RAG_ALLOW_PRIVATE_URLS` | unset | Set to `1` to allow intranet URLs |

A knowledge base keeps its embedding model. To switch models, create a new one.

</details>

<details>
<summary>Limitations</summary>

- Images, audio and scanned PDFs must be under about 18 MB. Split very long ones.
- Office and EPUB files must be under 200 MB when unpacked.
- Only the first 200,000 CSV rows, or 100,000 rows per Excel sheet, are read.
- In PDFs that mix text and scanned pages, only the text pages are read.
- Word headers, footers and footnotes are not read.
- Help tooltips are in English only.
- Changing the theme reloads the page.
- Run one Streamlit process per data folder.
- Free-tier rate limits apply.

</details>

<details>
<summary>Security</summary>

- Document text is treated as data, and images are disabled in generated text.
- No prompt-injection defence is complete. Check links before opening them.
- Before hosting DocChat, add authentication, give each user a separate `RAG_DATA_DIR`, and
  protect URL fetching against DNS rebinding and proxies.

</details>

## Development

Run the tests, no API key needed:

```bash
python test_docchat.py
```

| File | Responsibility |
|---|---|
| `app.py` | Entry point and navigation |
| `page_chat.py`, `page_library.py`, `page_settings.py` | The three pages |
| `common.py` | Shared state, sidebar and dialogs |
| `pipeline.py` | Ingestion, retrieval and prompts |
| `loaders.py` | File and web parsing, chunking |
| `kbstore.py` | Storage and hybrid search |
| `gemini_client.py` | Gemini API access |
| `chats.py` | Saved conversations |
| `i18n.py` | Interface text |

## Credits

- Design adapted from [unslop](https://github.com/heydamir/unslop) by Damir Sokolovsky,
  under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Tokens and styles were modified for Streamlit.
- Code follows [ponytail](https://github.com/DietrichGebert/ponytail) by DietrichGebert.
- [Geist and Geist Mono](https://github.com/vercel/geist-font) by The Geist Project Authors, and
  [Instrument Serif](https://github.com/Instrument/instrument-serif) by The Instrument Serif Project Authors,
  under the [SIL Open Font License](static/licenses/).

## License

DocChat is released under the [MIT License](LICENSE). Bundled fonts keep their own license, listed above.
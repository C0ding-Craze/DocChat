"""Run: python test_docchat.py"""
import io
import os
import tempfile
import zipfile
from pathlib import Path

os.environ["RAG_DATA_DIR"] = tempfile.mkdtemp()
os.environ.pop("GOOGLE_API_KEY", None)

from streamlit.testing.v1 import AppTest  # noqa: E402

import chats  # noqa: E402
import kbstore  # noqa: E402
import loaders  # noqa: E402
import pipeline  # noqa: E402

data = os.environ["RAG_DATA_DIR"]

odt = io.BytesIO()
with zipfile.ZipFile(odt, "w") as z:
    z.writestr("content.xml", '<a xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">'
               '<text:p>Revenue<text:tab/>500<text:line-break/>Cost<text:s text:c="2"/>9</text:p></a>')
assert loaders.load_bytes("a.odt", odt.getvalue()).segments[0].text == "Revenue\t500\nCost  9"

kbstore.KnowledgeBase.create(data, "Alpha", "m", 8)
beta = kbstore.KnowledgeBase.create(data, "Beta", "m", 8)
cid = chats.new_id()
chats.save(data, {"id": cid, "title": "$5 or $10", "kb": beta.slug,
                  "turns": [{"q": "q", "a": "ans", "sources": []}]})
at = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=30).run()
assert at.button(key=f"open_{cid}").label == r"\$5 or \$10"
at.button(key=f"open_{cid}").click().run()
at.run()
assert at.session_state.kb_slug == beta.slug and len(at.session_state.chat) == 1, "chat was lost"

# deleting the open chat's base must not carry that chat into another base
at.session_state.goto = "library"
at.run()
at.checkbox(key=f"sure_{beta.slug}").check().run()
next(b for b in at.button if "Delete permanently" in b.label).click().run()
assert at.session_state.kb_slug != beta.slug and at.session_state.chat == []
import i18n  # noqa: E402
assert all(set(i18n._TEXT[code]) == set(i18n.EN) for code in i18n.LANGS), "missing translation"

# settings and the chosen base survive a reload; the key is never written
(Path(data) / "_prefs.json").write_text('{"k": 9, "api_key": "no", "kb": "%s"}' % at.session_state.kb_slug, encoding="utf-8")
fresh = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=30).run()
assert fresh.session_state.cfg["k"] == 9 and fresh.session_state.kb_slug == at.session_state.kb_slug
assert fresh.session_state.cfg["api_key"] == ""

# two untitled notes are two documents
class FakeGemini:
    def embed_documents(self, texts, progress=None):
        return kbstore.normalise([[1.0] * 8 for _ in texts])


notes = kbstore.KnowledgeBase.create(data, "Notes", "m", 8)
for body in ("first note", "second note"):
    pipeline.ingest(notes, FakeGemini(), [pipeline.Item(label="", text=body)])
assert sorted(d["name"] for d in notes.docs.values()) == ["Pasted note", "Pasted note 2"]

# a later doubled quote survives the CSV sniffer
rows = "id,note\n" + '1,"a, b"\n' * 600 + '2,"say ""yes"", ok"\n'
assert 'note: say "yes", ok' in loaders.load_bytes("a.csv", rows.encode()).segments[-1].text
loaders.MAX_CSV_ROWS = 3
assert "only the first" in loaders.load_bytes("b.csv", b"a\n1\n2\n3\n4\n").note

# web pages: every article is read; a title alone is not content
assert "second" in str(loaders.html_to_segments("<article>first</article><article>second</article>")[1])
assert loaders.html_to_segments("<title>App</title><div></div>")[1] == []
assert kbstore.slugify("CON") == "con-kb"

# opening a chat from the URL must not queue a page jump
kb_slug = at.session_state.kb_slug
linked = chats.new_id()
chats.save(data, {"id": linked, "title": "x", "kb": kb_slug, "turns": [{"q": "q", "a": "a", "sources": []}]})
link = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=30)
link.query_params["chat"] = linked
link.run()
assert "goto" not in link.session_state
print("ok")

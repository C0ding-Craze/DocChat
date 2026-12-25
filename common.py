"""State, knowledge-base loading, the sidebar and the dialogs shared by every page."""
import html
import json
import os
import secrets
import time
from pathlib import Path

import streamlit as st

import chats
import gemini_client
import i18n
import kbstore
import pipeline

DATA_DIR = Path(os.getenv("RAG_DATA_DIR", "knowledge_bases"))
HERE = Path(__file__).parent
ss = st.session_state
PAGES = {}                      # filled by app.py: {"chat": page, "library": page, "settings": page}
OK, INFO, TRASH = ":material/check_circle:", ":material/info:", ":material/delete:"
AVATAR, USER_AVATAR = ":material/chat:", ":material/person:"   # app.css draws the app icon's shape over AVATAR
BRAND = ('<div class="dc-brand"><img class="dc-mark" src="app/static/icon.svg" width="28" '
         'height="28" alt=""><span>DocChat</span></div>')
KEY_URL = "https://aistudio.google.com/apikey"
ANSWER_LANG = {"auto": "", **{code: english for code, (english, _) in i18n.ANSWER_LANGS.items()}}
DEFAULTS = dict(lang="en", answer_lang="auto", grounded=True, detail="Balanced", show_sources=True,
                k=5, hybrid=True, rerank=False, min_rel=0.2, chat_model=None, api_key="")
_HANDOVER = {}   # one-time tokens that carry the API key across a theme reload (memory only)


def t(key, **kw):
    return i18n.tr(ss.cfg["lang"], key, **kw)


# ------------------------------------------------------------------- state
def _prefs_file():
    return DATA_DIR / "_prefs.json"


def save_prefs():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    _prefs_file().write_text(json.dumps({**{k: v for k, v in ss.cfg.items() if k != "api_key"},
                                          "kb": ss.get("kb_slug")}), encoding="utf-8")


def init():
    if "cfg" not in ss:
        ss.cfg = dict(DEFAULTS)
        try:
            saved = json.loads(_prefs_file().read_text(encoding="utf-8"))
            for k, default in DEFAULTS.items():
                v = saved.get(k)
                if k != "api_key" and type(v) is (str if default is None else type(default)):
                    ss.cfg[k] = v
            ss.kb_slug = saved.get("kb")
        except Exception:  # noqa: BLE001
            pass
        if ss.cfg["lang"] not in i18n.LANGS:
            ss.cfg["lang"] = "en"
        token = st.query_params.get("r")
        if token:
            data = _HANDOVER.pop(token, None)
            if data and time.time() - data["ts"] < 120:
                ss.cfg["api_key"] = data["key"]
            del st.query_params["r"]
        ss.pending_chat = st.query_params.get("chat")
    for key, value in (("chat", []), ("chat_id", None), ("chat_title", None), ("notes", []),
                       ("toasts", []), ("excluded", set()), ("rm", None)):
        ss.setdefault(key, value)


def setting(fn, name, label, **kw):
    """A settings widget whose value lives in ss.cfg. Widget state is dropped while another page
    is showing, so the page that reads a setting never reads the widget itself."""
    # the language is part of the key so translated option labels are re-read, not kept from the old widget
    key, cur = f"w_{name}_{ss.cfg['lang']}", ss.cfg[name]
    if fn in (st.radio, st.selectbox):
        options = list(kw["options"])
        if cur not in options and cur is not None:
            options.append(cur)   # a model id typed by hand
        kw["options"] = options
        kw["index"] = options.index(cur) if cur in options else 0
    elif fn is st.segmented_control:
        kw["default"] = cur
    else:
        kw["value"] = cur

    value = fn(label, key=key, **kw)
    # Read the returned value rather than using on_change: when the interface language changes,
    # Streamlit re-registers the re-labelled widgets and fires their callbacks with display text.
    if value is not None and value != cur:
        ss.cfg[name] = value
        if name != "api_key":
            save_prefs()
        if name == "lang":
            st.rerun()
    return ss.cfg[name]


def api_key():
    return ss.cfg["api_key"] or os.getenv("GOOGLE_API_KEY", "")


def skeleton(slot, label, kind="text"):
    """Grey placeholder bars in an st.empty() slot; whatever is written there next replaces them."""
    bars = "<i></i>" * (3 if kind == "text" else 1)
    slot.html(f'<div class="dc-skel dc-skel-{kind}" role="status" aria-label="{html.escape(label)}">{bars}</div>')


def notify(msg, icon=OK):
    ss.toasts.append((msg, icon))


def flush_toasts():
    for msg, icon in ss.toasts:
        st.toast(msg, icon=icon)
    ss.toasts = []


def go(page):
    ss.goto = page


def go_key():
    """To the Gemini key field: Settings opens with that card first, ringed and focused."""
    ss.focus_key = True
    ss.goto = "settings"


@st.cache_data(ttl=3600, show_spinner=False)
def cached_models(key):   # errors propagate, so a failed lookup is never cached
    return gemini_client.list_chat_models(key)


def chat_models(key):
    try:
        models = cached_models(key)
    except Exception:  # noqa: BLE001  (a failed lookup must never block the app)
        models = list(gemini_client.CHAT_MODELS)
    default = gemini_client.DEFAULT_CHAT_MODEL
    if os.getenv("GEMINI_CHAT_MODEL") or default in models:
        models = [default] + [m for m in models if m != default]
    return models


@st.cache_resource(show_spinner=False)
def get_gemini(key, chat_model, embed_model, dim):
    return gemini_client.Gemini(key, chat_model, embed_model, dim)


def options(kb):
    c = ss.cfg
    on = [i for i in kb.docs if i not in ss.excluded]
    return pipeline.Options(k=c["k"], hybrid=c["hybrid"], rerank=c["rerank"], min_relevance=c["min_rel"],
                            doc_ids=[] if len(on) == len(kb.docs) else on, grounded=c["grounded"],
                            detail=c["detail"], language=ANSWER_LANG[c["answer_lang"]])


# ------------------------------------------------------------ conversations
def new_chat():
    ss.chat, ss.chat_id, ss.chat_title = [], None, None
    st.query_params.pop("chat", None)
    go("chat")


def open_chat(chat_id):
    c = chats.load(DATA_DIR, chat_id)
    if not c:
        return False
    ss.chat, ss.chat_id, ss.chat_title = c["turns"], c["id"], c["title"]
    if c["kb"] in [s for s, _ in kbstore.list_kbs(DATA_DIR)]:
        ss.kb_slug = c["kb"]
    else:
        notify(t("base_gone"), INFO)
    st.query_params["chat"] = c["id"]
    go("chat")
    return True


def save_chat(kb_slug):
    if not ss.chat_id:
        ss.chat_id = chats.new_id()
        ss.chat_title = chats.title_from(ss.chat[0]["q"])
    old = chats.load(DATA_DIR, ss.chat_id) or {}
    chats.save(DATA_DIR, {"id": ss.chat_id, "title": ss.chat_title, "kb": kb_slug, "turns": ss.chat,
                          "pinned": bool(old.get("pinned"))})
    st.query_params["chat"] = ss.chat_id


def delete_chat(chat_id):
    chats.delete(DATA_DIR, chat_id)
    if chat_id == ss.chat_id:
        new_chat()


def toggle_pin(chat_id):
    c = chats.load(DATA_DIR, chat_id)
    if c:
        c["pinned"] = not c.get("pinned")
        chats.save(DATA_DIR, c, touch=False)   # pinning must not reorder the unpinned list


# ----------------------------------------------------------- knowledge bases
def create_kb(name):
    kb = kbstore.KnowledgeBase.create(DATA_DIR, name, gemini_client.DEFAULT_EMBED_MODEL,
                                      gemini_client.EMBED_DIM)
    ss.kb_slug = kb.slug
    return kb


def ensure_kb():
    """The active knowledge base, plus every base's slug and name. Stops the run if it is damaged."""
    kbs = kbstore.list_kbs(DATA_DIR)
    if not kbs:
        create_kb("My documents")
        kbs = kbstore.list_kbs(DATA_DIR)
    slugs, names = [s for s, _ in kbs], dict(kbs)
    if ss.get("pending_chat"):
        pending, ss.pending_chat = ss.pending_chat, None
        open_chat(pending)
        ss.pop("goto", None)   # the URL already chose the page; don't jump on the next click
    if ss.get("kb_slug") not in slugs:
        ss.kb_slug = slugs[0]
    if ss.get("kb_loaded") == ss.kb_slug:
        try:
            ss.kb.refresh()   # pick up changes made in another tab
        except kbstore.KBError:
            ss.pop("kb_loaded")
    if ss.get("kb_loaded") != ss.kb_slug:
        try:
            ss.kb = kbstore.KnowledgeBase.load(DATA_DIR / ss.kb_slug)
        except kbstore.KBError as e:
            # Without this screen a damaged base would block the whole app, sidebar included.
            st.title(t("cant_open"), anchor=False)
            st.error(str(e))
            st.caption(t("kb_err_hint"))
            others = [s for s in slugs if s != ss.kb_slug]
            if others:
                pick = st.selectbox(t("open_other"), others, format_func=names.get)
                if st.button(t("open"), icon=":material/folder_open:"):
                    ss.kb_slug = pick
                    st.rerun()
            sure = st.checkbox(t("understand"))
            if st.button(":red[" + t("delete_base") + "]", disabled=not sure):
                kbstore.delete_kb(DATA_DIR, ss.kb_slug)
                st.rerun()
            st.stop()
        ss.kb_loaded = ss.kb_slug
        ss.excluded = set()
        save_prefs()
    return ss.kb, slugs, names


def delete_current_kb():
    name = ss.kb.name
    try:
        kbstore.delete_kb(DATA_DIR, ss.kb_slug)
    except kbstore.KBError:
        pass   # already deleted from another tab
    for k in ("kb_slug", "kb", "kb_loaded"):
        ss.pop(k, None)
    ss.chat, ss.chat_id, ss.chat_title = [], None, None
    st.query_params.pop("chat", None)
    notify(t("deleted", name=pipeline.md_escape(name)), TRASH)


def remove_doc(doc):
    ss.rm = None
    with kbstore.LOCK:
        ss.kb.refresh()
        ss.kb.remove_document(doc["id"])
        ss.kb.overview = None
        ss.kb.save()
    ss.excluded.discard(doc["id"])
    notify(t("removed", name=pipeline.md_escape(doc["name"][:40])), TRASH)


# ------------------------------------------------------------------ dialogs
def new_kb_dialog():
    st.dialog(t("new_kb"))(_new_kb)()


def _new_kb():
    with st.form("new_kb", border=False):
        name = st.text_input(t("kb_name"), placeholder="")
        if st.form_submit_button(t("create"), type="primary", use_container_width=True):
            if name.strip():
                create_kb(name.strip())
                new_chat()
                notify(t("created", name=pipeline.md_escape(name.strip())), ":material/library_add:")
                st.rerun()
            st.error(t("enter_name"))


def add_dialog(kb):
    st.dialog(t("add_content"), width="large")(_add_content)(kb)


def _add_content(kb):
    key = api_key()
    if not key:
        st.warning(t("need_key"))
        st.link_button(t("get_key"), KEY_URL, icon=":material/open_in_new:")
        st.button(t("set_key"), icon=":material/key:", type="primary", on_click=go_key)
        return
    tab_files, tab_web, tab_text = st.tabs([t("files_tab"), t("web_tab"), t("text_tab")])
    with tab_files:
        files = st.file_uploader(
            t("drop"), accept_multiple_files=True, key=f"files_{ss.get('upl', 0)}")
        st.caption(t("upload_note"))
    with tab_web:
        urls = st.text_area(t("urls"), placeholder="https://example.com/article", height=120)
    with tab_text:
        note_title = st.text_input(t("title"))
        note_body = st.text_area(t("text"), height=200)
    make_overview = st.checkbox(t("overview"), value=True, help=t("overview_help"))
    if st.button(t("add_btn"), type="primary", use_container_width=True):
        items = [pipeline.Item(label=f.name, data=f.getvalue()) for f in (files or [])]
        items += [pipeline.Item(label=u, url=u)
                  for u in dict.fromkeys(u.strip() for u in urls.splitlines() if u.strip())]
        if note_body.strip():
            items.append(pipeline.Item(label=note_title.strip(), text=note_body))
        if not items:
            st.error(t("nothing"))
            return
        gem = get_gemini(key, ss.cfg["chat_model"] or gemini_client.DEFAULT_CHAT_MODEL,
                         kb.embed_model, kb.dim)
        bar = st.progress(0.0, text=t("starting"))
        report = pipeline.ingest(kb, gem, items,
                                 progress=lambda f, msg: bar.progress(min(f, 1.0), text=msg[:90]))
        if make_overview and (report["added"] or report["updated"]):
            bar.progress(1.0, text=t("writing"))
            try:
                pipeline.make_overview(kb, gem)
            except Exception as e:  # noqa: BLE001
                ss.notes.append(("warning", t("overview_failed") + " " + gemini_client.friendly_error(e)))
        for k in ("added", "updated"):
            done = report[k]
            if done:
                notify(t(f"{k}_one", name=pipeline.md_escape(done[0])) if len(done) == 1
                       else t(f"{k}_n", n=len(done)))
        if report["skipped"]:
            notify(t("up_to_date") + " " + pipeline.md_escape(", ".join(report["skipped"])), INFO)
        for label, why in report["failed"]:
            ss.notes.append(("error", pipeline.md_escape(f"{label}: {why}")))
        ss.upl = ss.get("upl", 0) + 1
        st.rerun()


# ------------------------------------------------------------------ sidebar
def sidebar(slugs, names, current):
    with st.sidebar:
        st.html(BRAND)
        st.button(t("new_chat"), icon=":material/edit_square:", type="primary",
                  use_container_width=True, on_click=new_chat)

        choice = st.selectbox(t("kb"), slugs, index=slugs.index(ss.kb_slug), format_func=names.get,
                              key=f"kb_pick_{ss.kb_slug}")   # keyed by base so it follows open_chat
        if choice != ss.kb_slug:
            ss.kb_slug = choice
            new_chat()
            st.rerun()

        saved = chats.list_chats(DATA_DIR)
        with st.container(key="hist"):
            if not saved:
                st.html(f'<div class="dc-label">{html.escape(t("chats"))}</div>')
                st.caption(t("no_chats"))
            for label, group in ((t("pinned"), [c for c in saved if c["pinned"]]),
                                 (t("chats"), [c for c in saved if not c["pinned"]])):
                if not group:
                    continue
                st.html(f'<div class="dc-label">{html.escape(label)}</div>')
                for c in group[:ss.get("chat_limit", 60)]:
                    on = c["id"] == ss.chat_id
                    with st.container(key=f"{'crowon' if on else 'crow'}_{c['id']}"):
                        a, b = st.columns([7, 1.4], vertical_alignment="center")
                        a.button(pipeline.md_escape(c["title"]), key=f"open_{c['id']}", type="tertiary", use_container_width=True,
                                 icon=":material/push_pin:" if c["pinned"] else None,
                                 on_click=open_chat, args=(c["id"],), help=names.get(c["kb"], c["kb"]))
                        with b.popover(":material/more_horiz:", help=t("more"), use_container_width=True):
                            st.button(t("unpin") if c["pinned"] else t("pin"), key=f"pin_{c['id']}",
                                      icon=":material/push_pin:", on_click=toggle_pin, args=(c["id"],),
                                      use_container_width=True)
                            st.button(":red[" + t("delete") + "]", key=f"del_{c['id']}",
                                      icon=":material/delete:", on_click=delete_chat, args=(c["id"],),
                                      use_container_width=True)
            if len(saved) > ss.get("chat_limit", 60):
                st.button(t("more_chats"), type="tertiary", on_click=lambda: ss.update(chat_limit=ss.get("chat_limit", 60) + 60))
        with st.container(key="sb_bottom"):
            c1, c2, c3, _ = st.columns([1, 1, 1, 2])
            for col, page, icon in ((c1, "library", ":material/folder_open:"),
                                    (c2, "settings", ":material/settings:")):
                col.button(icon, key=f"nav_{page}", help=t(page), on_click=go, args=(page,),
                           type="secondary" if current == page else "tertiary")
            c3.download_button(":material/download:", pipeline.export_markdown(ss.kb.name, ss.chat),
                               file_name="conversation.md", mime="text/markdown", help=t("export"),
                               key="nav_export", type="tertiary", disabled=not ss.chat)


def theme_switch(target):
    """Streamlit offers no call to change the theme, so write its own preference key and reload.
    The API key travels in memory under a one-time token; the open chat travels in the URL."""
    token = secrets.token_urlsafe(8)
    _HANDOVER[token] = {"key": ss.cfg["api_key"], "ts": time.time()}
    value = "Dark" if target == "dark" else "Light"
    chat = f"chat={ss.chat_id}&" if ss.chat_id else ""
    st.html(f"""<script>
    try {{
      const keys = new Set(Object.keys(localStorage).filter(k => k.startsWith("stActiveTheme-")));
      keys.add(`stActiveTheme-${{location.pathname}}-v2`);
      keys.forEach(k => localStorage.setItem(k, '"{value}"'));
      localStorage.setItem("dc-theme", "{value}");   // other pages start from this, see app.py
      location.href = location.pathname + "?{chat}r={token}";
    }} catch (e) {{}}
    </script>""", unsafe_allow_javascript=True)

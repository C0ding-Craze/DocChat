import streamlit as st

import common
import gemini_client
import pipeline
from common import AVATAR, USER_AVATAR, go, ss, t


def user_message(text, key):
    # the keyed container is what app.css uses to put the user's side on the right
    with st.container(key=f"me_{key}"), st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(pipeline.safe_markdown(text))


def render_sources(sources, cited):
    n_cited = sum(1 for s in sources if s["n"] in cited)
    label = (t("sources_cited", c=n_cited, n=len(sources)) if n_cited else t("sources", n=len(sources)))
    with st.expander(label, icon=":material/format_quote:"):
        for s in sorted(sources, key=lambda s: (s["n"] not in cited, s["n"])):
            bits = [f"`{s['source'].replace('`', chr(39))}`"]
            if isinstance(s.get("page"), int):
                bits.append(t("page", n=s["page"]))
            if s.get("section"):
                bits.append(pipeline.md_escape(s["section"]))
            used = s["n"] in cited
            marker = f":violet[\\[{s['n']}\\]]" if used else f":gray[\\[{s['n']}\\]]"
            with st.container(border=True):
                st.markdown(f"**{marker}** " + " · ".join(bits))
                st.caption(f"{t('similarity')} `{s['cosine']:.2f}`" + ("" if used else f" · {t('not_cited')}"))
                st.text(s["text"][:600] + ("…" if len(s["text"]) > 600 else ""))


def welcome(kb, key):
    st.markdown(f"### {t('hero_title')}")
    st.html(f'<p class="dc-lead">{t("hero_lead")}</p>')
    def step(col, n, title, done=False):
        box = col.container(border=True, height="stretch", key=f"step{n}")
        box.html(f'<div class="dc-step-n">0{n}</div><div class="dc-step-t{" done" if done else ""}">{title}</div>')
        return box

    c1, c2, c3 = st.columns(3)
    with step(c1, 1, t("s1_t"), done=bool(key)):
        if key:
            st.caption(f":green[:material/check_circle:] {t('s1_ok')}")
        else:
            st.caption(f"{t('s1_free')}  \n[{t('get_key')}]({common.KEY_URL})")
            st.button(t("set_key"), icon=":material/key:", type="primary", use_container_width=True,
                      on_click=common.go_key)
    with step(c2, 2, t("s2_t")):
        st.caption(t("s2_d"))
        if st.button(t("s2_t"), icon=":material/upload_file:", use_container_width=True,
                     type="primary" if key else "secondary"):
            common.add_dialog(kb)
    with step(c3, 3, t("s3_t")):
        st.caption(t("s3_d"))
    with st.container(border=True):
        st.caption(t("example"))
        user_message(t("ex_q"), "example")
        with st.chat_message("assistant", avatar=AVATAR):
            st.markdown(t("ex_a") + " " + pipeline.decorate_citations("[1]", 1))
            with st.container(border=True):
                st.markdown(f":violet[\\[1\\]] `returns-policy.pdf` · {t('ex_tail')}")
                st.caption(f"{t('similarity')} `0.84`")


def render():
    kb = ss.kb
    key = common.api_key()
    st.html(f"<style>:root{{--dc-w:{880 if kb.docs else 960}px}}</style>")

    st.title(pipeline.md_escape(kb.name), anchor=False)
    st.caption(t("stats", n=len(kb.docs), p=len(kb.chunks)))

    for level, msg in ss.notes:
        getattr(st, level)(msg)
    ss.notes = []

    if not kb.docs and not ss.chat:
        welcome(kb, key)
        return

    opts = common.options(kb)
    on = [i for i in kb.docs if i not in ss.excluded]
    can_ask = bool(kb.docs and key and on)   # reading old conversations never needs any of these
    pending = None
    if can_ask and not ss.chat:
        if kb.overview:
            with st.container(border=True):
                st.caption(t("about_kb"))
                st.write(pipeline.safe_markdown(kb.overview.get("summary", "")))
                qs = kb.overview.get("questions", [])
                cols = st.columns(2) if len(qs) > 1 else [st.container()]
                for i, q in enumerate(qs):
                    if cols[i % len(cols)].button(pipeline.md_escape(q), key=f"sug_{i}",
                                                  icon=":material/arrow_outward:", use_container_width=True):
                        pending = q
        else:
            st.caption(t("ask_hint"))

    # Regenerate keeps the old turn until the new answer succeeds.
    redo = ss.pop("redo", None)
    history = ss.chat[:-1] if redo else ss.chat
    show_sources = ss.cfg["show_sources"]

    for i, turn in enumerate(history):
        user_message(turn["q"], i)
        with st.chat_message("assistant", avatar=AVATAR):
            n_src = len(turn.get("sources") or [])
            st.markdown(pipeline.decorate_citations(turn["a"], n_src))
            if show_sources and turn.get("sources"):
                render_sources(turn["sources"], pipeline.cited_numbers(turn["a"], n_src))
            if can_ask and not redo and i == len(ss.chat) - 1 and st.button(
                    ":material/refresh:", key="regen", type="tertiary", help=t("regen")):
                ss.redo = turn["q"]
                st.rerun()

    if not can_ask:
        if not key:
            st.info(t("need_key"))
            with st.container(horizontal=True, gap="small"):
                st.link_button(t("get_key"), common.KEY_URL, icon=":material/open_in_new:")
                st.button(t("set_key"), icon=":material/key:", type="primary", on_click=common.go_key)
        else:
            st.info(t("no_docs") if not kb.docs else t("no_docs_on"))
            st.button(t("library"), icon=":material/folder_open:", on_click=go, args=("library",))
        st.chat_input(t("need_key") if not key else t("library"), disabled=True)
        return

    gem = common.get_gemini(key, ss.cfg["chat_model"] or gemini_client.DEFAULT_CHAT_MODEL,
                            kb.embed_model, kb.dim)
    scope = t("ask_all", n=len(kb.docs)) if len(on) == len(kb.docs) else t("ask_some", n=len(on), m=len(kb.docs))
    typed = st.chat_input(scope)
    question = redo or pending or typed
    if not question:
        return

    user_message(question, "live")
    answer, sources, buf = None, [], ""
    with st.chat_message("assistant", avatar=AVATAR):
        try:
            status = st.status(t("searching"), expanded=False)
            slot = st.empty()
            common.skeleton(slot, t("searching"))
            with status:
                standalone = pipeline.rewrite_question(gem, question, history)
                hits = pipeline.retrieve(kb, gem, standalone, opts)
                sources = pipeline.to_sources(hits)
                status.update(label=t("found", n=len(sources)), state="complete")
                if standalone != question:
                    st.caption(f"{t('searched_for')}: {pipeline.md_escape(standalone)}")
            if not sources:
                answer = t("none_found")
                slot.markdown(answer)
            else:
                system, prompt = pipeline.build_prompt(standalone, sources, history, opts)
                for piece in gem.stream(prompt, system=system, temperature=opts.temperature):
                    buf += piece
                    slot.markdown(pipeline.safe_markdown(buf) + " ▌")
                answer = buf.strip()
                if not answer:
                    raise RuntimeError(t("empty_reply"))
                slot.markdown(pipeline.decorate_citations(answer, len(sources)))
                if show_sources:
                    render_sources(sources, pipeline.cited_numbers(answer, len(sources)))
        except Exception as e:  # noqa: BLE001
            answer = None  # failures are never saved into the conversation
            error = gemini_client.friendly_error(e)
            if not buf.strip():   # keep a partly streamed answer on screen, drop only the skeleton
                slot.empty()
            st.error(error)
            if redo:                       # bring the previous answer back, with the reason
                ss.notes.append(("error", error))
                st.rerun()
    if answer is not None:
        if redo:
            ss.chat.pop()
        ss.chat.append({"q": question, "a": answer, "sources": sources})
        common.save_chat(kb.slug)
        st.rerun()  # redraw from history: hides the suggestions, adds Regenerate to this answer

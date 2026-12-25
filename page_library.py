import html

import streamlit as st

import common
import pipeline
from common import ss, t


def toggle_use(doc_id):
    ss.excluded ^= {doc_id}


def render():
    kb = ss.kb
    head_l, head_r, head_r2 = st.columns([4, 2.5, 2.5], vertical_alignment="center")
    head_l.title(t("library"), anchor=False)
    head_l.caption(f"{pipeline.md_escape(kb.name)} · {t('stats', n=len(kb.docs), p=len(kb.chunks))}")
    if head_r2.button(t("add_content"), icon=":material/upload_file:", type="primary", use_container_width=True):
        common.add_dialog(kb)
    if head_r.button(t("new_kb"), icon=":material/create_new_folder:", use_container_width=True):
        common.new_kb_dialog()

    for level, msg in ss.notes:
        getattr(st, level)(msg)
    ss.notes = []

    st.subheader(t("documents"), anchor=False)
    if not kb.docs:
        st.caption(t("s2_d"))
    else:
        st.caption(t("docs_hint"))
        with st.container(border=True, key="doclist"):
            for col, label, cls in zip(st.columns([7, 3, 1.5]), ("col_doc", "use_in_answers", "remove"),
                                       ("", " dc-center", " dc-center")):
                col.html(f'<div class="dc-label{cls}">{html.escape(t(label))}</div>')
            for doc in sorted(kb.docs.values(), key=lambda d: d["added"], reverse=True):
                name = html.escape(doc["name"])
                a, b, c = st.columns([7, 3, 1.5], vertical_alignment="center")
                if ss.rm == doc["id"]:
                    a.html(f'<div class="dc-doc"><b>{name}</b><small>{html.escape(t("remove_q"))}</small></div>')
                    c1, c2 = b.columns(2)
                    c1.button(":red[" + t("remove") + "]", key=f"rm_ok_{doc['id']}", on_click=common.remove_doc,
                              args=(doc,), use_container_width=True)
                    c2.button(t("cancel"), key=f"rm_no_{doc['id']}", on_click=lambda: ss.update(rm=None),
                              use_container_width=True)
                    continue
                meta = f"{doc['kind']} · {t('passages_n', n=doc['n_chunks'])} · {doc['added'][:10]}"
                if doc.get("note"):
                    meta += f" · {html.escape(doc['note'])}"
                a.html(f'<div class="dc-doc" title="{name}"><b>{name}</b><small>{meta}</small></div>')
                b.toggle(t("use_in_answers"), value=doc["id"] not in ss.excluded, key=f"use_{doc['id']}",
                         label_visibility="collapsed", on_change=toggle_use, args=(doc["id"],))
                c.button(":material/delete:", key=f"xdoc_{doc['id']}", type="tertiary", help=t("remove"),
                         on_click=lambda i=doc["id"]: ss.update(rm=i))

    st.divider()
    with st.popover(t("delete_base"), icon=":material/delete:", key="delbase"):
        st.markdown(t("delete_q", name=pipeline.md_escape(kb.name)))
        st.caption(t("delete_note"))
        sure = st.checkbox(t("understand"), key=f"sure_{kb.slug}")
        st.button(":red[" + t("delete_perm") + "]", on_click=common.delete_current_kb, disabled=not sure,
                  use_container_width=True)

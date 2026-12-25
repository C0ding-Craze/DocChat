import streamlit as st

import common
import i18n
from common import setting, ss, t


def render():
    focus = ss.pop("focus_key", False)
    st.title(t("settings"), anchor=False)

    with st.container(border=True, key="gemini_card_focus" if focus else "gemini_card"):
        st.subheader(t("sec_gemini"), anchor=False)
        setting(st.text_input, "api_key", t("api_key"), type="password", placeholder=t("key_ph"))
        if common.api_key():
            st.caption(f":green[:material/check_circle:] {t('key_ok')}")
        else:
            st.caption(t("key_hint"))
            st.link_button(t("get_key"), common.KEY_URL, icon=":material/open_in_new:")
        slot = st.empty()
        common.skeleton(slot, t("model"), "field")   # the model list is a network call on first use
        models = common.chat_models(common.api_key())
        slot.empty()
        setting(st.selectbox, "chat_model", t("model"), options=models,
                accept_new_options=True,
                help="Listed from your Gemini key, so you see what you can use. Type any model id to use another one.")

    with st.container(border=True):
        st.subheader(t("sec_general"), anchor=False)
        setting(st.selectbox, "lang", t("language"), options=list(i18n.LANGS), format_func=i18n.LANGS.get)
        setting(st.selectbox, "answer_lang", t("answer_language"), options=list(common.ANSWER_LANG),
                format_func=lambda c: t("auto") if c == "auto" else i18n.ANSWER_LANGS[c][1])
        current = st.context.theme.type or "dark"
        picked = st.segmented_control(t("theme"), ["light", "dark"], default=current, key="w_theme",
                                      format_func=lambda v: t(v), selection_mode="single")
        st.caption(t("theme_note"))
        if picked and picked != current:
            common.theme_switch(picked)

    with st.container(border=True):
        st.subheader(t("sec_answers"), anchor=False)
        setting(st.radio, "grounded", t("answer_from"), options=[True, False],
                format_func=lambda v: t("from_docs") if v else t("from_all"))
        setting(st.select_slider, "detail", t("length"), options=["Concise", "Balanced", "Detailed"],
                format_func=lambda v: t(v.lower()))
        setting(st.toggle, "show_sources", t("show_sources"))

    with st.container(border=True):
        st.subheader(t("sec_search"), anchor=False)
        setting(st.slider, "k", t("passages"), min_value=2, max_value=10,
                help="More passages give the model more to work with, but cost more tokens.")
        setting(st.toggle, "hybrid", t("hybrid"),
                help="Catches exact names, numbers and rare terms as well as paraphrases.")
        setting(st.toggle, "rerank", t("rerank"), help="More accurate, but one extra Gemini call per question.")
        setting(st.slider, "min_rel", t("strictness"), min_value=0.0, max_value=0.8, step=0.05,
                help="Higher drops weaker matches. Passages that share exact keywords with your question are always kept.")
    if focus:   # scroll the key field into view and put the cursor in it
        st.html("""<script>setTimeout(() => {
          const i = document.querySelector('.st-key-gemini_card_focus input');
          if (i) { i.scrollIntoView({block: 'center', behavior: 'smooth'}); i.focus({preventScroll: true}); }
        }, 450);</script>""", unsafe_allow_javascript=True)

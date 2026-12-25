"""DocChat entry point: shared setup, the sidebar, and the three pages (Chat, Library, Settings)."""
from pathlib import Path

import streamlit as st

import common
import i18n
import page_chat
import page_library
import page_settings
from common import ss

HERE = Path(__file__).parent
# An image, not a Material icon: those draw in the browser's default colour and vanish on dark tabs.
st.set_page_config(page_title="DocChat", page_icon=str(HERE / "static" / "icon.png"), layout="wide")


@st.cache_data
def load_css():
    return (HERE / "static" / "app.css").read_text(encoding="utf-8")


common.init()

if "theme_init" not in ss:
    ss.theme_init = True
    # shortcut: Streamlit has no "default theme" option, so on a browser's first visit this
    # writes its own theme preference key (stActiveTheme-<path>-v2) and reloads once. If a
    # Streamlit upgrade renames that key the app just follows the OS theme. The theme choice in
    # Settings always overrides it.
    st.html("""<script>
    try {
      // Streamlit keeps one theme key per page path, so each new page starts from the saved choice
      const k = `stActiveTheme-${location.pathname}-v2`;
      const v = localStorage.getItem(k);
      if ((v === null || v === '"System"') && !sessionStorage.getItem("dc-default-" + location.pathname)) {
        sessionStorage.setItem("dc-default-" + location.pathname, "1");
        localStorage.setItem(k, '"' + (localStorage.getItem("dc-theme") || "Dark") + '"');
        location.reload();
      }
    } catch (e) {}
    </script>""", unsafe_allow_javascript=True)
    # Dialogs and popovers live outside the app container; give <html> the app's colour-scheme
    # so the stylesheet's light-dark() tokens resolve to the active theme there too.
    st.html("""<script>
    if (!window.__dcScheme) {
      window.__dcScheme = setInterval(() => {
        const app = document.querySelector('[data-testid="stApp"]');
        const cs = app && getComputedStyle(app).colorScheme;
        if (cs && document.documentElement.style.colorScheme !== cs)
          document.documentElement.style.colorScheme = cs;
      }, 300);
    }
    </script>""", unsafe_allow_javascript=True)

PAGES = {
    "chat": st.Page(page_chat.render, title="Chat", icon=":material/chat:", default=True),
    "library": st.Page(page_library.render, title="Library", icon=":material/folder_open:", url_path="library"),
    "settings": st.Page(page_settings.render, title="Settings", icon=":material/settings:", url_path="settings"),
}
common.PAGES.update(PAGES)
nav = st.navigation(list(PAGES.values()), position="hidden")

target = ss.pop("goto", None)
if target and PAGES[target] is not nav:
    st.switch_page(PAGES[target])

kb, slugs, names = common.ensure_kb()
current = next(k for k, p in PAGES.items() if p is nav)
rtl = ss.cfg["lang"] in i18n.RTL
st.html(f"<style>{load_css()}</style>")
if rtl:
    st.html("<style>[data-testid='stMainBlockContainer'], [data-testid='stSidebarUserContent'] "
            "{ direction: rtl; } [data-testid='stChatMessage'] { direction: ltr; } "
            "[data-testid='stChatMessageContent'] { direction: rtl; } "
            # the Light/Dark switch: mirror its rounded corners with its order
            "[data-testid='stButtonGroup'] button:first-child { border-radius: 0 8px 8px 0; margin: 0 0 0 -1px; } "
            "[data-testid='stButtonGroup'] button:last-child { border-radius: 8px 0 0 8px; margin: 0; }</style>")
common.sidebar(slugs, names, current)
common.flush_toasts()
nav.run()
common.flush_toasts()

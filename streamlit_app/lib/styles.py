"""Global CSS for the demand-planner dashboard — light SaaS theme.

``apply_global_styles()`` is called once at the top of every page (right
after ``st.set_page_config``). It injects:

- An ``@import`` for Inter from Google Fonts.
- ``:root`` CSS variables derived from :mod:`streamlit_app.lib.theme.COLORS`.
- Component classes (``.kpi-card``, ``.page-header``, ``.right-panel``,
  ``.sidebar-brand`` …) used by the custom components in
  ``streamlit_app/components/``.

A handful of rules target Streamlit's internal ``data-testid`` selectors
(sidebar nav, header chrome, main block). These selectors are not part of
Streamlit's public API — any breakage falls back to default Streamlit
styling.
"""

from __future__ import annotations

import streamlit as st

from streamlit_app.lib.theme import COLORS


_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {{
    --bg:          {COLORS["bg"]};
    --surface:     {COLORS["surface"]};
    --surface-alt: {COLORS["surface_alt"]};
    --border:      {COLORS["border"]};
    --text:        {COLORS["text"]};
    --text-dim:    {COLORS["text_dim"]};
    --accent:      {COLORS["accent"]};
    --accent-dim:  {COLORS["accent_dim"]};
    --success:     {COLORS["success"]};
    --warn:        {COLORS["warn"]};
    --info:        {COLORS["info"]};
    --shadow-sm:   0 1px 2px rgba(15, 23, 42, 0.04), 0 1px 1px rgba(15, 23, 42, 0.03);
    --shadow-md:   0 1px 2px rgba(15, 23, 42, 0.04), 0 4px 12px rgba(15, 23, 42, 0.05);
    --shadow-lg:   0 1px 2px rgba(15, 23, 42, 0.04), 0 12px 32px rgba(15, 23, 42, 0.08);
}}

html, body, [class*="css"] {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    color: var(--text);
}}

/* ---------- hide Streamlit chrome ---------------------------------------- */
[data-testid="stHeader"],
[data-testid="stAppHeader"],
[data-testid="stToolbar"],
[data-testid="stAppToolbar"],
[data-testid="stAppDeployButton"],
.stAppDeployButton,
[data-testid="stDecoration"] {{
    display: none !important;
    height: 0 !important;
}}
footer {{ visibility: hidden; }}
#MainMenu {{ visibility: hidden; }}

/* ---------- light background across every app container ---------------- */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stAppMain"] {{
    background-color: var(--bg) !important;
}}

[data-testid="stMainBlockContainer"],
[data-testid="block-container"] {{
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}}

/* ---------- page header --------------------------------------------------- */
.page-header {{
    padding: 6px 0 24px 0;
    margin-bottom: 20px;
}}
.page-header-greeting {{
    color: var(--text-dim);
    font-size: 13px;
    font-weight: 500;
    margin-bottom: 6px;
}}
.page-header-title {{
    color: var(--text);
    font-size: 30px;
    font-weight: 700;
    line-height: 1.2;
    letter-spacing: -0.01em;
    margin-bottom: 4px;
}}
.page-header-subtitle {{
    color: var(--text-dim);
    font-size: 14px;
    font-weight: 400;
}}

/* ---------- KPI cards ----------------------------------------------------- */
.kpi-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 20px 22px;
    min-height: 120px;
    height: 100%;
    box-shadow: var(--shadow-md);
    display: grid;
    grid-template-columns: 1fr auto;
    gap: 16px;
    align-items: center;
    transition: box-shadow 0.18s ease, transform 0.18s ease;
}}
.kpi-card:hover {{
    box-shadow: var(--shadow-lg);
    transform: translateY(-1px);
}}
.kpi-card-body {{
    display: flex;
    flex-direction: column;
    gap: 6px;
    min-width: 0;
    overflow: hidden;
}}
.kpi-head {{
    display: flex;
    align-items: center;
    gap: 8px;
    color: var(--text-dim);
    font-size: 12px;
    font-weight: 500;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}}
.kpi-icon {{
    width: 28px;
    height: 28px;
    border-radius: 8px;
    background: var(--accent-dim);
    color: var(--accent);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 14px;
    flex-shrink: 0;
}}
.kpi-label {{
    flex: 1;
    color: var(--text-dim);
}}
.kpi-value {{
    color: var(--text);
    font-size: 26px;
    font-weight: 700;
    line-height: 1.1;
    font-feature-settings: 'tnum';
    letter-spacing: -0.02em;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}}
.kpi-delta {{
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 11px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
    width: fit-content;
}}
.kpi-delta--up {{
    background: rgba(34, 197, 94, 0.10);
    color: var(--success);
}}
.kpi-delta--down {{
    background: rgba(239, 68, 68, 0.10);
    color: var(--warn);
}}
.kpi-delta--neutral {{
    background: rgba(138, 143, 153, 0.10);
    color: var(--text-dim);
}}
.kpi-spark {{
    display: block;
    opacity: 0.95;
    flex-shrink: 0;
    max-width: 72px;
    width: 72px;
}}

/* ---------- right panel (action panel on each page) -------------------- */
.right-panel {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 22px 24px;
    box-shadow: var(--shadow-md);
}}
.right-panel-eyebrow {{
    color: var(--text-dim);
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    margin-bottom: 6px;
}}
.right-panel-title {{
    color: var(--text);
    font-size: 18px;
    font-weight: 700;
    margin-bottom: 4px;
}}
.right-panel-subtitle {{
    color: var(--text-dim);
    font-size: 13px;
    margin-bottom: 18px;
}}
.right-panel-divider {{
    height: 1px;
    background: var(--border);
    margin: 16px 0;
}}
.right-panel-stat {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 0;
    font-size: 13px;
}}
.right-panel-stat-label {{
    color: var(--text-dim);
}}
.right-panel-stat-value {{
    color: var(--text);
    font-weight: 600;
    font-feature-settings: 'tnum';
}}
.right-panel-cta {{
    color: var(--text-dim);
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.10em;
    text-transform: uppercase;
    margin-top: 18px;
    margin-bottom: 8px;
}}
.right-panel-cta-value {{
    color: var(--accent);
    font-size: 28px;
    font-weight: 700;
    font-feature-settings: 'tnum';
    margin-bottom: 16px;
}}

/* Style Streamlit's st.container(border=True) like our surface card so charts
   sit inside a proper rounded, shadowed white panel. */
[data-testid="stVerticalBlockBorderWrapper"] {{
    background: var(--surface);
    border-radius: 18px !important;
    border: 1px solid var(--border) !important;
    box-shadow: var(--shadow-md);
}}
[data-testid="stVerticalBlockBorderWrapper"] > div {{
    padding: 8px 8px 4px 8px;
}}

/* ---------- sidebar ------------------------------------------------------- */
[data-testid="stSidebar"] {{
    background: var(--surface);
    border-right: 1px solid var(--border);
}}

/* Push Streamlit's auto multipage nav down to make room for our brand */
[data-testid="stSidebar"] [data-testid="stSidebarNav"] {{
    margin-top: 68px;
}}

/* Position the brand block absolutely at the top of the sidebar */
.sidebar-brand {{
    position: absolute;
    top: 16px;
    left: 16px;
    right: 16px;
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 4px 4px 14px 4px;
    border-bottom: 1px solid var(--border);
    z-index: 10;
    background: var(--surface);
}}
.sidebar-brand-logo {{
    width: 32px;
    height: 32px;
    background: var(--accent);
    color: #FFFFFF;
    border-radius: 8px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 18px;
}}
.sidebar-brand-name {{
    font-size: 16px;
    font-weight: 700;
    color: var(--text);
    letter-spacing: -0.01em;
}}
.sidebar-section {{
    color: var(--text-dim);
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    padding: 12px 4px 6px 4px;
    margin-top: 6px;
}}

[data-testid="stSidebarNav"] ul {{
    padding: 4px 4px;
    list-style: none;
}}
[data-testid="stSidebarNavLink"] {{
    border-radius: 10px;
    padding: 8px 12px;
    margin: 2px 0;
    transition: background 0.15s ease;
}}
[data-testid="stSidebarNavLink"]:hover {{
    background: var(--surface-alt);
}}

/* active-page styling — three fallback selectors for Streamlit revision drift */
[data-testid="stSidebarNavLink"][aria-current="page"],
[data-testid="stSidebarNavItems"] li[data-current="true"] [data-testid="stSidebarNavLink"],
[data-testid="stSidebarNav"] a[aria-current="page"] {{
    background: var(--accent) !important;
}}
[data-testid="stSidebarNavLink"][aria-current="page"] span,
[data-testid="stSidebarNavItems"] li[data-current="true"] [data-testid="stSidebarNavLink"] span,
[data-testid="stSidebarNav"] a[aria-current="page"] span {{
    color: #FFFFFF !important;
    font-weight: 600;
}}

[data-testid="stPageLink-NavLink"] {{
    border-radius: 10px;
    padding: 8px 12px;
}}
[data-testid="stPageLink-NavLink"]:hover {{
    background: var(--surface-alt);
}}

/* ---------- buttons ------------------------------------------------------- */
.stButton > button, .stDownloadButton > button {{
    border-radius: 10px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text);
    font-weight: 500;
    box-shadow: var(--shadow-sm);
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
    border-color: var(--accent);
    color: var(--accent);
}}

/* primary form-submit button (Scenario simulator) — orange fill */
[data-testid="stFormSubmitButton"] button {{
    background: var(--accent);
    border-color: var(--accent);
    color: #FFFFFF;
    font-weight: 600;
    padding: 10px 24px;
    border-radius: 12px;
}}
[data-testid="stFormSubmitButton"] button:hover {{
    background: var(--accent);
    border-color: var(--accent);
    color: #FFFFFF;
    filter: brightness(0.95);
}}

/* ---------- dataframes ---------------------------------------------------- */
[data-testid="stDataFrame"] {{
    border: 1px solid var(--border);
    border-radius: 12px;
    background: var(--surface);
    box-shadow: var(--shadow-sm);
}}

/* ---------- tabs ---------------------------------------------------------- */
.stTabs [data-baseweb="tab-list"] {{
    gap: 4px;
    border-bottom: 1px solid var(--border);
}}
.stTabs [data-baseweb="tab"] {{
    color: var(--text-dim);
    background: transparent;
    border: none;
    padding: 10px 16px;
    border-radius: 0;
    font-weight: 500;
}}
.stTabs [aria-selected="true"] {{
    color: var(--accent) !important;
    border-bottom: 2px solid var(--accent) !important;
}}

/* ---------- expanders ----------------------------------------------------- */
[data-testid="stExpander"] {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    box-shadow: var(--shadow-sm);
}}

/* ---------- inputs / sliders -------------------------------------------- */
.stSlider [data-baseweb="slider"] > div > div {{
    background: var(--accent) !important;
}}

/* ---------- divider line ------------------------------------------------- */
hr {{
    border-color: var(--border);
}}
</style>
"""


def apply_global_styles() -> None:
    """Inject the global stylesheet. Idempotent — safe to call once per page."""
    st.markdown(_CSS, unsafe_allow_html=True)

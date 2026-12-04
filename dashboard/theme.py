"""Visual tokens and reusable dashboard presentation helpers."""
import streamlit as st

PALETTE = ["#55d8ed", "#a99bff", "#37d3a0", "#ffba69", "#ff758c", "#81aaf9"]
RISK_COLORS = {"High": "#ff758c", "Medium": "#ffba69", "Low": "#37d3a0"}

CSS = """
<style>
.stApp {
  background: radial-gradient(ellipse at 86% 0%, #31245c66, transparent 38%),
              radial-gradient(ellipse at 12% 35%, #0c526255, transparent 44%), #08111f;
}
[data-testid="stHeader"] { background: #08111fd9; }
[data-testid="stSidebar"] {
  background: linear-gradient(160deg, #121e32, #0b1424 65%);
  border-right: 1px solid #aac5ed24;
}
[data-testid="stMainBlockContainer"], .block-container {
  max-width: 1540px; padding-top: 2rem; padding-bottom: 4rem;
}
[data-testid="stMetric"], [data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stForm"] {
  background: linear-gradient(135deg, #a4c4fa0d, #a4c4fa04);
  border: 1px solid #a4c4fa25;
  border-radius: 18px; box-shadow: 0 10px 32px #00000020;
  backdrop-filter: blur(14px);
}
[data-testid="stMetric"] { padding: 18px; min-height: 108px; }
[data-testid="stMetricLabel"] { color: #b7c8e3; }
[data-testid="stMetricValue"] { font-weight: 650; letter-spacing: -.025em; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: .28rem; }
[data-testid="stSidebar"] [role="radiogroup"] label {
  border-radius: 10px; padding: .38rem .55rem;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background: #55d8ed19; border: 1px solid #55d8ed44;
}
.stButton button, .stDownloadButton button, .stFormSubmitButton button {
  border-radius: 11px; border: 1px solid #55d8ed55;
}
.stButton button:hover, .stDownloadButton button:hover { border-color: #55d8ed; }
[data-testid="stText"] { white-space: pre-wrap; overflow-wrap: anywhere; }
.gp-brand { font-size: 1.65rem; font-weight: 750; letter-spacing: -.06em; color: #eaf5ff; }
.gp-brand span { color: #55d8ed; }
.gp-kicker { color: #55d8ed; font-size: .73rem; font-weight: 700;
  letter-spacing: .17em; text-transform: uppercase; }
.gp-hero { padding: 28px 30px; border: 1px solid #93b7f235;
  border-radius: 22px; background: linear-gradient(125deg,#2c5e743f,#6853ae28);
  margin-bottom: 1.1rem; box-shadow: 0 16px 48px #0003; backdrop-filter: blur(16px); }
.gp-hero h1 { font-size: clamp(1.7rem, 3.2vw, 2.8rem); margin: 8px 0;
  letter-spacing: -.05em; line-height: 1.12; color: #f1f6ff; }
.gp-hero p { color: #c1d0e7; margin: 8px 0 0; max-width: 75ch; }
@media (max-width: 760px) {
  [data-testid="stMainBlockContainer"], .block-container { padding: 1rem .85rem 3rem; }
  [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
    flex: 1 1 100%; min-width: 0; width: 100%; }
  .gp-hero { padding: 20px; }
  [data-testid="stMetric"] { min-height: 88px; padding: 12px; }
}
@media (prefers-reduced-motion: reduce) { * { scroll-behavior: auto !important; } }
</style>
"""


def apply_theme():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title, description, section):
    # All arguments originate in the fixed page registry, never in uploaded data.
    from html import escape

    st.markdown(
        f'<div class="gp-hero"><div class="gp-kicker">{escape(section)}</div>'
        f'<h1>{escape(title)}</h1><p>{escape(description)}</p></div>',
        unsafe_allow_html=True,
    )


def metrics(items):
    for column, (label, value) in zip(st.columns(len(items)), items):
        column.metric(label, value)


def format_score(value, digits=3):
    return "Not available" if value is None else f"{value:.{digits}f}"


def chart(figure, key, *, height=380):
    figure.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font={"color": "#d9e7fa", "size": 12},
        colorway=PALETTE, margin={"l": 12, "r": 12, "t": 48, "b": 12},
        height=height, legend={"bgcolor": "rgba(0,0,0,0)"},
        hoverlabel={"bgcolor": "#18283f", "font_color": "#f0f7ff"},
    )
    figure.update_xaxes(gridcolor="rgba(164,196,250,0.10)", zerolinecolor="rgba(164,196,250,0.21)")
    figure.update_yaxes(gridcolor="rgba(164,196,250,0.10)", zerolinecolor="rgba(164,196,250,0.21)")
    st.plotly_chart(figure, key=key, theme=None, use_container_width=True,
                    config={"displaylogo": False, "responsive": True})

"""
確率分布ビューア (Probability Distribution Viewer)
Streamlit アプリケーション エントリポイント
"""

import streamlit as st
from components.sidebar import render_sidebar
from components.chart import render_chart
from components.stats_table import render_stats_table

# --- ページ設定（必ず最初に実行）---
st.set_page_config(
    page_title="確率分布ビューア",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- カスタムCSS ---
st.markdown(
    """
    <style>
    /* フォント */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* メインタイトル */
    .main-title {
        background: linear-gradient(135deg, #818CF8 0%, #34D399 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 0;
    }
    .subtitle {
        color: #6B7280;
        font-size: 0.9rem;
        margin-top: 0.2rem;
    }

    /* セクションヘッダー */
    .section-header {
        background: linear-gradient(90deg, #1A1F2E, transparent);
        border-left: 3px solid #818CF8;
        padding: 0.4rem 0.8rem;
        margin: 1.2rem 0 0.6rem;
        font-size: 0.95rem;
        font-weight: 600;
        color: #E2E8F0;
    }

    /* ベイズバッジ */
    .bayes-badge {
        background: linear-gradient(135deg, #312E81, #1E1B4B);
        color: #A5B4FC;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
        display: inline-block;
        border: 1px solid #4338CA;
    }
    .bayes-text {
        background: #1E1B4B;
        border: 1px solid #3730A3;
        border-radius: 8px;
        padding: 0.6rem 1rem;
        color: #C7D2FE;
        font-size: 0.85rem;
        margin: 0.5rem 0;
    }

    /* 分布説明 */
    .dist-description {
        background: #1A1F2E;
        border-radius: 8px;
        padding: 0.7rem 1rem;
        color: #94A3B8;
        font-size: 0.85rem;
        line-height: 1.6;
        margin: 0.5rem 0;
    }

    /* LaTeX コンテナ */
    .formula-container {
        background: linear-gradient(135deg, #1A1F2E 0%, #12172A 100%);
        border: 1px solid #2D3748;
        border-radius: 10px;
        padding: 1rem 1.5rem;
        margin: 0.5rem 0;
    }

    /* 統計量メトリクス */
    div[data-testid="metric-container"] {
        background: #1A1F2E;
        border: 1px solid #2D3748;
        border-radius: 10px;
        padding: 0.7rem;
    }
    div[data-testid="metric-container"] label {
        font-size: 0.72rem !important;
        color: #6B7280 !important;
    }
    div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
        font-size: 1.1rem !important;
        font-weight: 600 !important;
        color: #818CF8 !important;
    }

    /* サイドバー */
    section[data-testid="stSidebar"] {
        background: #12172A;
        border-right: 1px solid #1E2640;
    }

    /* スライダーのカスタマイズ */
    div[data-testid="stSlider"] > div > div > div {
        background: #818CF8 !important;
    }

    /* 区切り線 */
    hr {
        border-color: #2D3748 !important;
        margin: 0.8rem 0 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- サイドバー ---
dist_info, param_values, show_pdf, show_cdf, show_samples = render_sidebar()

# --- ヘッダー ---
col_title, col_badge = st.columns([4, 1])
with col_title:
    st.markdown(
        f'<h1 class="main-title">📊 確率分布ビューア</h1>'
        f'<p class="subtitle">Probability Distribution Viewer — {dist_info.name}（{dist_info.name_en}）</p>',
        unsafe_allow_html=True,
    )

st.markdown("---")

# --- 分布説明 ---
st.markdown(
    f'<div class="dist-description">{dist_info.description}</div>',
    unsafe_allow_html=True,
)

# ベイズ用途
if dist_info.bayesian_prior and dist_info.bayesian_usage:
    st.markdown(
        f'<div class="bayes-badge">🔮 ベイズ事前分布</div>'
        f'<div class="bayes-text">💡 {dist_info.bayesian_usage}</div>',
        unsafe_allow_html=True,
    )

# --- チャート ---
st.markdown('<div class="section-header">グラフ</div>', unsafe_allow_html=True)
fig = render_chart(dist_info, param_values, show_pdf, show_cdf, show_samples)
st.plotly_chart(fig, use_container_width=True)

# --- 統計量 ---
st.markdown('<div class="section-header">統計量</div>', unsafe_allow_html=True)
render_stats_table(dist_info, param_values)

# --- 数式 ---
st.markdown('<div class="section-header">確率密度関数 / 確率質量関数</div>', unsafe_allow_html=True)

with st.container():
    st.markdown('<div class="formula-container">', unsafe_allow_html=True)

    st.markdown("**PDF / PMF**")
    st.latex(dist_info.latex_pdf)

    st.markdown("**定義域・パラメータ**")
    st.latex(dist_info.latex_support)

    # パラメータ説明
    param_desc_parts = []
    for param in dist_info.params:
        param_desc_parts.append(
            f"{param.latex} = {param_values[param.key]:.4g}"
        )
    if param_desc_parts:
        param_latex = r",\quad ".join(param_desc_parts)
        st.markdown("**現在のパラメータ**")
        st.latex(param_latex)

    st.markdown("</div>", unsafe_allow_html=True)

# --- フッター ---
st.markdown("---")
st.markdown(
    '<p style="text-align:center; color:#374151; font-size:0.75rem;">'
    "確率分布ビューア · scipy · numpy · plotly · streamlit"
    "</p>",
    unsafe_allow_html=True,
)

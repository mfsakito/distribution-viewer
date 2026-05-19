import streamlit as st
from distributions.registry import DistributionInfo, get_distributions_by_category

CATEGORY_LABELS = {
    "continuous": "連続分布",
    "discrete": "離散分布",
    "multivariate": "多変量分布",
}

CATEGORY_ICONS = {
    "continuous": "〜",
    "discrete": "▪",
    "multivariate": "⬡",
}


def render_sidebar() -> tuple[DistributionInfo, dict, bool, bool, bool]:
    """
    サイドバーを描画し、選択された分布情報とパラメータを返す。
    Returns: (dist_info, param_values, show_pdf, show_cdf, show_samples)
    """
    with st.sidebar:
        st.markdown(
            """
            <div style="text-align:center; padding: 0.5rem 0 1rem;">
                <span style="font-size:2rem;">📊</span>
                <h2 style="margin:0; font-size:1.1rem; color:#818CF8; font-weight:700;">
                    確率分布ビューア
                </h2>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### カテゴリ")
        category = st.radio(
            "カテゴリを選択",
            options=list(CATEGORY_LABELS.keys()),
            format_func=lambda k: f"{CATEGORY_ICONS[k]} {CATEGORY_LABELS[k]}",
            label_visibility="collapsed",
        )

        dists = get_distributions_by_category(category)
        dist_names = {d.key: f"{d.name}（{d.name_en}）" for d in dists}

        st.markdown("### 分布")
        selected_key = st.selectbox(
            "分布を選択",
            options=list(dist_names.keys()),
            format_func=lambda k: dist_names[k],
            label_visibility="collapsed",
        )

        dist_info = next(d for d in dists if d.key == selected_key)

        # ベイズ事前分布バッジ
        if dist_info.bayesian_prior:
            st.markdown(
                '<span style="background:#312E81; color:#A5B4FC; padding:2px 10px;'
                ' border-radius:12px; font-size:0.75rem; font-weight:600;">🔮 ベイズ事前分布</span>',
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.markdown("### パラメータ")

        param_values = {}
        for param in dist_info.params:
            # 離散パラメータかどうかを判定
            is_integer = param.step == 1 and param.min_val == int(param.min_val)

            if is_integer:
                val = st.slider(
                    f"{param.label}",
                    min_value=int(param.min_val),
                    max_value=int(param.max_val),
                    value=int(param.default),
                    step=1,
                    key=f"param_{dist_info.key}_{param.key}",
                )
                param_values[param.key] = int(val)
            else:
                val = st.slider(
                    f"{param.label}",
                    min_value=float(param.min_val),
                    max_value=float(param.max_val),
                    value=float(param.default),
                    step=float(param.step),
                    format="%.3f",
                    key=f"param_{dist_info.key}_{param.key}",
                )
                param_values[param.key] = float(val)

        st.markdown("---")
        st.markdown("### 表示設定")

        if category == "multivariate":
            show_pdf = True
            show_cdf = False
            show_samples = st.checkbox("サンプル点を表示", value=False, key="show_samples")
        else:
            show_pdf = st.checkbox("PDF / PMF を表示", value=True, key="show_pdf")
            show_cdf = st.checkbox("CDF を表示", value=True, key="show_cdf")
            show_samples = st.checkbox("サンプルを表示（ヒストグラム）", value=False, key="show_samples")

        st.markdown("---")
        st.markdown(
            '<p style="font-size:0.7rem; color:#6B7280; text-align:center;">'
            "scipy · numpy · plotly · streamlit"
            "</p>",
            unsafe_allow_html=True,
        )

    return dist_info, param_values, show_pdf, show_cdf, show_samples

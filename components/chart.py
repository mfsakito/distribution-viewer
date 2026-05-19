import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import scipy.stats as stats
import streamlit as st

from distributions.registry import DistributionInfo

# --- カラーパレット ---
COLOR_PDF = "#818CF8"      # インディゴ
COLOR_CDF = "#34D399"      # エメラルド
COLOR_PMF = "#818CF8"
COLOR_HIST = "#F59E0B"     # アンバー
COLOR_SAMPLE = "#F472B6"   # ピンク

PLOT_BG = "#1A1F2E"
PAPER_BG = "#0E1117"
GRID_COLOR = "#2D3748"
FONT_COLOR = "#F1F5F9"


def _base_layout(title: str, xaxis_title: str, yaxis_title: str) -> dict:
    return dict(
        title=dict(text=title, font=dict(size=16, color=FONT_COLOR)),
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(color=FONT_COLOR),
        xaxis=dict(
            title=xaxis_title,
            gridcolor=GRID_COLOR,
            zerolinecolor=GRID_COLOR,
        ),
        yaxis=dict(
            title=yaxis_title,
            gridcolor=GRID_COLOR,
            zerolinecolor=GRID_COLOR,
        ),
        legend=dict(
            bgcolor="rgba(26,31,46,0.8)",
            bordercolor=GRID_COLOR,
            borderwidth=1,
        ),
        margin=dict(l=40, r=20, t=50, b=40),
        hovermode="x unified",
    )


# 離散分布は loc/scale を受け付けないものがあるため、カテゴリ別に処理する
_DISCRETE_KEYS_LOC_ONLY = {"bernoulli", "geometric", "poisson"}   # loc のみ受け付ける
_DISCRETE_KEYS_NO_KWARG = {"binomial", "negative_binomial"}        # (n, p, loc) のみ


def _get_scipy_dist(dist_info: DistributionInfo, param_values: dict):
    """scipy 分布オブジェクトを返す（連続・離散のみ）"""
    dist_cls = getattr(stats, dist_info.scipy_dist)

    # ---- 特殊ケース: 引数が固定 ----
    if dist_info.key == "hypergeometric":
        return dist_cls(
            int(param_values["M"]),
            int(param_values["N"]),
            int(param_values["n"]),
        )
    elif dist_info.key == "f_dist":
        return dist_cls(param_values["dfn"], param_values["dfd"])
    elif dist_info.key == "discrete_uniform":
        lo = int(param_values["low"])
        hi = int(param_values["high"])
        if hi <= lo:
            hi = lo + 1
        return dist_cls(lo, hi)

    # ---- 離散分布: loc のみ (scale なし) ----
    elif dist_info.category == "discrete":
        shape_keys = [
            k for k in param_values
            if k not in ("loc", "scale")
        ]
        shape_vals = [param_values[k] for k in shape_keys]
        loc = param_values.get("loc", 0)
        return dist_cls(*shape_vals, loc=loc)

    # ---- 連続分布: loc + scale + 形状パラメータ ----
    else:
        loc = param_values.get("loc", 0.0)
        scale = param_values.get("scale", 1.0)
        shape_keys = [
            k for k in param_values
            if k not in ("loc", "scale", "low", "high", "dfn", "dfd", "M", "n", "N")
        ]
        shape_vals = [param_values[k] for k in shape_keys]
        return dist_cls(*shape_vals, loc=loc, scale=scale)


def render_continuous_chart(
    dist_info: DistributionInfo,
    param_values: dict,
    show_pdf: bool,
    show_cdf: bool,
    show_samples: bool,
) -> go.Figure:
    dist = _get_scipy_dist(dist_info, param_values)

    # x 範囲
    if dist_info.x_range_fn:
        x_min, x_max = dist_info.x_range_fn(param_values)
    else:
        x_min, x_max = dist.ppf(0.001), dist.ppf(0.999)

    x = np.linspace(x_min, x_max, 500)
    pdf = dist.pdf(x)
    cdf = dist.cdf(x)

    has_two = show_pdf and show_cdf

    if has_two:
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=["確率密度関数 (PDF)", "累積分布関数 (CDF)"],
        )
    else:
        fig = go.Figure()

    # PDF
    if show_pdf:
        trace_pdf = go.Scatter(
            x=x, y=pdf,
            mode="lines",
            name="PDF",
            line=dict(color=COLOR_PDF, width=2.5),
            fill="tozeroy",
            fillcolor=f"rgba(129,140,248,0.15)",
            hovertemplate="x=%{x:.4f}<br>PDF=%{y:.4f}<extra></extra>",
        )
        if has_two:
            fig.add_trace(trace_pdf, row=1, col=1)
        else:
            fig.add_trace(trace_pdf)

    # CDF
    if show_cdf:
        trace_cdf = go.Scatter(
            x=x, y=cdf,
            mode="lines",
            name="CDF",
            line=dict(color=COLOR_CDF, width=2.5),
            fill="tozeroy",
            fillcolor="rgba(52,211,153,0.1)",
            hovertemplate="x=%{x:.4f}<br>CDF=%{y:.4f}<extra></extra>",
        )
        if has_two:
            fig.add_trace(trace_cdf, row=1, col=2)
        else:
            fig.add_trace(trace_cdf)

    # サンプルヒストグラム
    if show_samples:
        samples = dist.rvs(size=2000)
        trace_hist = go.Histogram(
            x=samples,
            histnorm="probability density",
            name="サンプル (n=2000)",
            marker_color=COLOR_HIST,
            opacity=0.5,
            hovertemplate="x=%{x:.3f}<br>密度=%{y:.4f}<extra></extra>",
        )
        if has_two:
            fig.add_trace(trace_hist, row=1, col=1)
        else:
            fig.add_trace(trace_hist)

    # レイアウト
    layout = _base_layout(
        f"{dist_info.name}（{dist_info.name_en}）",
        "x", "確率密度 f(x)",
    )
    layout["paper_bgcolor"] = PAPER_BG
    layout["plot_bgcolor"] = PLOT_BG

    if has_two:
        fig.update_layout(**layout)
        for i in [1, 2]:
            fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, row=1, col=i)
            fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, row=1, col=i)
        fig.update_annotations(font_color=FONT_COLOR)
    else:
        if show_cdf and not show_pdf:
            layout["yaxis"]["title"] = "累積確率 F(x)"
        fig.update_layout(**layout)

    return fig


def render_discrete_chart(
    dist_info: DistributionInfo,
    param_values: dict,
    show_pdf: bool,
    show_cdf: bool,
    show_samples: bool,
) -> go.Figure:
    dist = _get_scipy_dist(dist_info, param_values)

    # k の範囲計算
    k_min = int(max(0, dist.ppf(0.001)))
    k_max = int(dist.ppf(0.999)) + 1

    # 特殊ケース
    if dist_info.key == "geometric":
        k_min = 1
    elif dist_info.key == "discrete_uniform":
        lo = int(param_values["low"])
        hi = int(param_values["high"]) - 1
        k_min, k_max = lo, hi + 1
    elif dist_info.key == "hypergeometric":
        n_ = int(param_values["n"])
        K_ = int(param_values["N"])
        N_ = int(param_values["M"])
        k_min = max(0, n_ + K_ - N_)
        k_max = min(n_, K_) + 1

    k = np.arange(k_min, k_max)
    pmf = dist.pmf(k)
    cdf = dist.cdf(k)

    has_two = show_pdf and show_cdf

    if has_two:
        fig = make_subplots(rows=1, cols=2, subplot_titles=["確率質量関数 (PMF)", "累積分布関数 (CDF)"])
    else:
        fig = go.Figure()

    if show_pdf:
        trace_pmf = go.Bar(
            x=k, y=pmf,
            name="PMF",
            marker_color=COLOR_PMF,
            opacity=0.85,
            hovertemplate="k=%{x}<br>PMF=%{y:.4f}<extra></extra>",
        )
        if has_two:
            fig.add_trace(trace_pmf, row=1, col=1)
        else:
            fig.add_trace(trace_pmf)

    if show_cdf:
        trace_cdf = go.Scatter(
            x=k, y=cdf,
            mode="lines+markers",
            name="CDF",
            line=dict(color=COLOR_CDF, width=2.5, shape="hv"),
            marker=dict(color=COLOR_CDF, size=5),
            fill="tozeroy",
            fillcolor="rgba(52,211,153,0.1)",
            hovertemplate="k=%{x}<br>CDF=%{y:.4f}<extra></extra>",
        )
        if has_two:
            fig.add_trace(trace_cdf, row=1, col=2)
        else:
            fig.add_trace(trace_cdf)

    if show_samples:
        try:
            samples = dist.rvs(size=2000)
            bins = np.arange(k_min, k_max + 1) - 0.5
            trace_hist = go.Histogram(
                x=samples,
                xbins=dict(start=bins[0], end=bins[-1], size=1),
                histnorm="probability",
                name="サンプル (n=2000)",
                marker_color=COLOR_HIST,
                opacity=0.5,
            )
            if has_two:
                fig.add_trace(trace_hist, row=1, col=1)
            else:
                fig.add_trace(trace_hist)
        except Exception:
            pass

    layout = _base_layout(
        f"{dist_info.name}（{dist_info.name_en}）", "k", "確率 P(X=k)"
    )
    if has_two:
        fig.update_layout(**layout)
        for i in [1, 2]:
            fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, row=1, col=i)
            fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, row=1, col=i)
        fig.update_annotations(font_color=FONT_COLOR)
    else:
        fig.update_layout(**layout)

    return fig


def render_dirichlet_chart(param_values: dict, show_samples: bool) -> go.Figure:
    """ディリクレ分布の三角プロット（3次元→2次元投影）"""
    alpha = np.array([param_values["alpha1"], param_values["alpha2"], param_values["alpha3"]])

    # 三角形グリッドサンプリング（バリセントリック座標）
    n_grid = 80
    t = np.linspace(0, 1, n_grid)
    p1_arr, p2_arr, density = [], [], []

    for a in t:
        for b in t:
            c = 1.0 - a - b
            if c < 0 or a < 0 or b < 0:
                continue
            x = np.array([a, b, c])
            if np.any(x == 0):
                continue
            try:
                d = stats.dirichlet.pdf(x, alpha)
                # 2次元投影（三角形重心座標）
                px = 0.5 * (2 * b + c) / (a + b + c)
                py = (np.sqrt(3) / 2) * c / (a + b + c)
                p1_arr.append(px)
                p2_arr.append(py)
                density.append(d)
            except Exception:
                pass

    if not density:
        fig = go.Figure()
        fig.update_layout(**_base_layout("ディリクレ分布", "x", "y"))
        return fig

    density = np.array(density)
    vmax = np.percentile(density, 99)

    fig = go.Figure()

    # 密度のヒートマップ（scatter + colorscale）
    fig.add_trace(go.Scatter(
        x=p1_arr, y=p2_arr,
        mode="markers",
        marker=dict(
            color=density,
            colorscale="Viridis",
            cmin=0, cmax=vmax,
            size=5,
            opacity=0.85,
            colorbar=dict(
                title=dict(text="密度", font=dict(color=FONT_COLOR)),
                tickfont=dict(color=FONT_COLOR),
            ),
        ),
        hovertemplate="密度=%{marker.color:.4f}<extra></extra>",
        name="PDF",
    ))

    # サンプル点
    if show_samples:
        samples = stats.dirichlet.rvs(alpha, size=300)
        sx = 0.5 * (2 * samples[:, 1] + samples[:, 2])
        sy = (np.sqrt(3) / 2) * samples[:, 2]
        fig.add_trace(go.Scatter(
            x=sx, y=sy,
            mode="markers",
            marker=dict(color=COLOR_SAMPLE, size=4, opacity=0.6),
            name="サンプル (n=300)",
        ))

    # 三角形の枠
    corners_x = [0, 1, 0.5, 0]
    corners_y = [0, 0, np.sqrt(3) / 2, 0]
    corner_labels = ["(1,0,0)", "(0,1,0)", "(0,0,1)"]
    fig.add_trace(go.Scatter(
        x=corners_x, y=corners_y,
        mode="lines",
        line=dict(color=GRID_COLOR, width=1.5),
        showlegend=False,
    ))
    for cx, cy, lbl in zip([0, 1, 0.5], [0, 0, np.sqrt(3) / 2], corner_labels):
        fig.add_annotation(x=cx, y=cy, text=lbl, font=dict(color=FONT_COLOR, size=11), showarrow=False)

    alpha_str = ", ".join([f"{a:.1f}" for a in alpha])
    fig.update_layout(
        **_base_layout(
            f"ディリクレ分布  α = ({alpha_str})",
            "", "",
        )
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    return fig


def render_mvnormal_chart(param_values: dict, show_samples: bool) -> go.Figure:
    """多変量正規分布の2次元等高線プロット"""
    mu1 = param_values["mu1"]
    mu2 = param_values["mu2"]
    s1 = param_values["sigma1"]
    s2 = param_values["sigma2"]
    rho = param_values["rho"]

    mean = [mu1, mu2]
    cov = [[s1 ** 2, rho * s1 * s2], [rho * s1 * s2, s2 ** 2]]

    try:
        dist = stats.multivariate_normal(mean=mean, cov=cov)
    except Exception:
        fig = go.Figure()
        fig.add_annotation(
            text="共分散行列が正定値でありません",
            x=0.5, y=0.5,
            xref="paper", yref="paper",
            showarrow=False,
            font=dict(color="red", size=14),
        )
        fig.update_layout(**_base_layout("多変量正規分布", "x₁", "x₂"))
        return fig

    span1 = max(4 * s1, 1.0)
    span2 = max(4 * s2, 1.0)
    x1 = np.linspace(mu1 - span1, mu1 + span1, 100)
    x2 = np.linspace(mu2 - span2, mu2 + span2, 100)
    X1, X2 = np.meshgrid(x1, x2)
    pos = np.dstack((X1, X2))
    Z = dist.pdf(pos)

    fig = go.Figure()
    fig.add_trace(go.Contour(
        x=x1, y=x2, z=Z,
        colorscale="Viridis",
        contours_coloring="heatmap",
        showscale=True,
        colorbar=dict(
            title=dict(text="密度", font=dict(color=FONT_COLOR)),
            tickfont=dict(color=FONT_COLOR),
        ),
        hovertemplate="x₁=%{x:.3f}<br>x₂=%{y:.3f}<br>密度=%{z:.4f}<extra></extra>",
        name="PDF",
    ))

    if show_samples:
        samples = dist.rvs(size=300)
        fig.add_trace(go.Scatter(
            x=samples[:, 0], y=samples[:, 1],
            mode="markers",
            marker=dict(color=COLOR_SAMPLE, size=4, opacity=0.5),
            name="サンプル (n=300)",
        ))

    # 平均点
    fig.add_trace(go.Scatter(
        x=[mu1], y=[mu2],
        mode="markers",
        marker=dict(color="white", size=8, symbol="cross"),
        name=f"平均 ({mu1:.2f}, {mu2:.2f})",
    ))

    fig.update_layout(**_base_layout(
        f"多変量正規分布  ρ={rho:.2f}",
        "x₁", "x₂",
    ))
    return fig


def render_chart(
    dist_info: DistributionInfo,
    param_values: dict,
    show_pdf: bool,
    show_cdf: bool,
    show_samples: bool,
) -> go.Figure:
    if dist_info.category == "continuous":
        return render_continuous_chart(dist_info, param_values, show_pdf, show_cdf, show_samples)
    elif dist_info.category == "discrete":
        return render_discrete_chart(dist_info, param_values, show_pdf, show_cdf, show_samples)
    elif dist_info.key == "dirichlet":
        return render_dirichlet_chart(param_values, show_samples)
    elif dist_info.key == "multivariate_normal":
        return render_mvnormal_chart(param_values, show_samples)
    else:
        fig = go.Figure()
        fig.update_layout(**_base_layout("（未実装）", "x", "y"))
        return fig

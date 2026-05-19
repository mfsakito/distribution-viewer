import numpy as np
import streamlit as st
import scipy.stats as stats
from distributions.registry import DistributionInfo
from components.chart import _get_scipy_dist


def _fmt(val, digits: int = 4) -> str:
    """数値のフォーマット"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    if isinstance(val, float) and np.isinf(val):
        return "∞" if val > 0 else "-∞"
    try:
        return f"{float(val):.{digits}f}"
    except Exception:
        return str(val)


def _compute_stats_continuous(dist_info: DistributionInfo, param_values: dict) -> dict:
    dist = _get_scipy_dist(dist_info, param_values)
    try:
        mean, var, skew, kurt = dist.stats(moments="mvsk")
    except Exception:
        mean = var = skew = kurt = float("nan")
    try:
        median = float(dist.median())
    except Exception:
        median = float("nan")
    try:
        mode_x = np.linspace(dist.ppf(0.001), dist.ppf(0.999), 5000)
        mode = float(mode_x[np.argmax(dist.pdf(mode_x))])
    except Exception:
        mode = float("nan")
    try:
        entropy = float(dist.entropy())
    except Exception:
        entropy = float("nan")

    std = float(np.sqrt(float(var))) if not np.isnan(float(var)) else float("nan")
    return {
        "平均（Mean）": _fmt(mean),
        "中央値（Median）": _fmt(median),
        "最頻値（Mode）": _fmt(mode),
        "分散（Variance）": _fmt(var),
        "標準偏差（Std Dev）": _fmt(std),
        "歪度（Skewness）": _fmt(skew),
        "尖度（Excess Kurtosis）": _fmt(kurt),
        "エントロピー（Entropy）": _fmt(entropy),
    }


def _compute_stats_discrete(dist_info: DistributionInfo, param_values: dict) -> dict:
    dist = _get_scipy_dist(dist_info, param_values)
    try:
        mean, var, skew, kurt = dist.stats(moments="mvsk")
    except Exception:
        mean = var = skew = kurt = float("nan")
    try:
        median = float(dist.median())
    except Exception:
        median = float("nan")
    try:
        entropy = float(dist.entropy())
    except Exception:
        entropy = float("nan")

    std = float(np.sqrt(float(var))) if not np.isnan(float(var)) else float("nan")
    return {
        "平均（Mean）": _fmt(mean),
        "中央値（Median）": _fmt(median),
        "分散（Variance）": _fmt(var),
        "標準偏差（Std Dev）": _fmt(std),
        "歪度（Skewness）": _fmt(skew),
        "尖度（Excess Kurtosis）": _fmt(kurt),
        "エントロピー（Entropy）": _fmt(entropy),
    }


def _compute_stats_dirichlet(param_values: dict) -> dict:
    alpha = np.array([param_values["alpha1"], param_values["alpha2"], param_values["alpha3"]])
    alpha0 = alpha.sum()
    means = alpha / alpha0
    variances = alpha * (alpha0 - alpha) / (alpha0 ** 2 * (alpha0 + 1))
    entropy = float(stats.dirichlet.entropy(alpha))

    rows = {}
    for i, (m, v) in enumerate(zip(means, variances), 1):
        rows[f"平均 E[x_{i}]"] = _fmt(m)
        rows[f"分散 Var[x_{i}]"] = _fmt(v)
    rows["エントロピー（Entropy）"] = _fmt(entropy)
    rows["集中度 α₀ = Σαᵢ"] = _fmt(alpha0)
    return rows


def _compute_stats_mvnormal(param_values: dict) -> dict:
    mu1 = param_values["mu1"]
    mu2 = param_values["mu2"]
    s1 = param_values["sigma1"]
    s2 = param_values["sigma2"]
    rho = param_values["rho"]
    cov12 = rho * s1 * s2

    return {
        "平均 E[x₁]": _fmt(mu1),
        "平均 E[x₂]": _fmt(mu2),
        "分散 Var[x₁] = σ₁²": _fmt(s1 ** 2),
        "分散 Var[x₂] = σ₂²": _fmt(s2 ** 2),
        "共分散 Cov(x₁,x₂)": _fmt(cov12),
        "相関係数 ρ": _fmt(rho),
    }


def render_stats_table(dist_info: DistributionInfo, param_values: dict) -> None:
    """統計量をテーブル形式で表示する"""

    if dist_info.key == "dirichlet":
        stat_dict = _compute_stats_dirichlet(param_values)
    elif dist_info.key == "multivariate_normal":
        stat_dict = _compute_stats_mvnormal(param_values)
    elif dist_info.category == "continuous":
        stat_dict = _compute_stats_continuous(dist_info, param_values)
    elif dist_info.category == "discrete":
        stat_dict = _compute_stats_discrete(dist_info, param_values)
    else:
        return

    # メトリクス表示（カラム形式）
    items = list(stat_dict.items())
    cols = st.columns(min(4, len(items)))

    for i, (label, value) in enumerate(items):
        with cols[i % len(cols)]:
            st.metric(label=label, value=value)

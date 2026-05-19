from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class ParamInfo:
    """スライダーで操作するパラメータの定義"""
    key: str              # scipy 引数名
    label: str            # UI表示名（日本語）
    min_val: float
    max_val: float
    default: float
    step: float
    latex: str            # LaTeX表記（例: r"\alpha"）


@dataclass
class DistributionInfo:
    """分布のメタデータ"""
    key: str                        # 一意キー
    name: str                       # 表示名（日本語）
    name_en: str                    # 英語名
    scipy_dist: str                 # scipy.stats のクラス名
    category: str                   # "continuous" | "discrete" | "multivariate"
    params: list[ParamInfo]
    latex_pdf: str                  # PDF/PMF の LaTeX数式
    latex_support: str              # 定義域の LaTeX
    description: str                # 分布の説明
    bayesian_prior: bool
    bayesian_usage: Optional[str]
    x_range_fn: Optional[Callable] = None  # x軸範囲の計算関数


def get_all_distributions() -> list[DistributionInfo]:
    from distributions.continuous import CONTINUOUS_DISTRIBUTIONS
    from distributions.discrete import DISCRETE_DISTRIBUTIONS
    from distributions.multivariate import MULTIVARIATE_DISTRIBUTIONS
    return CONTINUOUS_DISTRIBUTIONS + DISCRETE_DISTRIBUTIONS + MULTIVARIATE_DISTRIBUTIONS


def get_distributions_by_category(category: str) -> list[DistributionInfo]:
    return [d for d in get_all_distributions() if d.category == category]


def get_distribution_by_key(key: str) -> Optional[DistributionInfo]:
    return next((d for d in get_all_distributions() if d.key == key), None)

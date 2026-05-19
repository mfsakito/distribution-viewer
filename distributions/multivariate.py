from distributions.registry import DistributionInfo, ParamInfo

MULTIVARIATE_DISTRIBUTIONS: list[DistributionInfo] = [
    DistributionInfo(
        key="dirichlet",
        name="ディリクレ分布",
        name_en="Dirichlet",
        scipy_dist="dirichlet",
        category="multivariate",
        params=[
            ParamInfo("alpha1", "集中度 α₁", 0.1, 10.0, 2.0, 0.1, r"\alpha_1"),
            ParamInfo("alpha2", "集中度 α₂", 0.1, 10.0, 2.0, 0.1, r"\alpha_2"),
            ParamInfo("alpha3", "集中度 α₃", 0.1, 10.0, 2.0, 0.1, r"\alpha_3"),
        ],
        latex_pdf=r"f(\mathbf{x} \mid \boldsymbol{\alpha}) = \frac{\Gamma\!\left(\sum_i \alpha_i\right)}{\prod_i \Gamma(\alpha_i)} \prod_{i=1}^{K} x_i^{\alpha_i - 1}",
        latex_support=r"\mathbf{x} \in \Delta^{K-1} = \left\{\mathbf{x} : x_i \ge 0,\, \sum_i x_i = 1\right\}",
        description="多次元の確率ベクトル上の分布。ベータ分布の多変量一般化。カテゴリ分布の共役事前分布。",
        bayesian_prior=True,
        bayesian_usage="多項分布・カテゴリ分布の確率パラメータ p の共役事前分布。トピックモデル（LDA）でも使用",
        x_range_fn=None,
    ),
    DistributionInfo(
        key="multivariate_normal",
        name="多変量正規分布",
        name_en="Multivariate Normal",
        scipy_dist="multivariate_normal",
        category="multivariate",
        params=[
            ParamInfo("mu1", "平均 μ₁", -3.0, 3.0, 0.0, 0.1, r"\mu_1"),
            ParamInfo("mu2", "平均 μ₂", -3.0, 3.0, 0.0, 0.1, r"\mu_2"),
            ParamInfo("sigma1", "標準偏差 σ₁", 0.1, 3.0, 1.0, 0.1, r"\sigma_1"),
            ParamInfo("sigma2", "標準偏差 σ₂", 0.1, 3.0, 1.0, 0.1, r"\sigma_2"),
            ParamInfo("rho", "相関係数 ρ", -0.99, 0.99, 0.0, 0.01, r"\rho"),
        ],
        latex_pdf=r"f(\mathbf{x} \mid \boldsymbol{\mu}, \boldsymbol{\Sigma}) = \frac{1}{(2\pi)^{k/2}|\boldsymbol{\Sigma}|^{1/2}} \exp\!\left(-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})\right)",
        latex_support=r"\mathbf{x} \in \mathbb{R}^k",
        description="多次元の正規分布。2次元等高線で可視化する。多変量データの標準的なモデル。",
        bayesian_prior=True,
        bayesian_usage="正規モデルの平均パラメータ μ の共役事前分布（NIG モデル）",
        x_range_fn=None,
    ),
]

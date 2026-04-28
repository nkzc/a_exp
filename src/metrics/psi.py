"""Psi 法事後分布からのパラメータ推定モジュール.

実験1（心拍弁別課題 HRD）において Cardioception パッケージが Psi 法
（Kontsevich & Tyler, 1999）で推定した 2D 事後分布から、
心理測定関数のパラメータ α（バイアス）と β（精度の逆数）の
周辺中央値を算出する。

References:
    Kontsevich, L. L., & Tyler, C. W. (1999). Bayesian adaptive estimation
    of psychometric slope and threshold. Vision Research, 39(16), 2729-2737.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray


def compute_psi_median(
    posterior: NDArray[np.float64],
    alpha_grid: NDArray[np.float64],
    beta_grid: NDArray[np.float64],
) -> tuple[float, float]:
    """Psi 法の 2D 事後分布から α と β の周辺中央値を算出する.

    2D 事後分布の各パラメータについて周辺分布を求め、離散グリッド上の
    累積分布関数（CDF）が 0.5 を超える最初のグリッド値を中央値とする。

    .. math::

        p(\\alpha) = \\sum_{\\beta} p(\\alpha, \\beta), \\quad
        p(\\beta) = \\sum_{\\alpha} p(\\alpha, \\beta)

    中央値は以下のように定義する:

    .. math::

        \\hat{\\alpha} = \\alpha_i \\quad \\text{s.t.} \\quad
        \\sum_{j \\leq i} p(\\alpha_j) \\geq 0.5

    Args:
        posterior: Psi 法の 2D 事後分布。shape は ``(n_alpha, n_beta)``。
            各要素は非負で、全要素の合計が 1.0 に近い（正規化済み）こと
            が前提。行方向が α、列方向が β に対応する。
        alpha_grid: α の候補値グリッド。shape は ``(n_alpha,)``。
            α は心拍数の主観的バイアスを表す。

            - ``alpha > 0``: 参加者が心拍数を**過大評価**している
              （実際より多いと感じる）。
            - ``alpha < 0``: 参加者が心拍数を**過小評価**している
              （実際より少ないと感じる）。
            - ``alpha = 0``: バイアスなし（客観的心拍数と主観的評価が一致）。
        beta_grid: β の候補値グリッド。shape は ``(n_beta,)``。
            β は精度の逆数を表す（大きいほど弁別精度が低く、
            心理測定関数の傾きが緩やか）。

    Returns:
        ``(alpha_median, beta_median)`` のタプル。

        - ``alpha_median`` (float): α の周辺中央値。
        - ``beta_median`` (float): β の周辺中央値。

    Raises:
        ValueError: 以下のいずれかの場合に発生する。

            - ``posterior`` の shape が ``(len(alpha_grid), len(beta_grid))``
              と一致しない。
            - ``posterior`` に負の値が含まれる。
            - ``posterior`` がすべてゼロである（正規化不能）。

    Notes:
        加重中央値の算出には ``np.searchsorted(cdf, 0.5)`` を使用する。
        CDF が 0.5 を超える最初のインデックスに対応するグリッド値を返す。
        インデックスが配列端を超える場合はグリッドの最後の値を返す。

    Examples:
        >>> import numpy as np
        >>> alpha_grid = np.array([-1.0, 0.0, 1.0])
        >>> beta_grid = np.array([0.5, 1.0, 1.5])
        >>> posterior = np.zeros((3, 3))
        >>> posterior[1, 1] = 1.0  # alpha=0.0, beta=1.0 に全確率
        >>> compute_psi_median(posterior, alpha_grid, beta_grid)
        (0.0, 1.0)
    """
    # --- 入力バリデーション ---
    expected_shape = (len(alpha_grid), len(beta_grid))
    if posterior.shape != expected_shape:
        raise ValueError(
            f"posterior の shape {posterior.shape} が "
            f"(len(alpha_grid), len(beta_grid)) = {expected_shape} と一致しません。"
        )

    if np.any(posterior < 0):
        raise ValueError(
            "posterior に負の値が含まれています。"
            "事後分布はすべて非負でなければなりません。"
        )

    if posterior.sum() == 0.0:
        raise ValueError(
            "posterior がすべてゼロです。正規化できないため中央値を算出できません。"
        )

    # --- 周辺分布の算出 ---
    # β 次元を周辺化して α の周辺分布を得る（shape: (n_alpha,)）
    marginal_alpha: NDArray[np.float64] = posterior.sum(axis=1)
    # α 次元を周辺化して β の周辺分布を得る（shape: (n_beta,)）
    marginal_beta: NDArray[np.float64] = posterior.sum(axis=0)

    # --- 正規化（数値誤差への対処）---
    marginal_alpha = marginal_alpha / marginal_alpha.sum()
    marginal_beta = marginal_beta / marginal_beta.sum()

    # --- 加重中央値の算出 ---
    alpha_median = _weighted_median_from_marginal(marginal_alpha, alpha_grid)
    beta_median = _weighted_median_from_marginal(marginal_beta, beta_grid)

    return float(alpha_median), float(beta_median)


def _weighted_median_from_marginal(
    marginal: NDArray[np.float64],
    grid: NDArray[np.float64],
) -> float:
    """正規化済み周辺分布から加重中央値を算出する内部ヘルパー関数.

    離散グリッド上の累積分布関数（CDF）を計算し、CDF が 0.5 を超える
    最初のインデックスに対応するグリッド値を中央値として返す。

    Args:
        marginal: 正規化済みの周辺確率分布（各要素は非負、合計は 1.0）。
            shape は ``(n,)``。
        grid: グリッド値の 1D 配列。shape は ``(n,)``。

    Returns:
        加重中央値（float）。
    """
    cdf: NDArray[np.float64] = np.cumsum(marginal)
    idx = int(np.searchsorted(cdf, 0.5))
    # インデックスが配列端を超えた場合はグリッドの最後の値を返す
    idx = min(idx, len(grid) - 1)
    return float(grid[idx])


def compute_psi_median_from_dataframe(
    df: pd.DataFrame,
    *,
    posterior_col: str = "posterior",
    alpha_col: str = "alpha",
    beta_col: str = "beta",
) -> tuple[float, float]:
    """DataFrame 形式の事後分布から α・β の周辺中央値を算出する.

    Cardioception が出力する long-format データ（各行が α・β の組み合わせ
    ごとの事後確率を表す）を受け取り、pivot して 2D 配列に変換した上で
    ``compute_psi_median`` を呼び出す。

    Args:
        df: α・β の組み合わせごとの事後確率を格納した DataFrame。
            少なくとも ``alpha_col``、``beta_col``、``posterior_col``
            の 3 列を含む必要がある。
        posterior_col: 事後確率の列名（デフォルト: ``"posterior"``）。
        alpha_col: α の列名（デフォルト: ``"alpha"``）。
        beta_col: β の列名（デフォルト: ``"beta"``）。

    Returns:
        ``(alpha_median, beta_median)`` のタプル。詳細は
        ``compute_psi_median`` の Returns を参照。

    Raises:
        KeyError: ``alpha_col``、``beta_col``、または ``posterior_col``
            が DataFrame に存在しない場合（pandas の自然な挙動）。
        ValueError: pivot 後の 2D 配列に NaN が含まれる場合
            （グリッドが不完全で一部の組み合わせが欠損しているとき）。
            また、``compute_psi_median`` が送出する ``ValueError`` も
            そのまま伝播する。

    Notes:
        pivot_table は ``alpha_col`` を行インデックス、``beta_col`` を
        列インデックスとして使用する。重複する (alpha, beta) の組み合わせ
        が存在する場合は平均値が使用される（pandas のデフォルト動作）。

    Examples:
        >>> import numpy as np
        >>> import pandas as pd
        >>> alpha_vals = np.repeat([-1.0, 0.0, 1.0], 3)
        >>> beta_vals = np.tile([0.5, 1.0, 1.5], 3)
        >>> post_vals = np.zeros(9)
        >>> post_vals[4] = 1.0  # alpha=0.0, beta=1.0 に全確率
        >>> df = pd.DataFrame({
        ...     "alpha": alpha_vals,
        ...     "beta": beta_vals,
        ...     "posterior": post_vals,
        ... })
        >>> compute_psi_median_from_dataframe(df)
        (0.0, 1.0)
    """
    pivot = df.pivot_table(
        index=alpha_col,
        columns=beta_col,
        values=posterior_col,
    )
    posterior: NDArray[np.float64] = pivot.to_numpy(dtype=np.float64)

    # グリッドが不完全な場合（欠損の (alpha, beta) の組み合わせが存在する）
    if np.any(np.isnan(posterior)):
        raise ValueError(
            "pivot 後の事後分布配列に NaN が含まれています。"
            "DataFrame のグリッドが不完全（一部の alpha・beta の組み合わせが欠損）"
            "な可能性があります。"
        )

    alpha_grid: NDArray[np.float64] = pivot.index.to_numpy(dtype=np.float64)
    beta_grid: NDArray[np.float64] = pivot.columns.to_numpy(dtype=np.float64)

    return compute_psi_median(posterior, alpha_grid, beta_grid)

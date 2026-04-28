"""Signal Detection Theory (SDT) 指標算出モジュール.

実験2において、心拍弁別課題の弁別感度 d' および判断基準 c を
Signal Detection Theory に基づいて算出する。

References:
    Green, D. M., & Swets, J. A. (1966). Signal detection theory and
    psychophysics. Wiley.

    Hautus, M. J. (1995). Corrections for extreme proportions and their
    effect on estimated values of d'. Behavior Research Methods,
    Instruments, & Computers, 27(1), 46-51.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.stats import norm


def _compute_rates(
    n_hits: int | np.intp,
    n_misses: int | np.intp,
    n_fas: int | np.intp,
    n_crs: int | np.intp,
    *,
    correction: Literal["hautus", "none"],
) -> tuple[float, float] | tuple[None, None]:
    """ヒット率とフォールスアラーム率を算出する内部ヘルパー関数.

    Args:
        n_hits: ヒット数（Signal 試行でヒットと応答した回数）。
        n_misses: ミス数（Signal 試行でミスと応答した回数）。
        n_fas: フォールスアラーム数（Noise 試行でヒットと応答した回数）。
        n_crs: 正棄却数（Noise 試行で正しく棄却した回数）。
        correction: エッジケース補正方法。``"hautus"`` を指定すると
            Hautus (1995) の補正を適用する。``"none"`` の場合は補正なし。

    Returns:
        ``(hit_rate, fa_rate)`` のタプル。試行数が不足している場合や
        ``correction="none"`` かつ極端な比率の場合は ``(None, None)``。
    """
    n_signal = int(n_hits) + int(n_misses)
    n_noise = int(n_fas) + int(n_crs)

    # 試行数ゼロチェック
    if n_signal == 0 or n_noise == 0:
        return None, None

    if correction == "hautus":
        # Hautus (1995) 補正: H = (hits + 0.5) / (signal + 1)
        hit_rate: float = (int(n_hits) + 0.5) / (n_signal + 1)
        fa_rate: float = (int(n_fas) + 0.5) / (n_noise + 1)
    else:
        hit_rate = int(n_hits) / n_signal
        fa_rate = int(n_fas) / n_noise
        # 補正なしの場合、norm.ppf が ±∞ になる極端な比率はエラーとして NaN を返す
        if hit_rate in (0.0, 1.0) or fa_rate in (0.0, 1.0):
            return None, None

    return hit_rate, fa_rate


def compute_dprime(
    n_hits: int | np.intp,
    n_misses: int | np.intp,
    n_fas: int | np.intp,
    n_crs: int | np.intp,
    *,
    correction: Literal["hautus", "none"] = "hautus",
) -> float:
    """SDT の弁別感度 d' を算出する.

    Signal Detection Theory に基づき、ヒット率 H とフォールスアラーム率 F
    の正規分布逆関数（z 変換）の差として d' を算出する。

    .. math::

        d' = \\Phi^{-1}(H) - \\Phi^{-1}(F)

    ここで :math:`\\Phi^{-1}` は標準正規分布の逆累積分布関数（ppf）、
    :math:`H` はヒット率、:math:`F` はフォールスアラーム率を表す。

    Hautus (1995) 補正を使用する場合（デフォルト）:

    .. math::

        H = \\frac{n_{\\text{hits}} + 0.5}{n_{\\text{hits}} + n_{\\text{misses}} + 1}, \\quad
        F = \\frac{n_{\\text{fas}} + 0.5}{n_{\\text{fas}} + n_{\\text{crs}} + 1}

    Args:
        n_hits: ヒット数。Signal 試行でヒットと応答した回数（非負整数）。
        n_misses: ミス数。Signal 試行でミスと応答した回数（非負整数）。
        n_fas: フォールスアラーム数。Noise 試行でヒットと応答した回数（非負整数）。
        n_crs: 正棄却数。Noise 試行で正しく棄却した回数（非負整数）。
        correction: エッジケース補正方法。以下のいずれかを指定する。

            - ``"hautus"`` （デフォルト）: Hautus (1995) の補正を適用する。
              ヒット率・FAR が 0 または 1 になる場合でも有限の d' を返す。
            - ``"none"``: 補正なし。ヒット率または FAR が 0 もしくは 1 の
              場合は ``np.nan`` を返す。

    Returns:
        弁別感度 d' の値（float）。以下の場合は ``np.nan`` を返す。

        - ``n_hits + n_misses == 0``（Signal 試行が存在しない）
        - ``n_fas + n_crs == 0``（Noise 試行が存在しない）
        - ``correction="none"`` かつヒット率または FAR が 0 または 1

    Examples:
        >>> compute_dprime(8, 2, 2, 8)
        2.189...
        >>> compute_dprime(10, 0, 0, 10)  # Hautus 補正により有限値を返す
        3.289...
        >>> compute_dprime(10, 0, 0, 10, correction="none")
        nan
    """
    hit_rate, fa_rate = _compute_rates(
        n_hits, n_misses, n_fas, n_crs, correction=correction
    )
    if hit_rate is None or fa_rate is None:
        return float(np.nan)

    dprime: float = float(norm.ppf(hit_rate) - norm.ppf(fa_rate))
    return dprime


def compute_criterion(
    n_hits: int | np.intp,
    n_misses: int | np.intp,
    n_fas: int | np.intp,
    n_crs: int | np.intp,
    *,
    correction: Literal["hautus", "none"] = "hautus",
) -> float:
    """SDT の判断基準 c を算出する.

    Signal Detection Theory に基づき、ヒット率 H とフォールスアラーム率 F
    の z 変換の平均値から判断基準 c を算出する。

    .. math::

        c = -0.5 \\times \\left( \\Phi^{-1}(H) + \\Phi^{-1}(F) \\right)

    ここで :math:`\\Phi^{-1}` は標準正規分布の逆累積分布関数（ppf）、
    :math:`H` はヒット率、:math:`F` はフォールスアラーム率を表す。
    :math:`c > 0` は保守的、:math:`c < 0` は自由的な判断基準を示す。

    Args:
        n_hits: ヒット数。Signal 試行でヒットと応答した回数（非負整数）。
        n_misses: ミス数。Signal 試行でミスと応答した回数（非負整数）。
        n_fas: フォールスアラーム数。Noise 試行でヒットと応答した回数（非負整数）。
        n_crs: 正棄却数。Noise 試行で正しく棄却した回数（非負整数）。
        correction: エッジケース補正方法。以下のいずれかを指定する。

            - ``"hautus"`` （デフォルト）: Hautus (1995) の補正を適用する。
            - ``"none"``: 補正なし。ヒット率または FAR が 0 もしくは 1 の
              場合は ``np.nan`` を返す。

    Returns:
        判断基準 c の値（float）。以下の場合は ``np.nan`` を返す。

        - ``n_hits + n_misses == 0``（Signal 試行が存在しない）
        - ``n_fas + n_crs == 0``（Noise 試行が存在しない）
        - ``correction="none"`` かつヒット率または FAR が 0 または 1

    Examples:
        >>> compute_criterion(8, 2, 2, 8)
        0.0
        >>> compute_criterion(7, 3, 2, 8)
        0.189...
    """
    hit_rate, fa_rate = _compute_rates(
        n_hits, n_misses, n_fas, n_crs, correction=correction
    )
    if hit_rate is None or fa_rate is None:
        return float(np.nan)

    criterion: float = float(-0.5 * (norm.ppf(hit_rate) + norm.ppf(fa_rate)))
    return criterion


def compute_sdt_metrics(
    n_hits: int | np.intp,
    n_misses: int | np.intp,
    n_fas: int | np.intp,
    n_crs: int | np.intp,
    *,
    correction: Literal["hautus", "none"] = "hautus",
) -> dict[str, float]:
    """SDT の弁別感度 d' と判断基準 c をまとめて算出する.

    ``compute_dprime`` と ``compute_criterion`` を一度に呼び出し、
    結果を辞書形式で返す。ヒット率・フォールスアラーム率の計算は
    内部で一度だけ行われるため、個別に呼び出すより効率的。

    Args:
        n_hits: ヒット数。Signal 試行でヒットと応答した回数（非負整数）。
        n_misses: ミス数。Signal 試行でミスと応答した回数（非負整数）。
        n_fas: フォールスアラーム数。Noise 試行でヒットと応答した回数（非負整数）。
        n_crs: 正棄却数。Noise 試行で正しく棄却した回数（非負整数）。
        correction: エッジケース補正方法。以下のいずれかを指定する。

            - ``"hautus"`` （デフォルト）: Hautus (1995) の補正を適用する。
            - ``"none"``: 補正なし。

    Returns:
        以下のキーを持つ辞書:

        - ``"dprime"`` (float): 弁別感度 d'。算出不能時は ``np.nan``。
        - ``"criterion"`` (float): 判断基準 c。算出不能時は ``np.nan``。

    Examples:
        >>> result = compute_sdt_metrics(8, 2, 2, 8)
        >>> result["dprime"]
        2.189...
        >>> result["criterion"]
        0.0
        >>> result = compute_sdt_metrics(0, 0, 0, 0)
        >>> import math; math.isnan(result["dprime"])
        True
    """
    hit_rate, fa_rate = _compute_rates(
        n_hits, n_misses, n_fas, n_crs, correction=correction
    )
    if hit_rate is None or fa_rate is None:
        return {"dprime": float(np.nan), "criterion": float(np.nan)}

    z_hit = float(norm.ppf(hit_rate))
    z_fa = float(norm.ppf(fa_rate))

    return {
        "dprime": z_hit - z_fa,
        "criterion": -0.5 * (z_hit + z_fa),
    }

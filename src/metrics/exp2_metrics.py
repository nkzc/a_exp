"""実験2 指標算出モジュール.

心拍・呼吸モダリティ弁別課題（実験2）において、各条件（Block / Switch / Dual）
ごとの d' を算出し、Switch cost および Δd' を計算する。

SDT の定義:
    - Signal（1）: 心拍同期刺激（Heartbeat-synced stimulus）
    - Noise（0）: 呼吸同期刺激（Respiration-synced stimulus）
    - Hit   : stimulus==1 かつ response==1
    - Miss  : stimulus==1 かつ response==0
    - FA    : stimulus==0 かつ response==1
    - CR    : stimulus==0 かつ response==0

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
import pandas as pd

from .sdt import compute_dprime


def compute_dprime_per_condition(
    df: pd.DataFrame,
    *,
    condition_col: str = "condition",
    stimulus_col: str = "stimulus",
    response_col: str = "response",
    conditions: list[str] | None = None,
    correction: Literal["hautus", "none"] = "hautus",
) -> dict[str, float]:
    """各条件（Block・Switch・Dual）ごとに d' を算出する.

    入力 DataFrame を条件ごとに分割し、Signal Detection Theory に基づく
    弁別感度 d' を条件ごとに算出して辞書形式で返す。

    .. math::

        d' = \\Phi^{-1}(H) - \\Phi^{-1}(F)

    ここで :math:`H` はヒット率、:math:`F` はフォールスアラーム率、
    :math:`\\Phi^{-1}` は標準正規分布の逆累積分布関数を表す。

    Args:
        df: 試行データ。少なくとも ``condition_col``、``stimulus_col``、
            ``response_col`` の3列を含む必要がある。各行が1試行に対応する。
        condition_col: 条件ラベルを格納した列名。デフォルトは ``"condition"``。
            列の値は ``"Block"``、``"Switch"``、``"Dual"`` などの文字列を想定する。
        stimulus_col: 刺激の種別を格納した列名。デフォルトは ``"stimulus"``。
            1 = Heartbeat（Signal）、0 = Respiration（Noise）を想定する。
        response_col: 参加者の応答を格納した列名。デフォルトは ``"response"``。
            1 = "Heart" と応答、0 = "Breath" と応答を想定する。
        conditions: 算出対象の条件ラベルリスト。``None`` の場合は
            ``df[condition_col]`` に含まれる全ユニーク値を使用する。
            指定した条件がデータ内に存在しない場合、その条件の d' は
            ``np.nan`` となる（試行数ゼロとして ``compute_dprime`` が処理する）。
        correction: Hautus 補正の適用有無。``compute_dprime`` に渡す。

            - ``"hautus"`` （デフォルト）: Hautus (1995) の補正を適用する。
            - ``"none"``: 補正なし。

    Returns:
        条件名をキー、d' の値（float）を値とする辞書。
        算出不能な条件は ``np.nan`` を返す。
        例: ``{"Block": 1.5, "Switch": 1.2, "Dual": 1.8}``

    Notes:
        - ``conditions`` に指定した条件が DataFrame に存在しない場合、
          試行数がゼロになるため ``compute_dprime`` が ``np.nan`` を返す。
        - Hautus (1995) 補正は、ヒット率・フォールスアラーム率が 0 または 1 に
          なる場合でも有限の d' を保証する。

    Examples:
        >>> import pandas as pd
        >>> df = pd.DataFrame({
        ...     "condition": ["Block"] * 20 + ["Switch"] * 20 + ["Dual"] * 20,
        ...     "stimulus": [1, 0] * 30,
        ...     "response": [1, 0] * 30,
        ... })
        >>> result = compute_dprime_per_condition(df)
        >>> isinstance(result, dict)
        True
        >>> set(result.keys()) == {"Block", "Switch", "Dual"}
        True
    """
    target_conditions: list[str] = (
        conditions if conditions is not None else list(df[condition_col].unique())
    )

    result: dict[str, float] = {}
    for cond in target_conditions:
        sub = df[df[condition_col] == cond]
        n_hits = int(((sub[stimulus_col] == 1) & (sub[response_col] == 1)).sum())
        n_misses = int(((sub[stimulus_col] == 1) & (sub[response_col] == 0)).sum())
        n_fas = int(((sub[stimulus_col] == 0) & (sub[response_col] == 1)).sum())
        n_crs = int(((sub[stimulus_col] == 0) & (sub[response_col] == 0)).sum())
        result[cond] = compute_dprime(n_hits, n_misses, n_fas, n_crs, correction=correction)

    return result


def compute_switch_cost(dprime_block: float, dprime_switch: float) -> float:
    """Switch cost を算出する.

    Block 条件と Switch 条件の d' の差として Switch cost を算出する。
    Switch cost は、モダリティ切替に伴う認知コストを反映する指標である。

    .. math::

        \\text{Switch cost} = d'_{\\text{Switch}} - d'_{\\text{Block}}

    Args:
        dprime_block: Block 条件（単一モダリティ・連続提示）の d' 値。
        dprime_switch: Switch 条件（単一モダリティ・切替提示）の d' 値。

    Returns:
        Switch cost の値（float）。

        - **負の値**: Switch 条件の成績が Block より低い。
          モダリティ切替に伴う認知コストを反映する（典型的なパターン）。
        - **正の値**: Switch 条件の成績が Block より高い（稀）。
        - 入力に ``np.nan`` が含まれる場合は ``np.nan`` を返す
          （float 演算の自然な動作による）。

    Examples:
        >>> compute_switch_cost(2.0, 1.5)
        -0.5
        >>> compute_switch_cost(1.5, 2.0)
        0.5
        >>> import numpy as np; import math
        >>> math.isnan(compute_switch_cost(float("nan"), 1.5))
        True
    """
    return float(dprime_switch - dprime_block)


def compute_delta_dprime(dprime_block: float, dprime_dual: float) -> float:
    """Δd' を算出する.

    Block 条件と Dual 条件の d' の差として Δd' を算出する。
    Δd' は、二重モダリティ同時提示が弁別成績に与える影響を反映する指標である。

    .. math::

        \\Delta d' = d'_{\\text{Dual}} - d'_{\\text{Block}}

    Args:
        dprime_block: Block 条件（単一モダリティ・連続提示）の d' 値。
        dprime_dual: Dual 条件（二重モダリティ同時提示）の d' 値。

    Returns:
        Δd' の値（float）。

        - **正の値**: Dual 条件で成績が向上。
          両モダリティ同時参照による相乗効果を反映する。
        - **負の値**: Dual 条件で成績が低下。
          二重課題負荷による弁別能力の低下を反映する。
        - 入力に ``np.nan`` が含まれる場合は ``np.nan`` を返す
          （float 演算の自然な動作による）。

    Examples:
        >>> compute_delta_dprime(1.5, 2.0)
        0.5
        >>> compute_delta_dprime(2.0, 1.5)
        -0.5
        >>> import math
        >>> math.isnan(compute_delta_dprime(1.5, float("nan")))
        True
    """
    return float(dprime_dual - dprime_block)

"""実験2（心拍・呼吸モダリティ弁別課題）の線形混合モデル（LMM）解析モジュール.

d'（弁別感度）・M-ratio（メタ認知効率）・Switch cost・Δd' をそれぞれ従属変数として
LMM を fitting し、群（ASD/TD）× 提示形式（Block/Switch/Dual）の交互作用を推定する。

モデル仕様:
    - 固定効果: 群 × 提示形式 + JART スコア
    - ランダム効果: 参加者（ランダム切片）
    - 推定法: ML（REML=False）、尤度比検定に対応

主要な検定仮説:
    - **仮説③**: Switch cost の群差
      → ``C(group)[T.TD]:C(presentation_format)[T.Switch]`` 項
    - **仮説④**: Δd' の群差
      → ``C(group)[T.TD]:C(presentation_format)[T.Dual]`` 項

Notes:
    statsmodels の MixedLM を使用する。収束警告（ConvergenceWarning）は
    statsmodels がそのまま出力するため、呼び出し元でハンドリングすること。
    提示形式（Block/Switch/Dual）は3水準のカテゴリ変数として扱われ、
    statsmodels が自動的に参照カテゴリを設定する（デフォルトはアルファベット順で
    最初の水準、すなわち ``"Block"``）。
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from ..utils.constants import (
    COL_DELTA_DPRIME,
    COL_DPRIME,
    COL_GROUP,
    COL_JART_SCORE,
    COL_M_RATIO,
    COL_PARTICIPANT_ID,
    COL_PRESENTATION_FORMAT,
    COL_SWITCH_COST,
    LMM_REML,
    LMM_RE_FORMULA,
    RESULTS_TABLES_DIR,
)
from .lmm_base import extract_interaction_stats as extract_interaction_stats  # noqa: F401
from .lmm_base import fit_lmm
from .lmm_base import save_lmm_results as _base_save_lmm_results

if TYPE_CHECKING:
    from statsmodels.regression.mixed_linear_model import MixedLMResultsWrapper  # type: ignore[import-untyped]


def fit_lmm_exp2(
    df: pd.DataFrame,
    dependent_var: str,
    *,
    participant_col: str = COL_PARTICIPANT_ID,
    group_col: str = COL_GROUP,
    presentation_col: str = COL_PRESENTATION_FORMAT,
    jart_col: str = COL_JART_SCORE,
    reml: bool = LMM_REML,
    re_formula: str = LMM_RE_FORMULA,
) -> "MixedLMResultsWrapper":
    """指定した従属変数について実験2の LMM を fitting して結果オブジェクトを返す.

    群（ASD/TD）× 提示形式（Block/Switch/Dual）の交互作用を固定効果に含め、
    JART スコアを共変量として加える。ランダム効果は参加者ごとのランダム切片のみ。
    内部では :func:`~lmm_base.fit_lmm` を呼び出す。

    フォーミュラ::

        dependent_var ~ C(group_col) * C(presentation_col) + jart_col

    ``C(...)`` は statsmodels のカテゴリ変数指定。``*`` は主効果と交互作用を含む。
    提示形式は Block・Switch・Dual の3水準であり、参照カテゴリは statsmodels が
    アルファベット順に自動設定する（デフォルト: ``"Block"``）。

    主要な検定仮説:
        - **仮説③** Switch cost の群差:
          ``C(group)[T.TD]:C(presentation_format)[T.Switch]`` 項を確認する。
        - **仮説④** Δd' の群差:
          ``C(group)[T.TD]:C(presentation_format)[T.Dual]`` 項を確認する。

    Args:
        df: 解析データ。少なくとも ``participant_col``・``group_col``・
            ``presentation_col``・``jart_col``・``dependent_var`` の列を持つこと。
        dependent_var: 従属変数の列名
            （例: ``"dprime"``, ``"m_ratio"``, ``"switch_cost"``, ``"delta_dprime"``）。
        participant_col: 参加者 ID 列名。ランダム効果のグルーピングに使用する。
            デフォルトは :data:`~src.utils.constants.COL_PARTICIPANT_ID`。
        group_col: 群ラベル列名（``"ASD"`` / ``"TD"``）。
            デフォルトは :data:`~src.utils.constants.COL_GROUP`。
        presentation_col: 提示形式列名（``"Block"`` / ``"Switch"`` / ``"Dual"``）。
            デフォルトは :data:`~src.utils.constants.COL_PRESENTATION_FORMAT`。
        jart_col: JART スコア列名。連続量の共変量として固定効果に含める。
            デフォルトは :data:`~src.utils.constants.COL_JART_SCORE`。
        reml: REML を使うか否か。``False``（デフォルト）は ML 推定を行い、
            尤度比検定を可能にする。
        re_formula: ランダム効果のフォーミュラ。
            デフォルト ``"~1"`` はランダム切片のみ。

    Returns:
        fitting 済みの LMM 結果オブジェクト（``MixedLMResultsWrapper``）。
        係数・標準誤差・p 値などへのアクセスは ``result.params``・
        ``result.bse``・``result.pvalues`` から行う。

    Raises:
        KeyError: ``df`` に必要な列が存在しない場合。バリデーションは行わず
            そのまま伝播する。
        numpy.linalg.LinAlgError: 行列が特異の場合など、statsmodels 内部で
            数値計算が失敗した場合。
        ConvergenceWarning: モデルが収束しなかった場合に statsmodels が発行する。
            例外ではなく警告として伝播するため、呼び出し元で
            ``warnings.catch_warnings`` を使ってハンドリングすること。

    Examples:
        >>> import pandas as pd
        >>> df = pd.DataFrame({
        ...     "participant_id": ["P1", "P1", "P1", "P2", "P2", "P2"],
        ...     "group": ["ASD"] * 3 + ["TD"] * 3,
        ...     "presentation_format": ["Block", "Switch", "Dual"] * 2,
        ...     "jart_score": [50.0] * 3 + [55.0] * 3,
        ...     "dprime": [1.0, 0.8, 0.9, 1.2, 1.0, 1.1],
        ... })
        >>> result = fit_lmm_exp2(df, "dprime")
        >>> result.params  # doctest: +SKIP
        ...
    """
    return fit_lmm(
        df,
        dependent_var,
        group_col,
        presentation_col,
        participant_col=participant_col,
        jart_col=jart_col,
        reml=reml,
        re_formula=re_formula,
    )


def run_lmm_exp2_all(
    df: pd.DataFrame,
    *,
    dependent_vars: list[str] | None = None,
    participant_col: str = COL_PARTICIPANT_ID,
    group_col: str = COL_GROUP,
    presentation_col: str = COL_PRESENTATION_FORMAT,
    jart_col: str = COL_JART_SCORE,
    reml: bool = LMM_REML,
    re_formula: str = LMM_RE_FORMULA,
) -> "dict[str, MixedLMResultsWrapper]":
    """d'・M-ratio・Switch cost・Δd' すべてについて LMM を実行し、結果辞書を返す.

    :func:`fit_lmm_exp2` を ``dependent_vars`` に指定した従属変数ごとに呼び出し、
    ``{従属変数名: MixedLMResultsWrapper}`` の辞書を返す。

    Args:
        df: 解析データ。:func:`fit_lmm_exp2` の ``df`` 引数と同じ要件。
        dependent_vars: 解析対象の従属変数名リスト。``None`` の場合は
            ``[COL_DPRIME, COL_M_RATIO, COL_SWITCH_COST, COL_DELTA_DPRIME]``、
            すなわち ``["dprime", "m_ratio", "switch_cost", "delta_dprime"]``
            を使用する。
        participant_col: 参加者 ID 列名。
            デフォルトは :data:`~src.utils.constants.COL_PARTICIPANT_ID`。
        group_col: 群ラベル列名。
            デフォルトは :data:`~src.utils.constants.COL_GROUP`。
        presentation_col: 提示形式列名。
            デフォルトは :data:`~src.utils.constants.COL_PRESENTATION_FORMAT`。
        jart_col: JART スコア列名。
            デフォルトは :data:`~src.utils.constants.COL_JART_SCORE`。
        reml: REML を使うか否か。デフォルトは ``False``（ML 推定）。
        re_formula: ランダム効果のフォーミュラ。デフォルトは ``"~1"``。

    Returns:
        ``{従属変数名: MixedLMResultsWrapper}`` の辞書。キーは
        ``dependent_vars`` の各要素（デフォルトでは ``"dprime"``・
        ``"m_ratio"``・``"switch_cost"``・``"delta_dprime"``）。

    Raises:
        KeyError: ``df`` に必要な列が存在しない場合。
        ConvergenceWarning: いずれかのモデルが収束しなかった場合。

    Examples:
        >>> import pandas as pd
        >>> df = pd.DataFrame({
        ...     "participant_id": ["P1", "P1", "P1", "P2", "P2", "P2"],
        ...     "group": ["ASD"] * 3 + ["TD"] * 3,
        ...     "presentation_format": ["Block", "Switch", "Dual"] * 2,
        ...     "jart_score": [50.0] * 3 + [55.0] * 3,
        ...     "dprime": [1.0, 0.8, 0.9, 1.2, 1.0, 1.1],
        ...     "m_ratio": [0.8, 0.7, 0.75, 0.9, 0.85, 0.88],
        ...     "switch_cost": [0.0, -0.2, 0.0, 0.0, -0.2, 0.0],
        ...     "delta_dprime": [0.0, 0.0, -0.1, 0.0, 0.0, -0.1],
        ... })
        >>> results = run_lmm_exp2_all(df)
        >>> set(results.keys()) == {"dprime", "m_ratio", "switch_cost", "delta_dprime"}
        True
    """
    if dependent_vars is None:
        dependent_vars = [COL_DPRIME, COL_M_RATIO, COL_SWITCH_COST, COL_DELTA_DPRIME]

    results: dict[str, MixedLMResultsWrapper] = {}
    for dv in dependent_vars:
        results[dv] = fit_lmm_exp2(
            df,
            dv,
            participant_col=participant_col,
            group_col=group_col,
            presentation_col=presentation_col,
            jart_col=jart_col,
            reml=reml,
            re_formula=re_formula,
        )
    return results


def save_lmm_exp2_results(
    results: "dict[str, MixedLMResultsWrapper]",
    output_dir: str | Path = RESULTS_TABLES_DIR,
    *,
    prefix: str = "lmm_exp2",
) -> list[Path]:
    """実験2の LMM 結果サマリを CSV ファイルとして保存する.

    :func:`run_lmm_exp2_all` の戻り値を受け取り、各従属変数について以下の
    2 ファイルを ``output_dir`` に保存する。

    1. ``{prefix}_{dependent_var}_summary.csv``
       固定効果の係数表（``result.summary().tables[1]`` の内容）。
    2. ``{prefix}_{dependent_var}_interaction.csv``
       交互作用項の統計量（:func:`extract_interaction_stats` の結果）。

    ``output_dir`` が存在しない場合は自動的に作成する。
    内部では :func:`~lmm_base.save_lmm_results` を呼び出す薄いラッパー。

    Args:
        results: ``{従属変数名: MixedLMResultsWrapper}`` の辞書。
            :func:`run_lmm_exp2_all` の戻り値を渡すことを想定している。
        output_dir: 保存先ディレクトリのパス（文字列または ``Path``）。
            デフォルトは :data:`~src.utils.constants.RESULTS_TABLES_DIR`
            （``"results/tables"``）。存在しない場合は ``mkdir`` で作成する。
        prefix: 保存ファイル名のプレフィックス。デフォルトは ``"lmm_exp2"``。

    Returns:
        保存したファイルの絶対パスのリスト（``list[Path]``）。
        各従属変数につき 2 ファイル（summary + interaction）が含まれる。

    Raises:
        PermissionError: ``output_dir`` への書き込み権限がない場合。
        OSError: ディレクトリ作成やファイル書き込みに失敗した場合。

    Examples:
        >>> import tempfile
        >>> results = run_lmm_exp2_all(df)  # doctest: +SKIP
        >>> with tempfile.TemporaryDirectory() as tmpdir:  # doctest: +SKIP
        ...     saved = save_lmm_exp2_results(results, tmpdir)
        ...     print(len(saved))  # 従属変数4つ × 2ファイル = 8
        8
    """
    return _base_save_lmm_results(results, output_dir, prefix=prefix)

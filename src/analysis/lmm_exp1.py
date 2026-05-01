"""実験1（心拍弁別課題: HRD）の線形混合モデル（LMM）解析モジュール.

α（バイアス）・β（精度の逆数）・M-ratio（メタ認知効率）をそれぞれ従属変数として
LMM を fitting し、群（ASD/TD）× 条件（内受容/外受容）の交互作用を推定する。

モデル仕様:
    - 固定効果: 群 × 条件 + JART スコア
    - ランダム効果: 参加者（ランダム切片）
    - 推定法: ML（REML=False）、尤度比検定に対応

Notes:
    statsmodels の MixedLM を使用する。収束警告（ConvergenceWarning）は
    statsmodels がそのまま出力するため、呼び出し元でハンドリングすること。
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
import statsmodels.formula.api as smf  # type: ignore[import-untyped]

from ..utils.constants import (
    COL_ALPHA,
    COL_BETA,
    COL_CONDITION,
    COL_GROUP,
    COL_JART_SCORE,
    COL_M_RATIO,
    COL_PARTICIPANT_ID,
    LMM_REML,
    LMM_RE_FORMULA,
    RESULTS_TABLES_DIR,
)

if TYPE_CHECKING:
    from statsmodels.regression.mixed_linear_model import MixedLMResultsWrapper  # type: ignore[import-untyped]


def fit_lmm_exp1(
    df: pd.DataFrame,
    dependent_var: str,
    *,
    participant_col: str = COL_PARTICIPANT_ID,
    group_col: str = COL_GROUP,
    condition_col: str = COL_CONDITION,
    jart_col: str = COL_JART_SCORE,
    reml: bool = LMM_REML,
    re_formula: str = LMM_RE_FORMULA,
) -> "MixedLMResultsWrapper":
    """指定した従属変数について実験1の LMM を fitting して結果オブジェクトを返す.

    群（ASD/TD）× 条件（内受容/外受容）の交互作用を固定効果に含め、
    JART スコアを共変量として加える。ランダム効果は参加者ごとのランダム切片のみ。

    フォーミュラ::

        dependent_var ~ C(group_col) * C(condition_col) + jart_col

    ``C(...)`` は statsmodels のカテゴリ変数指定。``*`` は主効果と交互作用を含む。

    Args:
        df: 解析データ。少なくとも ``participant_col``・``group_col``・
            ``condition_col``・``jart_col``・``dependent_var`` の列を持つこと。
        dependent_var: 従属変数の列名（例: ``"alpha"``, ``"beta"``, ``"m_ratio"``）。
        participant_col: 参加者 ID 列名。ランダム効果のグルーピングに使用する。
            デフォルトは :data:`~src.utils.constants.COL_PARTICIPANT_ID`。
        group_col: 群ラベル列名（``"ASD"`` / ``"TD"``）。
            デフォルトは :data:`~src.utils.constants.COL_GROUP`。
        condition_col: 条件ラベル列名（``"interoception"`` / ``"exteroception"``）。
            デフォルトは :data:`~src.utils.constants.COL_CONDITION`。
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
            例外ではなく警告として伝播するため、呼び出し元で ``warnings.catch_warnings``
            を使ってハンドリングすること。

    Examples:
        >>> import pandas as pd
        >>> df = pd.DataFrame({
        ...     "participant_id": ["P1", "P1", "P2", "P2"],
        ...     "group": ["ASD", "ASD", "TD", "TD"],
        ...     "condition": ["interoception", "exteroception"] * 2,
        ...     "jart_score": [50.0, 50.0, 55.0, 55.0],
        ...     "alpha": [0.1, 0.2, 0.15, 0.25],
        ... })
        >>> result = fit_lmm_exp1(df, "alpha")
        >>> result.params  # doctest: +SKIP
        ...
    """
    formula = (
        f"{dependent_var} ~ C({group_col}) * C({condition_col}) + {jart_col}"
    )
    model = smf.mixedlm(
        formula=formula,
        data=df,
        groups=df[participant_col],
        re_formula=re_formula,
    )
    result: MixedLMResultsWrapper = model.fit(reml=reml)
    return result


def run_lmm_exp1_all(
    df: pd.DataFrame,
    *,
    dependent_vars: list[str] | None = None,
    participant_col: str = COL_PARTICIPANT_ID,
    group_col: str = COL_GROUP,
    condition_col: str = COL_CONDITION,
    jart_col: str = COL_JART_SCORE,
    reml: bool = LMM_REML,
    re_formula: str = LMM_RE_FORMULA,
) -> "dict[str, MixedLMResultsWrapper]":
    """α・β・M-ratio すべてについて LMM を実行し、結果辞書を返す.

    :func:`fit_lmm_exp1` を ``dependent_vars`` に指定した従属変数ごとに呼び出し、
    ``{従属変数名: MixedLMResultsWrapper}`` の辞書を返す。

    Args:
        df: 解析データ。:func:`fit_lmm_exp1` の ``df`` 引数と同じ要件。
        dependent_vars: 解析対象の従属変数名リスト。``None`` の場合は
            ``[COL_ALPHA, COL_BETA, COL_M_RATIO]``、すなわち
            ``["alpha", "beta", "m_ratio"]`` を使用する。
        participant_col: 参加者 ID 列名。
            デフォルトは :data:`~src.utils.constants.COL_PARTICIPANT_ID`。
        group_col: 群ラベル列名。
            デフォルトは :data:`~src.utils.constants.COL_GROUP`。
        condition_col: 条件ラベル列名。
            デフォルトは :data:`~src.utils.constants.COL_CONDITION`。
        jart_col: JART スコア列名。
            デフォルトは :data:`~src.utils.constants.COL_JART_SCORE`。
        reml: REML を使うか否か。デフォルトは ``False``（ML 推定）。
        re_formula: ランダム効果のフォーミュラ。デフォルトは ``"~1"``。

    Returns:
        ``{従属変数名: MixedLMResultsWrapper}`` の辞書。キーは
        ``dependent_vars`` の各要素（デフォルトでは ``"alpha"``・
        ``"beta"``・``"m_ratio"``）。

    Raises:
        KeyError: ``df`` に必要な列が存在しない場合。
        ConvergenceWarning: いずれかのモデルが収束しなかった場合。

    Examples:
        >>> import pandas as pd
        >>> df = pd.DataFrame({
        ...     "participant_id": ["P1", "P1", "P2", "P2"],
        ...     "group": ["ASD", "ASD", "TD", "TD"],
        ...     "condition": ["interoception", "exteroception"] * 2,
        ...     "jart_score": [50.0, 50.0, 55.0, 55.0],
        ...     "alpha": [0.1, 0.2, 0.15, 0.25],
        ...     "beta": [1.0, 1.1, 0.9, 1.2],
        ...     "m_ratio": [0.8, 0.9, 0.7, 1.0],
        ... })
        >>> results = run_lmm_exp1_all(df)
        >>> set(results.keys()) == {"alpha", "beta", "m_ratio"}
        True
    """
    if dependent_vars is None:
        dependent_vars = [COL_ALPHA, COL_BETA, COL_M_RATIO]

    results: dict[str, MixedLMResultsWrapper] = {}
    for dv in dependent_vars:
        results[dv] = fit_lmm_exp1(
            df,
            dv,
            participant_col=participant_col,
            group_col=group_col,
            condition_col=condition_col,
            jart_col=jart_col,
            reml=reml,
            re_formula=re_formula,
        )
    return results


def extract_interaction_stats(
    result: "MixedLMResultsWrapper",
    group_col: str = COL_GROUP,
    condition_col: str = COL_CONDITION,
) -> pd.DataFrame:
    """LMM 結果から交互作用項の統計量を抽出して DataFrame として返す.

    statsmodels は交互作用項の係数名を ``"C(group):C(condition)"`` のような形式で
    登録する。本関数は ``result.params.index`` から ``":"`` を含む項をすべて抽出し、
    推定値・標準誤差・z 統計量・p 値をまとめた DataFrame を返す。

    Args:
        result: :func:`fit_lmm_exp1` または :func:`run_lmm_exp1_all` が返す
            fitting 済みの LMM 結果オブジェクト。
        group_col: 群ラベル列名。交互作用項の識別には現在使用しないが、
            将来の拡張のために引数として保持する。
            デフォルトは :data:`~src.utils.constants.COL_GROUP`。
        condition_col: 条件ラベル列名。同上。
            デフォルトは :data:`~src.utils.constants.COL_CONDITION`。

    Returns:
        以下の列を持つ ``pd.DataFrame``。交互作用項が存在しない場合は
        空の DataFrame を返す。

        - ``"term"`` (str): statsmodels が登録した係数名
          （例: ``"C(group)[T.TD]:C(condition)[T.interoception]"``）。
        - ``"coef"`` (float): 推定値（``result.params[term]``）。
        - ``"se"`` (float): 標準誤差（``result.bse[term]``）。
        - ``"z"`` (float): z 統計量（``result.tvalues[term]``）。
        - ``"p_value"`` (float): p 値（``result.pvalues[term]``）。

    Examples:
        >>> # fit_lmm_exp1 の結果を受け取って交互作用項を抽出する
        >>> result = fit_lmm_exp1(df, "alpha")  # doctest: +SKIP
        >>> stats = extract_interaction_stats(result)  # doctest: +SKIP
        >>> "term" in stats.columns  # doctest: +SKIP
        True
    """
    interaction_terms = [
        name for name in result.params.index if ":" in name
    ]

    if not interaction_terms:
        return pd.DataFrame(columns=["term", "coef", "se", "z", "p_value"])

    rows: list[dict[str, object]] = []
    for term in interaction_terms:
        rows.append(
            {
                "term": term,
                "coef": float(result.params[term]),
                "se": float(result.bse[term]),
                "z": float(result.tvalues[term]),
                "p_value": float(result.pvalues[term]),
            }
        )

    return pd.DataFrame(rows, columns=["term", "coef", "se", "z", "p_value"])


def save_lmm_results(
    results: "dict[str, MixedLMResultsWrapper]",
    output_dir: str | Path = RESULTS_TABLES_DIR,
    *,
    prefix: str = "lmm_exp1",
) -> list[Path]:
    """LMM 結果サマリを CSV ファイルとして保存する.

    :func:`run_lmm_exp1_all` の戻り値を受け取り、各従属変数について以下の
    2 ファイルを ``output_dir`` に保存する。

    1. ``{prefix}_{dependent_var}_summary.csv``
       固定効果の係数表（``result.summary().tables[1]`` の内容）。
    2. ``{prefix}_{dependent_var}_interaction.csv``
       交互作用項の統計量（:func:`extract_interaction_stats` の結果）。

    ``output_dir`` が存在しない場合は自動的に作成する。

    Args:
        results: ``{従属変数名: MixedLMResultsWrapper}`` の辞書。
            :func:`run_lmm_exp1_all` の戻り値を渡すことを想定している。
        output_dir: 保存先ディレクトリのパス（文字列または ``Path``）。
            デフォルトは :data:`~src.utils.constants.RESULTS_TABLES_DIR`
            （``"results/tables"``）。存在しない場合は ``mkdir`` で作成する。
        prefix: 保存ファイル名のプレフィックス。デフォルトは ``"lmm_exp1"``。

    Returns:
        保存したファイルの絶対パスのリスト（``list[Path]``）。
        各従属変数につき 2 ファイル（summary + interaction）が含まれる。

    Raises:
        PermissionError: ``output_dir`` への書き込み権限がない場合。
        OSError: ディレクトリ作成やファイル書き込みに失敗した場合。

    Examples:
        >>> import tempfile, pathlib
        >>> results = run_lmm_exp1_all(df)  # doctest: +SKIP
        >>> with tempfile.TemporaryDirectory() as tmpdir:  # doctest: +SKIP
        ...     saved = save_lmm_results(results, tmpdir)
        ...     print(len(saved))  # 従属変数3つ × 2ファイル = 6
        6
    """
    # [bug-1 対応] 相対パスを絶対パスに解決する
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []

    for dv, result in results.items():
        # 1. 固定効果の係数表を保存
        # summary().tables[1] は statsmodels>=0.14 では pd.DataFrame を返す
        summary_df = result.summary().tables[1]
        summary_path = out_dir / f"{prefix}_{dv}_summary.csv"
        summary_df.to_csv(summary_path)
        saved_paths.append(summary_path)

        # 2. 交互作用項の統計量を保存
        interaction_df = extract_interaction_stats(result)
        interaction_path = out_dir / f"{prefix}_{dv}_interaction.csv"
        interaction_df.to_csv(interaction_path, index=False)
        saved_paths.append(interaction_path)

    return saved_paths

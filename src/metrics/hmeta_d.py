"""HMeta-d 法によるメタ認知効率（M-ratio）算出モジュール.

HMeta-d 法（Fleming, 2017）を用いて参加者の確信度評定データからメタ認知効率
``M-ratio = meta-d' / d'`` を推定する。MLE による推定には ``metadpy.mle.metad``
を使用する。

References:
    Fleming, S. M. (2017). HMeta-d: hierarchical Bayesian estimation of
    metacognitive efficiency from confidence ratings.
    Neuroscience of Consciousness, 2017(1), nix007.
    https://doi.org/10.1093/nc/nix007

    Maniscalco, B., & Lau, H. (2012). A signal detection theoretic approach
    for estimating metacognitive sensitivity from confidence ratings.
    Consciousness and Cognition, 21(1), 422-430.
    https://doi.org/10.1016/j.concog.2011.09.021
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .sdt import compute_dprime


def compute_mratio(
    stimuli: NDArray[np.int_],
    responses: NDArray[np.int_],
    confidence: NDArray[np.int_],
    nRatings: int = 4,
    *,
    min_trials: int = 20,
) -> Optional[float]:
    """試行ごとのデータから M-ratio（メタ認知効率）を算出する.

    HMeta-d 法（Fleming, 2017）に基づき、確信度評定データを用いて
    MLE（最尤推定）で meta-d' を推定し、M-ratio を算出する。

    .. math::

        M\\text{-ratio} = \\frac{\\text{meta-}d'}{d'}

    ここで :math:`d'` は Signal Detection Theory による弁別感度、
    :math:`\\text{meta-}d'` は確信度評定から推定されるメタ認知感度を表す。

    Args:
        stimuli: 刺激ラベルの 1 次元配列（shape: ``(n,)``、dtype: int）。
            ``1`` = Signal、``0`` = Noise。
        responses: 参加者の応答の 1 次元配列（shape: ``(n,)``、dtype: int）。
            ``1`` = "Signal と判断"、``0`` = "Noise と判断"。
        confidence: 確信度評定の 1 次元配列（shape: ``(n,)``、dtype: int）。
            ``1``〜``nRatings`` の整数値。
        nRatings: 確信度の段階数。デフォルトは ``4``。
        min_trials: 最小試行数。``len(stimuli)`` がこの値を下回る場合は
            ``UserWarning`` を発して ``None`` を返す。デフォルトは ``20``。

    Returns:
        M-ratio（float）。以下の場合は ``None`` を返す。

        - 試行数が ``min_trials`` 未満
        - ``d'`` が 0 または NaN（M-ratio の分母が 0 になるため）
        - MLE 推定時に ``ValueError`` が発生した場合

    Raises:
        ValueError: 以下のいずれかに該当する場合。

            - ``stimuli``、``responses``、``confidence`` の shape が一致しない
            - ``stimuli`` に ``{0, 1}`` 以外の値が含まれる
            - ``responses`` に ``{0, 1}`` 以外の値が含まれる
            - ``confidence`` に ``1``〜``nRatings`` の範囲外の値が含まれる

    Notes:
        - ``metadpy.mle.metad`` の ``padding=True``（デフォルト）を使用して
          ゼロカウントによる推定不安定を抑制している。
        - d' の算出には Hautus (1995) 補正を適用している。
        - ``accuracy`` 列は ``stimuli == responses`` で作成する。
        - [doc-1 対応] 本関数で算出する d'（``compute_dprime`` による Hautus 補正値）は、
          ``metadpy`` が内部で算出する d' と若干異なる場合がある（padding の有無による）。
          M-ratio の分母には本関数で算出した d' を使用する。

    Examples:
        >>> import numpy as np
        >>> rng = np.random.default_rng(42)
        >>> n = 60
        >>> stimuli = rng.integers(0, 2, size=n)
        >>> responses = stimuli.copy()
        >>> # 20% のエラーを混入
        >>> error_idx = rng.choice(n, size=12, replace=False)
        >>> responses[error_idx] = 1 - responses[error_idx]
        >>> confidence = rng.integers(1, 5, size=n)
        >>> result = compute_mratio(stimuli, responses, confidence, nRatings=4)
        >>> result is None or isinstance(result, float)
        True
    """
    # --- 1. 試行数チェック ---
    n_trials = len(stimuli)
    if n_trials < min_trials:
        warnings.warn(
            f"試行数が不足しています（{n_trials} < {min_trials}）。"
            "M-ratio の推定には少なくとも min_trials 試行が必要です。"
            "None を返します。",
            UserWarning,
            stacklevel=2,
        )
        return None

    # --- 2. 入力検証 ---
    stimuli = np.asarray(stimuli, dtype=np.int_)
    responses = np.asarray(responses, dtype=np.int_)
    confidence = np.asarray(confidence, dtype=np.int_)

    if stimuli.shape != responses.shape or stimuli.shape != confidence.shape:
        raise ValueError(
            "stimuli、responses、confidence の shape が一致しません。"
            f"stimuli: {stimuli.shape}, responses: {responses.shape}, "
            f"confidence: {confidence.shape}"
        )
    if not np.all(np.isin(stimuli, [0, 1])):
        raise ValueError(
            "stimuli には 0（Noise）または 1（Signal）のみを含めてください。"
            f"検出された値: {np.unique(stimuli)}"
        )
    if not np.all(np.isin(responses, [0, 1])):
        raise ValueError(
            "responses には 0（Noise と判断）または 1（Signal と判断）のみを"
            "含めてください。"
            f"検出された値: {np.unique(responses)}"
        )
    if not np.all((confidence >= 1) & (confidence <= nRatings)):
        raise ValueError(
            f"confidence には 1〜{nRatings} の整数のみを含めてください。"
            f"検出された値の範囲: [{confidence.min()}, {confidence.max()}]"
        )

    # --- 3. d' の算出 ---
    signal_mask = stimuli == 1
    noise_mask = stimuli == 0

    n_hits = int(np.sum(signal_mask & (responses == 1)))
    n_misses = int(np.sum(signal_mask & (responses == 0)))
    n_fas = int(np.sum(noise_mask & (responses == 1)))
    n_crs = int(np.sum(noise_mask & (responses == 0)))

    dprime = compute_dprime(n_hits, n_misses, n_fas, n_crs, correction="hautus")

    # --- 4. d' が 0 または NaN のとき None を返す ---
    # [bug-2 対応] 浮動小数点的に不安定な == 0.0 比較を abs() < 1e-9 に変更
    if np.isnan(dprime) or abs(dprime) < 1e-9:
        return None

    # --- 5. metadpy による meta-d' 推定 ---
    # accuracy 列: 刺激と応答が一致していれば 1（正答）、不一致なら 0（誤答）
    accuracy = (stimuli == responses).astype(np.int_)

    data = pd.DataFrame(
        {
            "stimuli": stimuli,
            "accuracy": accuracy,
            "confidence": confidence,
        }
    )

    try:
        from metadpy.mle import metad  # type: ignore[import-untyped]

        fit: pd.DataFrame = metad(
            data=data,
            nRatings=nRatings,
            stimuli="stimuli",
            accuracy="accuracy",
            confidence="confidence",
            verbose=0,
        )
    except (ValueError, RuntimeError, ZeroDivisionError) as exc:
        warnings.warn(
            f"metadpy の MLE 推定中にエラーが発生しました: {exc}。None を返します。",
            UserWarning,
            stacklevel=2,
        )
        return None

    meta_d: float = float(fit["meta_d"].iloc[0])

    # [bug-4 対応] meta_d が NaN の場合は M-ratio 算出不能のため None を返す
    if np.isnan(meta_d):
        return None

    # --- 6. M-ratio 算出と返却 ---
    # [bug-1 対応] ステップ番号コメントの欠番を修正（"6 & 7" → "6"）
    return float(meta_d / dprime)


def compute_mratio_from_counts(
    nR_S1: list[int],
    nR_S2: list[int],
    *,
    min_trials: int = 20,
) -> Optional[float]:
    """確信度カテゴリ別応答カウントから M-ratio（メタ認知効率）を算出する.

    ``metadpy.mle.metad`` の ``nR_S1`` / ``nR_S2`` 形式（確信度カテゴリごとの
    応答カウントベクトル）を直接受け付けるラッパー関数。実験1の Psi 法データ
    のように、試行ごとの生データではなくカウント集計済みデータを扱う際に使用する。

    ``nR_S1`` および ``nR_S2`` の要素数は ``2 * nRatings`` であり、
    順序は「S1 応答（確信度高→低）＋ S2 応答（確信度低→高）」となる。

    例：``nRatings=3`` の場合、``nR_S1 = [n_S1_rS1_r3, n_S1_rS1_r2, n_S1_rS1_r1,``
    ``n_S1_rS2_r1, n_S1_rS2_r2, n_S1_rS2_r3]``

    Args:
        nR_S1: Noise（S1）試行における各確信度カテゴリの応答数リスト
            （長さ ``2 * nRatings``）。
        nR_S2: Signal（S2）試行における各確信度カテゴリの応答数リスト
            （長さ ``2 * nRatings``）。
        min_trials: 最小試行数。``sum(nR_S1) + sum(nR_S2)`` がこの値を下回る
            場合は ``UserWarning`` を発して ``None`` を返す。
            デフォルトは ``20``。

    Returns:
        M-ratio（float）。以下の場合は ``None`` を返す。

        - 総試行数が ``min_trials`` 未満
        - ``d'`` が 0 または NaN（M-ratio の分母が 0、または推定不能なため）
        - MLE 推定時に ``ValueError`` が発生した場合

    Notes:
        - ``metadpy`` が返す ``d'`` は ``nR_S1``/``nR_S2`` から直接計算される値
          であり、``compute_dprime`` の結果と若干異なる場合がある（padding の有無
          による）。本関数では ``metadpy`` の推定値（``fit["dprime"]``）を分母に
          使用する。
        - ``metadpy.mle.metad`` の ``padding=True``（デフォルト）が適用される。

    Raises:
        ValueError: ``nR_S1`` と ``nR_S2`` の長さが異なる場合、または
            長さが偶数でない場合。

    Examples:
        >>> nR_S1 = [52, 32, 35, 13, 11, 5, 4, 2]
        >>> nR_S2 = [2, 5, 11, 13, 35, 32, 52, 52]
        >>> result = compute_mratio_from_counts(nR_S1, nR_S2)
        >>> result is None or isinstance(result, float)
        True
    """
    # --- 1. 形式検証（試行数チェックより先に実施）---
    if len(nR_S1) != len(nR_S2):
        raise ValueError(
            f"nR_S1 と nR_S2 の長さが一致しません。"
            f"nR_S1: {len(nR_S1)}, nR_S2: {len(nR_S2)}"
        )
    if len(nR_S1) % 2 != 0:
        raise ValueError(
            f"nR_S1 の長さは偶数（2 * nRatings）でなければなりません。"
            f"現在の長さ: {len(nR_S1)}"
        )

    # --- 2. 試行数チェック ---
    total_trials = sum(nR_S1) + sum(nR_S2)
    if total_trials < min_trials:
        warnings.warn(
            f"試行数が不足しています（{total_trials} < {min_trials}）。"
            "M-ratio の推定には少なくとも min_trials 試行が必要です。"
            "None を返します。",
            UserWarning,
            stacklevel=2,
        )
        return None

    # --- 3. metadpy による meta-d' 推定 ---
    nR_S1_arr = np.array(nR_S1, dtype=float)
    nR_S2_arr = np.array(nR_S2, dtype=float)

    try:
        from metadpy.mle import metad  # type: ignore[import-untyped]

        # [style-1 対応] nR_S1/nR_S2 形式で渡す場合、stimuli/accuracy/confidence は
        # metadpy 内部で参照されない。APIドキュメント上はデフォルト値（列名文字列）が
        # 設定されており、data=None のとき無視されるため、明示的な None 渡しは不要。
        fit: pd.DataFrame = metad(
            data=None,
            nRatings=len(nR_S1) // 2,
            nR_S1=nR_S1_arr,
            nR_S2=nR_S2_arr,
            verbose=0,
        )
    except (ValueError, RuntimeError, ZeroDivisionError) as exc:
        warnings.warn(
            f"metadpy の MLE 推定中にエラーが発生しました: {exc}。None を返します。",
            UserWarning,
            stacklevel=2,
        )
        return None

    # --- 4. d' と meta-d' の取得 ---
    d: float = float(fit["dprime"].iloc[0])

    # [bug-3 対応] compute_mratio の判定と対称に NaN チェックを追加
    if np.isnan(d) or abs(d) < 1e-9:
        return None

    meta_d: float = float(fit["meta_d"].iloc[0])

    # [bug-4 対応] meta_d が NaN の場合は M-ratio 算出不能のため None を返す
    if np.isnan(meta_d):
        return None

    # --- 5. M-ratio 算出と返却 ---
    return float(meta_d / d)

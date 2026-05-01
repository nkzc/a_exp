"""プロジェクト全体で使用する定数の定義.

列名・ラベル・モデル設定などのマジックナンバーをここに集約する。
コード中に文字列リテラルを直書きせず、このモジュールからインポートして使うこと。
"""

from __future__ import annotations

# ============================================================
# DataFrame 列名
# ============================================================

# ---- 共通 ----
COL_PARTICIPANT_ID: str = "participant_id"
COL_GROUP: str = "group"           # "ASD" または "TD"
COL_CONDITION: str = "condition"   # 実験1: "interoception" / "exteroception"
COL_JART_SCORE: str = "jart_score"

# ---- 実験1 従属変数 ----
COL_ALPHA: str = "alpha"
COL_BETA: str = "beta"
COL_M_RATIO: str = "m_ratio"

# ---- 実験2 従属変数（後で使用） ----
COL_DPRIME: str = "dprime"
COL_SWITCH_COST: str = "switch_cost"
COL_DELTA_DPRIME: str = "delta_dprime"

# ---- 実験2 固有 ----
COL_PRESENTATION_FORMAT: str = "presentation_format"  # "Block" / "Switch" / "Dual"

# ============================================================
# 群・条件ラベル
# ============================================================

GROUP_ASD: str = "ASD"
GROUP_TD: str = "TD"

CONDITION_INTEROCEPTION: str = "interoception"
CONDITION_EXTEROCEPTION: str = "exteroception"

# ---- 実験2 条件ラベル ----
CONDITION_BLOCK: str = "Block"
CONDITION_SWITCH: str = "Switch"
CONDITION_DUAL: str = "Dual"

# ============================================================
# LMM 設定
# ============================================================

LMM_RE_FORMULA: str = "~1"   # ランダム切片のみ
LMM_REML: bool = False        # 尤度比検定のため REML=False

# ============================================================
# ファイルパス
# ============================================================

RESULTS_TABLES_DIR: str = "results/tables"

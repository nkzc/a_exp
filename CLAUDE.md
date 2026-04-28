# CLAUDE.md — ASD 内受容感覚研究 解析プロジェクト

## プロジェクト概要

本プロジェクトは、自閉スペクトラム症（ASD）者における内受容感覚処理の計算論的分析を行うための実験データ解析コードベースである。

### 実験1：心拍弁別課題（HRD）
- 内受容条件（心拍 vs 音系列）と外受容統制条件（音系列 vs 音系列）の2条件
- 各参加者・各条件ごとに **α（バイアス）**、**β（精度の逆数）**、**M-ratio（メタ認知効率）** を算出
- LMM：群（ASD/TD）×条件（内受容/外受容）の交互作用を主要指標とし、JART スコアを共変量とする

### 実験2：心拍・呼吸モダリティ弁別課題
- Block（単一連続）、Switch（単一切替）、Dual（二重同時）の3条件
- 各参加者・各条件ごとに **d'（弁別感度）**、**Switch cost（d'_Switch − d'_Block）**、**Δd'（d'_Dual − d'_Block）**、**M-ratio** を算出
- LMM：群（ASD/TD）×提示形式（Block/Switch/Dual）の交互作用を主要指標とし、JART スコアを共変量とする

---

## フォルダ構成

```
project_root/
├── CLAUDE.md            ← このファイル
├── pyproject.toml       ← uv で管理する依存関係定義
├── docs/                ← ドキュメント・説明書
│   ├── overview.md      ← プロジェクト全体の説明
│   ├── exp1_spec.md     ← 実験1 指標の定義・計算仕様
│   └── exp2_spec.md     ← 実験2 指標の定義・計算仕様
├── src/                 ← ソースコード
│   ├── __init__.py
│   ├── metrics/         ← 指標算出モジュール
│   │   ├── __init__.py
│   │   ├── psi.py           # α・β 推定（Psi 法事後分布から）
│   │   ├── sdt.py           # d'（Signal Detection Theory）
│   │   ├── hmeta_d.py       # M-ratio（HMeta-d: meta-d'/d'）
│   │   └── exp2_metrics.py  # Switch cost・Δd' 算出
│   ├── analysis/        ← 統計解析モジュール
│   │   ├── __init__.py
│   │   ├── lmm_exp1.py      # 実験1 LMM（群×条件、JART 共変量）
│   │   └── lmm_exp2.py      # 実験2 LMM（群×提示形式、JART 共変量）
│   ├── preprocessing/   ← データ前処理モジュール
│   │   ├── __init__.py
│   │   ├── loader.py        # CSV/pickle ロードと型変換
│   │   └── validator.py     # データ整合性チェック
│   └── utils/           ← 共通ユーティリティ
│       ├── __init__.py
│       └── io.py            # 結果の保存・読み込みヘルパー
├── notebooks/           ← Jupyter Notebook（探索的分析・可視化・動作確認）
│   ├── tests/                   # Tester が作成する動作確認 Notebook
│   │   ├── check_psi.ipynb
│   │   ├── check_sdt.ipynb
│   │   ├── check_hmeta_d.ipynb
│   │   ├── check_exp2_metrics.ipynb
│   │   ├── check_lmm_exp1.ipynb
│   │   └── check_lmm_exp2.ipynb
│   ├── exp1_exploration.ipynb   # 実験1 データ探索・指標確認
│   └── exp2_exploration.ipynb   # 実験2 データ探索・指標確認
├── data/                ← データ（Git 管理外推奨）
│   ├── raw/             # 生データ（変更不可）
│   └── processed/       # 前処理済データ
└── results/             ← 解析結果出力先
    ├── figures/
    └── tables/
```

---

## エージェント構成（サブエージェント）

本プロジェクトでは、以下の**4役割のサブエージェント**構成で開発を進める。  
Claude Code の `Task` ツールを用いてサブエージェントを起動すること。

> **設計方針**：ドキュメント作成はコードを最も深く読む Reviewer の責務に統合する。
> 別エージェントに分離しても連携コストが増えるだけで利点が薄いため。

### 役割定義

#### 🎯 Leader（リーダー）
- **責務**：タスクの分解・指示・進捗管理のみ。コードもドキュメントも一切書かない。
- **行動規範**：
  - 実装タスクは「1ファイル1機能群」単位で Implementer に渡す
  - Reviewer のレポートを受け取り、修正要否を判断して Implementer に差し戻す
  - Tester の確認結果を受け取り、サイクルを継続するか完了とするかを判断する

#### 🔨 Implementer（実装者）
- **責務**：`src/` 配下のコード実装と、関数・クラス単位の inline docstring。
- **行動規範**：
  - `src/` 配下のファイルのみ編集する（`docs/` や `notebooks/` には触れない）
  - 型アノテーション（`typing` / `numpy.typing`）を必ず付ける
  - docstring は Google スタイルで記述する（引数・戻り値・数式の説明を含める）
  - Reviewer の指摘を受けたら、指摘への対応コメントを付けて修正する

#### 🔍 Reviewer（レビューワー）＋ドキュメント担当
- **責務**：コードレビュー、および `docs/` の作成・更新。コードを最も深く読む立場であるため、ドキュメント作成を兼務する。
- **行動規範（レビュー）**：
  - 数式・アルゴリズムの正確性を最優先に確認する
  - エッジケース（NaN、空配列、試行数不足など）を明示的に指摘する
  - 指摘は「種別（bug/style/perf/doc）：内容：修正案」形式で列挙する
  - 指摘ゼロの場合も「LGTM: 理由」を明示して返す
- **行動規範（ドキュメント）**：
  - LGTM 後に `docs/` を作成・更新する
  - `docs/exp1_spec.md`・`docs/exp2_spec.md` に指標の定義・計算式・引数を記述する
  - `docs/overview.md` にプロジェクト全体の構成と使い方を記述する
  - ドキュメントは**研究者（非エンジニア）が読んでも理解できる**水準で書く

#### 🧪 Tester（テスト実施者）
- **責務**：Reviewer の LGTM 後に、Jupyter Notebook で動作確認を行う。
- **行動規範**：
  - `notebooks/` 配下に対象モジュールごとの確認 Notebook を作成する
  - Notebook は「入力データ作成 → 関数呼び出し → 出力の可視化・アサーション」の3ステップ構成にする
  - `assert` 文または `np.testing` を用いて期待値との一致を明示的に確認する
  - 全セルを上から順に実行（Kernel > Restart & Run All）して再現可能なことを確認する
  - 問題があれば Leader 経由で Implementer に修正を依頼する
  - 確認完了後、Notebook を `notebooks/tests/` に保存して Leader に報告する

---

## 開発ワークフロー

```
Leader
  │
  └─(1) タスクを「1ファイル1機能群」単位に分解して指示
        │
        ▼
    Implementer ──(2) src/ にコードを実装──► Reviewer
         ▲                                      │
         └────────(3) 指摘を反映 ◄──────────────┘
                        ↕（必要に応じて繰り返し）
         ◄──(4) LGTM ── Reviewer が docs/ を作成・更新
  │
  ▼
Tester
  ├─(5) notebooks/tests/ に確認 Notebook を作成・実行
  ├─(6a) 全セル通過 → Leader に報告して完了
  └─(6b) 失敗 → Implementer に修正依頼 → (2) に戻る
```

---

## 開発環境・実行規則

### Python バージョン

```toml
# pyproject.toml
[project]
requires-python = ">=3.12"
```

Python 3.12 系を使用する（3.12.x の最新安定版）。

### パッケージ管理（uv を使用）

**pip は使用禁止**。すべてのインストール・実行は `uv` を通じて行う。

```bash
# 環境セットアップ
uv sync

# パッケージ追加
uv add <package>

# 開発用パッケージ追加
uv add --dev <package>

# スクリプト実行
uv run python src/analysis/lmm_exp1.py

# Notebook の全セル実行（CI 的な確認に使用）
uv run jupyter nbconvert --to notebook --execute notebooks/tests/check_sdt.ipynb
```

### 主要依存パッケージ

```toml
[project]
dependencies = [
    "numpy>=1.26",
    "pandas>=2.1",
    "scipy>=1.12",
    "statsmodels>=0.14",   # LMM (MixedLM)
    "metadpy>=0.0.5",      # HMeta-d (M-ratio 算出)
    "matplotlib>=3.8",
    "seaborn>=0.13",
    "pingouin>=0.5",       # 効果量・検出力補助
]

[project.optional-dependencies]
dev = [
    "ruff>=0.4",           # Linter / Formatter
    "mypy>=1.9",
    "jupyterlab>=4.0",     # Jupyter Lab（探索的分析・動作確認）
    "ipykernel>=6.0",      # uv 仮想環境を Jupyter カーネルとして登録
]
```

---

## 指標算出の仕様サマリ

### 実験1

| 指標 | 定義 | 実装モジュール |
|------|------|---------------|
| α（バイアス） | Psi 法事後分布の中央値（心拍の過大/過小評価） | `src/metrics/psi.py` |
| β（精度の逆数） | Psi 法事後分布の中央値（応答不確かさ） | `src/metrics/psi.py` |
| M-ratio | `meta-d' / d'`（HMeta-d: Fleming, 2017） | `src/metrics/hmeta_d.py` |

### 実験2

| 指標 | 定義 | 実装モジュール |
|------|------|---------------|
| d' | SDT 弁別感度（心拍同期＝Signal, 呼吸同期＝Noise） | `src/metrics/sdt.py` |
| Switch cost | `d'_Switch − d'_Block` | `src/metrics/exp2_metrics.py` |
| Δd' | `d'_Dual − d'_Block` | `src/metrics/exp2_metrics.py` |
| M-ratio | 各条件で算出（HMeta-d） | `src/metrics/hmeta_d.py` |

### LMM 共通仕様

- ライブラリ：`statsmodels.formula.api.mixedlm`
- ランダム効果：参加者（`re_formula="~1"`）
- 固定効果：群 × 条件（または提示形式）＋ JART スコア（共変量）
- 仮説検定：尤度比検定（`reml=False`）＋ Satterthwaite 近似自由度

---

## Jupyter Notebook の利用規則

- Notebook は `notebooks/` 配下にのみ配置する
- Notebook はあくまで**探索・可視化・結果確認用**とし、本番ロジックは必ず `src/` のモジュールに切り出すこと
- `src/` のモジュールを `import` して使う形式を基本とし、Notebook にビジネスロジックを直書きしない
- uv 仮想環境を Jupyter カーネルとして登録してから使うこと（下記参照）
- Notebook はセルを上から順に実行して再現可能な状態を保つこと（`Kernel > Restart & Run All` で通ること）

### Jupyter の起動手順

```bash
# 仮想環境を Jupyter カーネルとして登録（初回のみ）
uv run python -m ipykernel install --user --name asd_interoception --display-name "ASD Interoception"

# Jupyter Lab を起動
uv run jupyter lab
```

---

- **フォーマッタ**：`ruff format`
- **リンター**：`ruff check`
- **型チェック**：`mypy src/`
- コミット前に `uv run ruff check src/ tests/` と `uv run mypy src/` を通過させること
- マジックナンバーは定数として `src/utils/constants.py` に集約する
- データファイルのパスはコード内にハードコードせず、設定ファイルか引数で渡す

---

## 注意事項

- `data/raw/` は**読み取り専用**。前処理済データは `data/processed/` に出力すること
- 乱数を使う処理（シミュレーション等）には必ず `random_state` / `seed` を固定すること
- HMeta-d（`metadpy`）はサンプル数が少ない場合（N < 20試行/条件）に推定が不安定になる。`hmeta_d.py` 内で試行数チェックを行い、不足時は警告を出すこと
- d' の算出でヒット率 0 またはフォールスアラーム率 1（または逆）が生じた場合は Hautus (1995) の補正（0.5/(n+1)）を適用すること

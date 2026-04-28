# 実験1 指標仕様書

## 対象モジュール

- `src/metrics/psi.py` — α（バイアス）・β（精度の逆数）の算出（Psi 法事後分布から）
- `src/metrics/hmeta_d.py` — M-ratio（メタ認知効率）の算出（HMeta-d 法）

---

## 1. Psi 法によるパラメータ推定

### 1.1 Psi 法とは

**Psi 法**（Kontsevich & Tyler, 1999）は、心理測定実験において刺激強度を効率よく選択しながら、心理測定関数のパラメータを推定するベイズ的適応アルゴリズムです。

実験1（心拍弁別課題 HRD）では、Cardioception パッケージが Psi 法を用いて試行ごとに刺激を選択し、全試行を通じて心理測定関数の2つのパラメータ **α** と **β** の**2次元事後分布**を更新します。本モジュールは、その事後分布から α と β の点推定値を算出します。

### 1.2 パラメータの定義と解釈

#### α（アルファ）— バイアス（主観的閾値）

心拍数の**主観的評価のずれ（バイアス）**を表すパラメータです。心理測定関数の閾値に相当します。

| α の値 | 意味 |
|--------|------|
| α > 0（正） | 参加者が実際の心拍数よりも多く感じている（**過大評価**） |
| α = 0 | バイアスなし。主観的心拍数と客観的心拍数が一致している |
| α < 0（負） | 参加者が実際の心拍数よりも少なく感じている（**過小評価**） |

直感的には「自分の心臓が速く打っていると感じやすいかどうか」を反映する値です。

#### β（ベータ）— 精度の逆数（心理測定関数の傾きの逆数）

心拍弁別の**不確かさ（曖昧さ）**を表すパラメータです。心理測定関数のスロープの逆数に相当します。

| β の値 | 意味 |
|--------|------|
| β が小さい | 急峻な心理測定関数。弁別が得意（精度が高い） |
| β が大きい | 緩やかな心理測定関数。弁別が苦手（精度が低い） |

β は常に正の値をとります。

### 1.3 なぜ中央値を用いるのか

事後分布の代表値として、最頻値（MAP 推定値）・平均値・中央値の3つが候補として考えられます。

| 代表値 | 特徴 | 採用しない理由 |
|--------|------|--------------|
| 最頻値（MAP 推定値） | 最も確率が高い点 | 離散グリッドの解像度に依存し、グリッドが粗いと不連続な跳びが生じやすい |
| 平均値（期待値） | 分布の重心 | 裾が重い（歪んだ）分布では真のパラメータから大きく外れることがある |
| 中央値 | CDF が 0.5 を超える最初の点 | 外れ値・歪みに頑健で、離散グリッド上でも安定した推定値を与える |

本プロジェクトでは**中央値**を採用します。

### 1.4 算出手順の概要

2次元事後分布 $p(\alpha, \beta)$ から α と β の中央値を求める手順を以下に示します。

**ステップ1：周辺分布の算出**

2次元事後分布から、もう一方のパラメータを「和算で消去」することで1次元の周辺分布を得ます。

$$p(\alpha) = \sum_{\beta} p(\alpha, \beta), \qquad p(\beta) = \sum_{\alpha} p(\alpha, \beta)$$

行列で言えば、α の周辺分布は各行の合計（行方向の和）、β の周辺分布は各列の合計（列方向の和）に対応します。

**ステップ2：正規化**

数値誤差の影響で合計が厳密に 1.0 にならない場合があるため、周辺分布を合計で割って再正規化します。

**ステップ3：CDF の構築と中央値の特定**

周辺分布の累積和（累積分布関数、CDF）を計算します。

$$\text{CDF}(\alpha_i) = \sum_{j \leq i} p(\alpha_j)$$

CDF が 0.5 以上になる最初のグリッド点 $\alpha_i$ を中央値とします。

$$\hat{\alpha} = \alpha_i \quad \text{s.t.} \quad \text{CDF}(\alpha_i) \geq 0.5, \quad \text{CDF}(\alpha_{i-1}) < 0.5$$

β についても同様に算出します。

---

## 2. 関数リファレンス（`src/metrics/psi.py`）

### 2.1 `compute_psi_median` — 2D 配列から α・β の中央値を算出

Psi 法が出力した2次元事後分布を NumPy 配列として直接受け取り、α と β の周辺中央値を返します。

```python
from src.metrics.psi import compute_psi_median

alpha_median, beta_median = compute_psi_median(
    posterior=posterior_array,   # shape: (n_alpha, n_beta) の2次元配列
    alpha_grid=alpha_grid,       # α のグリッド値、shape: (n_alpha,)
    beta_grid=beta_grid,         # β のグリッド値、shape: (n_beta,)
)
```

#### 引数

| 引数名 | 型 | 説明 |
|--------|----|------|
| `posterior` | `NDArray[np.float64]` | Psi 法の2次元事後分布。shape は `(n_alpha, n_beta)`。各要素は非負で、全要素の合計が 1.0 に近い（正規化済み）こと |
| `alpha_grid` | `NDArray[np.float64]` | α の候補値グリッド。shape は `(n_alpha,)` |
| `beta_grid` | `NDArray[np.float64]` | β の候補値グリッド。shape は `(n_beta,)` |

#### 戻り値

`(alpha_median, beta_median)` のタプル（ともに `float`）。

| 要素 | 型 | 説明 |
|------|----|------|
| `alpha_median` | float | α の周辺中央値。正なら過大評価、負なら過小評価を示す |
| `beta_median` | float | β の周辺中央値。大きいほど弁別精度が低い |

#### Raises

| 例外 | 条件 |
|------|------|
| `ValueError` | `posterior` の shape が `(len(alpha_grid), len(beta_grid))` と一致しない |
| `ValueError` | `posterior` に負の値が含まれる |
| `ValueError` | `posterior` がすべてゼロである（正規化不能） |

#### 使用例

```python
import numpy as np
from src.metrics.psi import compute_psi_median

alpha_grid = np.linspace(-20, 20, 41)   # 例：-20 〜 20 bpm、1 刻み
beta_grid = np.linspace(0.5, 10, 20)    # 例：0.5 〜 10

# posterior は Cardioception が出力した2次元配列（shape: (41, 20)）
alpha_median, beta_median = compute_psi_median(posterior, alpha_grid, beta_grid)
print(f"α（バイアス）: {alpha_median:.2f} bpm")
print(f"β（精度の逆数）: {beta_median:.2f}")
```

---

### 2.2 `compute_psi_median_from_dataframe` — DataFrame 形式から α・β の中央値を算出

Cardioception が出力する long-format の DataFrame（各行が α・β の組み合わせごとの事後確率を表す形式）から直接 α・β の中央値を算出します。内部で `pivot_table` を使って2次元配列に変換した後、`compute_psi_median` を呼び出します。

```python
from src.metrics.psi import compute_psi_median_from_dataframe

alpha_median, beta_median = compute_psi_median_from_dataframe(
    df=posterior_df,             # long-format の DataFrame
    posterior_col="posterior",   # 事後確率の列名（デフォルト）
    alpha_col="alpha",           # α の列名（デフォルト）
    beta_col="beta",             # β の列名（デフォルト）
)
```

#### 引数

| 引数名 | 型 | 説明 |
|--------|----|------|
| `df` | `pd.DataFrame` | α・β の組み合わせごとの事後確率を格納した DataFrame。`alpha_col`、`beta_col`、`posterior_col` の3列を含む必要がある |
| `posterior_col` | str | 事後確率の列名。デフォルト `"posterior"` |
| `alpha_col` | str | α の列名。デフォルト `"alpha"` |
| `beta_col` | str | β の列名。デフォルト `"beta"` |

#### 戻り値

`(alpha_median, beta_median)` のタプル（ともに `float`）。詳細は `compute_psi_median` の戻り値を参照。

#### Raises

| 例外 | 条件 |
|------|------|
| `KeyError` | 指定した列名が DataFrame に存在しない |
| `ValueError` | pivot 後の2次元配列に NaN が含まれる（グリッドが不完全で一部の α・β の組み合わせが欠損しているとき） |
| `ValueError` | `compute_psi_median` が発生させる例外（そのまま伝播） |

#### 注意：重複する (α, β) の組み合わせがある場合

同一の (α, β) の組み合わせが複数行存在する場合、`pivot_table` のデフォルト動作により**平均値**が使用されます。これが意図した挙動であるかどうかを事前に確認してください。

---

## 3. HMeta-d 法とは

### 3.1 なぜメタ認知を測るのか

実験1では、参加者は「今感じた心拍数は多かったか少なかったか」を判断したうえで、その判断への**確信度（どれくらい自信があるか）**を評定します。確信度の情報を使うことで、1次的な知覚（「心拍を感じられるか」）とは別に、「自分の判断がどれだけ正確かを自覚できているか」というメタ認知の能力を推定できます。

これを定量化するのが **HMeta-d 法**（Fleming, 2017）です。

### 3.2 meta-d' とは

SDT（Signal Detection Theory）における弁別感度 d' は、1次的な知覚感度を表します。これに対して **meta-d'（メタ・ディープライム）** は、「確信度評定が d' と同等の弁別性能を発揮するには、どれだけの感度が必要か」を逆算した値です。

直感的には：

- meta-d' が d' に近い → 確信度が実際の知覚精度をよく反映している（メタ認知が正確）
- meta-d' が d' より小さい → 確信度の変動が実際の正誤と対応していない（メタ認知が不正確）

### 3.3 推定方法：MLE（最尤推定）

本プロジェクトでは `metadpy`（Python 実装）の `metadpy.mle.metad` を用いて MLE（最尤推定）により meta-d' を推定します。これは Maniscalco & Lau (2012) が提案した枠組みを実装したものです。

HMeta-d という名称は Fleming (2017) が提案した**階層ベイズ推定**を指しますが、本プロジェクトでは計算コストと実装の安定性を優先し、MLE を採用しています。

---

## 4. M-ratio（メタ認知効率）

### 4.1 定義と計算式

$$M\text{-ratio} = \frac{\text{meta-}d'}{d'}$$

ここで：

- $d'$：SDT の弁別感度（Hautus 補正適用、`compute_dprime` で算出）
- $\text{meta-}d'$：確信度評定から MLE で推定されるメタ認知感度

### 4.2 値の解釈

| M-ratio の値 | 意味 |
|-------------|------|
| 1.0 | 理想的なメタ認知。確信度が知覚精度を完全に反映している |
| 1.0 より大きい | 確信度が知覚精度を「過大」に反映している（稀なケース） |
| 0.5〜1.0 | 知覚精度よりもメタ認知効率がやや低い |
| 0.5 未満 | メタ認知効率が著しく低い（確信度と実際の正誤が乖離している） |
| 0 またはマイナス | 理論的に異常な値。試行数不足や推定失敗の可能性 |

M-ratio は群（ASD vs TD）× 条件（内受容 vs 外受容）の交互作用を LMM で検定する際の主要指標の一つです。

### 4.3 なぜ「比率」を使うのか

meta-d' の絶対値は d' に依存します（感度が高い参加者ほど meta-d' も大きくなりやすい）。M-ratio = meta-d' / d' とすることで d' の影響を除去し、純粋なメタ認知効率を反映する指標が得られます。

---

## 5. 試行数が少ない場合の推定不安定性

### 5.1 なぜ 20 試行を閾値とするのか

MLE による meta-d' 推定は、確信度カテゴリごとの応答度数（カウント）に基づきます。試行数が少ない（特に 1 確信度カテゴリあたりのカウントが少ない）と、以下の問題が生じます：

1. **ゼロカウント問題**：特定の確信度カテゴリで応答が 0 件になると、尤度関数の計算で対数の引数がゼロになり推定が破綻します（`padding=True` で部分的に緩和）
2. **推定値の分散拡大**：サンプル数が少ないと最尤推定量の分散が大きくなり、M-ratio が極端な値（0 や 2 以上）をとりやすくなります
3. **収束失敗**：最適化アルゴリズムが局所解に収束したり、収束判定を満たさない場合があります

20 試行という閾値は、確信度が 4 段階 × 2 カテゴリ（Signal/Noise）= 8 セルに対して、1 セル平均 2.5 件以上を確保するための最低限の基準です。研究デザインとして 1 条件あたり 40 試行以上を確保することが推奨されます。

### 5.2 試行数不足時の挙動

`compute_mratio` / `compute_mratio_from_counts` は、試行数が `min_trials`（デフォルト 20）を下回る場合、`UserWarning` を発して `None` を返します。解析時に `None` が返った参加者・条件については、データ品質を確認してください。

```python
import warnings
# min_trials に満たない場合の例
result = compute_mratio(stimuli, responses, confidence, min_trials=20)
# UserWarning: 試行数が不足しています（15 < 20）。...
# result is None
```

---

## 6. 関数リファレンス（`src/metrics/hmeta_d.py`）

### 6.1 `compute_mratio` — 試行ごとのデータから M-ratio を算出

試行ごとに刺激・応答・確信度が記録されているデータ（実験1の主形式）に使用します。

```python
from src.metrics.hmeta_d import compute_mratio

result = compute_mratio(
    stimuli=stimuli_array,      # 刺激ラベル（1=Signal, 0=Noise）の配列
    responses=response_array,   # 応答（1=Signal と判断, 0=Noise と判断）の配列
    confidence=conf_array,      # 確信度評定（1〜nRatings の整数）の配列
    nRatings=4,                 # 確信度の段階数（デフォルト 4）
    min_trials=20,              # 最小試行数（デフォルト 20）
)
# 返り値: float（M-ratio の値）または None
```

#### 引数

| 引数名 | 型 | 説明 |
|--------|----|------|
| `stimuli` | `NDArray[np.int_]` | 刺激ラベルの 1 次元配列。`1` = Signal（心拍同期刺激）、`0` = Noise（音系列） |
| `responses` | `NDArray[np.int_]` | 参加者の応答の 1 次元配列。`1` = 「Signal と判断」、`0` = 「Noise と判断」 |
| `confidence` | `NDArray[np.int_]` | 確信度評定の 1 次元配列。`1`〜`nRatings` の整数値 |
| `nRatings` | int | 確信度の段階数。デフォルト `4` |
| `min_trials` | int | 最小試行数。この値未満の試行数では `UserWarning` を発して `None` を返す。デフォルト `20` |

#### 戻り値

| 型 | 説明 |
|----|------|
| float | M-ratio の値 |
| None | 以下のいずれかの場合：試行数不足 / d' が 0 または NaN / MLE 推定エラー |

#### Raises

| 例外 | 条件 |
|------|------|
| `ValueError` | `stimuli`・`responses`・`confidence` の shape が不一致 |
| `ValueError` | `stimuli` に `{0, 1}` 以外の値が含まれる |
| `ValueError` | `responses` に `{0, 1}` 以外の値が含まれる |
| `ValueError` | `confidence` に `1`〜`nRatings` の範囲外の値が含まれる |

#### 内部処理の流れ

1. 試行数チェック（`len(stimuli) < min_trials` → `None`）
2. 入力配列の型変換と検証
3. Hit / Miss / FA / CR を集計して `compute_dprime`（Hautus 補正）で d' を算出
4. d' が 0 または NaN の場合 → `None`
5. `stimuli`、`accuracy`（`stimuli == responses`）、`confidence` を DataFrame に整形して `metadpy.mle.metad` を呼び出す
6. meta-d' を取得して `M-ratio = meta-d' / d'` を返す

---

### 6.2 `compute_mratio_from_counts` — カウント集計済みデータから M-ratio を算出

Psi 法のように、試行ごとのデータではなくカテゴリごとのカウントとして集計済みのデータに使用します。`metadpy` が標準的に受け付ける `nR_S1` / `nR_S2` 形式を直接渡します。

```python
from src.metrics.hmeta_d import compute_mratio_from_counts

result = compute_mratio_from_counts(
    nR_S1=[52, 32, 35, 13, 11, 5, 4, 2],  # Noise 試行の確信度別カウント
    nR_S2=[2, 5, 11, 13, 35, 32, 52, 52], # Signal 試行の確信度別カウント
    min_trials=20,
)
# 返り値: float（M-ratio の値）または None
```

#### `nR_S1` / `nR_S2` 形式の説明

`nR_S1`（Noise 試行）と `nR_S2`（Signal 試行）は各確信度カテゴリの応答数を格納したリストです。長さは `2 * nRatings` であり、順序は次のとおりです（`nRatings=4` の例）：

```
nR_S1 = [
    Noise試行でNoise応答（確信度4）,  # 最も確信してNoiseと答えた回数
    Noise試行でNoise応答（確信度3）,
    Noise試行でNoise応答（確信度2）,
    Noise試行でNoise応答（確信度1）,  # 最も不確かにNoiseと答えた回数
    Noise試行でSignal応答（確信度1）, # 最も不確かにSignalと答えた回数（誤答）
    Noise試行でSignal応答（確信度2）,
    Noise試行でSignal応答（確信度3）,
    Noise試行でSignal応答（確信度4）,  # 最も確信してSignalと答えた回数（誤答）
]
```

`nR_S2` は Signal 試行において同様の順序でカウントしたリストです。

`nRatings` は `len(nR_S1) // 2` から自動導出されます（引数として明示的に指定する必要はありません）。

#### 引数

| 引数名 | 型 | 説明 |
|--------|----|------|
| `nR_S1` | `list[int]` | Noise（S1）試行における確信度カテゴリ別応答数。長さ `2 * nRatings` |
| `nR_S2` | `list[int]` | Signal（S2）試行における確信度カテゴリ別応答数。長さ `2 * nRatings` |
| `min_trials` | int | 最小試行数（`sum(nR_S1) + sum(nR_S2)`）。デフォルト `20` |

#### 戻り値

| 型 | 説明 |
|----|------|
| float | M-ratio の値 |
| None | 以下のいずれかの場合：総試行数不足 / d' が 0 / MLE 推定エラー |

> **注意**：この関数では M-ratio の分母として `metadpy` が推定した d'（`fit["dprime"]`）を使用します。`compute_dprime` の返り値とは padding の扱いが異なる場合があります。

#### Raises

| 例外 | 条件 |
|------|------|
| `ValueError` | `nR_S1` と `nR_S2` の長さが一致しない |
| `ValueError` | `nR_S1` の長さが偶数でない |

---

## 7. 実験1 での使い方

### 7.1 α・β の算出例（Cardioception DataFrame 形式）

```python
import pandas as pd
from src.metrics.psi import compute_psi_median_from_dataframe

# Cardioception が出力した long-format DataFrame（1参加者・1条件分）
# 列: "alpha", "beta", "posterior"
alpha_med, beta_med = compute_psi_median_from_dataframe(posterior_df)

print(f"α（バイアス）: {alpha_med:.2f}")  # 正 = 過大評価、負 = 過小評価
print(f"β（精度の逆数）: {beta_med:.2f}")
```

### 7.2 データ構造

実験1では、参加者ごと・条件ごとに以下の配列が得られます：

| 変数名 | 説明 | 値の範囲 |
|--------|------|----------|
| `stimuli` | 各試行の刺激種別 | `1`（心拍系列）/ `0`（音系列） |
| `responses` | 参加者の応答 | `1`（「心拍」と判断）/ `0`（「音」と判断） |
| `confidence` | 確信度評定 | `1`〜`4`（4 段階） |

### 7.3 条件別 M-ratio の算出例

```python
import numpy as np
from src.metrics.hmeta_d import compute_mratio

# 内受容条件（心拍 vs 音系列）の M-ratio を算出
mratio_intero = compute_mratio(
    stimuli=stimuli_intero,       # shape: (n_trials,)
    responses=responses_intero,
    confidence=confidence_intero,
    nRatings=4,
    min_trials=20,
)

# 外受容条件（音系列 vs 音系列）の M-ratio を算出
mratio_extero = compute_mratio(
    stimuli=stimuli_extero,
    responses=responses_extero,
    confidence=confidence_extero,
    nRatings=4,
    min_trials=20,
)

print(f"内受容 M-ratio: {mratio_intero:.3f}")
print(f"外受容 M-ratio: {mratio_extero:.3f}")
```

### 7.4 None が返った場合の対処

```python
if mratio_intero is None:
    print("警告: 内受容条件の M-ratio を算出できませんでした。"
          "試行数またはデータ品質を確認してください。")
```

### 7.5 LMM での使用

算出した α・β・M-ratio は参加者ごと・条件ごとのデータフレームにまとめ、`lmm_exp1.py` の LMM（群 × 条件 + JART スコア）に渡します。`None` の行は LMM 実行前に除外してください。

```python
import pandas as pd

df = pd.DataFrame({
    "subject_id": [...],
    "group": [...],           # "ASD" または "TD"
    "condition": [...],       # "intero" または "extero"
    "alpha": [...],           # α（バイアス）
    "beta": [...],            # β（精度の逆数）
    "mratio": [...],          # None は除外済みであること
    "jart_score": [...],
})
df = df.dropna(subset=["mratio"])
```

---

## 8. None・NaN が返る条件のまとめ

| 関数 | 条件 | 返り値 |
|------|------|--------|
| `compute_psi_median` | shape 不一致 | `ValueError` |
| `compute_psi_median` | 負の値が含まれる | `ValueError` |
| `compute_psi_median` | すべてゼロ | `ValueError` |
| `compute_psi_median_from_dataframe` | pivot 後に NaN | `ValueError` |
| `compute_mratio` | 試行数 < `min_trials` | `None`（+ `UserWarning`） |
| `compute_mratio` | d' が 0 または NaN | `None` |
| `compute_mratio` | MLE 推定エラー | `None`（+ `UserWarning`） |
| `compute_mratio_from_counts` | 総試行数 < `min_trials` | `None`（+ `UserWarning`） |
| `compute_mratio_from_counts` | d' が 0 | `None` |
| `compute_mratio_from_counts` | MLE 推定エラー | `None`（+ `UserWarning`） |

---

## 9. 参照文献

- Kontsevich, L. L., & Tyler, C. W. (1999). Bayesian adaptive estimation of psychometric slope and threshold. *Vision Research*, 39(16), 2729–2737. https://doi.org/10.1016/S0042-6989(98)00285-2
- Fleming, S. M. (2017). HMeta-d: hierarchical Bayesian estimation of metacognitive efficiency from confidence ratings. *Neuroscience of Consciousness*, 2017(1), nix007. https://doi.org/10.1093/nc/nix007
- Maniscalco, B., & Lau, H. (2012). A signal detection theoretic approach for estimating metacognitive sensitivity from confidence ratings. *Consciousness and Cognition*, 21(1), 422–430. https://doi.org/10.1016/j.concog.2011.09.021
- Hautus, M. J. (1995). Corrections for extreme proportions and their effect on estimated values of d'. *Behavior Research Methods, Instruments, & Computers*, 27(1), 46–51.
- Green, D. M., & Swets, J. A. (1966). *Signal detection theory and psychophysics*. Wiley.

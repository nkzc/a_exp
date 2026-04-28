# 実験1 指標仕様書

## 対象モジュール

- `src/metrics/psi.py` — α（バイアス）・β（精度の逆数）の算出（Psi 法事後分布から）
- `src/metrics/hmeta_d.py` — M-ratio（メタ認知効率）の算出（HMeta-d 法）

---

## 1. HMeta-d 法とは

### 1.1 なぜメタ認知を測るのか

実験1では、参加者は「今感じた心拍数は多かったか少なかったか」を判断したうえで、その判断への**確信度（どれくらい自信があるか）**を評定します。確信度の情報を使うことで、1次的な知覚（「心拍を感じられるか」）とは別に、「自分の判断がどれだけ正確かを自覚できているか」というメタ認知の能力を推定できます。

これを定量化するのが **HMeta-d 法**（Fleming, 2017）です。

### 1.2 meta-d' とは

SDT（Signal Detection Theory）における弁別感度 d' は、1次的な知覚感度を表します。これに対して **meta-d'（メタ・ディープライム）** は、「確信度評定が d' と同等の弁別性能を発揮するには、どれだけの感度が必要か」を逆算した値です。

直感的には：

- meta-d' が d' に近い → 確信度が実際の知覚精度をよく反映している（メタ認知が正確）
- meta-d' が d' より小さい → 確信度の変動が実際の正誤と対応していない（メタ認知が不正確）

### 1.3 推定方法：MLE（最尤推定）

本プロジェクトでは `metadpy`（Python 実装）の `metadpy.mle.metad` を用いて MLE（最尤推定）により meta-d' を推定します。これは Maniscalco & Lau (2012) が提案した枠組みを実装したものです。

HMeta-d という名称は Fleming (2017) が提案した**階層ベイズ推定**を指しますが、本プロジェクトでは計算コストと実装の安定性を優先し、MLE を採用しています。

---

## 2. M-ratio（メタ認知効率）

### 2.1 定義と計算式

$$M\text{-ratio} = \frac{\text{meta-}d'}{d'}$$

ここで：

- $d'$：SDT の弁別感度（Hautus 補正適用、`compute_dprime` で算出）
- $\text{meta-}d'$：確信度評定から MLE で推定されるメタ認知感度

### 2.2 値の解釈

| M-ratio の値 | 意味 |
|-------------|------|
| 1.0 | 理想的なメタ認知。確信度が知覚精度を完全に反映している |
| 1.0 より大きい | 確信度が知覚精度を「過大」に反映している（稀なケース） |
| 0.5〜1.0 | 知覚精度よりもメタ認知効率がやや低い |
| 0.5 未満 | メタ認知効率が著しく低い（確信度と実際の正誤が乖離している） |
| 0 またはマイナス | 理論的に異常な値。試行数不足や推定失敗の可能性 |

M-ratio は群（ASD vs TD）× 条件（内受容 vs 外受容）の交互作用を LMM で検定する際の主要指標の一つです。

### 2.3 なぜ「比率」を使うのか

meta-d' の絶対値は d' に依存します（感度が高い参加者ほど meta-d' も大きくなりやすい）。M-ratio = meta-d' / d' とすることで d' の影響を除去し、純粋なメタ認知効率を反映する指標が得られます。

---

## 3. 試行数が少ない場合の推定不安定性

### 3.1 なぜ 20 試行を閾値とするのか

MLE による meta-d' 推定は、確信度カテゴリごとの応答度数（カウント）に基づきます。試行数が少ない（特に 1 確信度カテゴリあたりのカウントが少ない）と、以下の問題が生じます：

1. **ゼロカウント問題**：特定の確信度カテゴリで応答が 0 件になると、尤度関数の計算で対数の引数がゼロになり推定が破綻します（`padding=True` で部分的に緩和）
2. **推定値の分散拡大**：サンプル数が少ないと最尤推定量の分散が大きくなり、M-ratio が極端な値（0 や 2 以上）をとりやすくなります
3. **収束失敗**：最適化アルゴリズムが局所解に収束したり、収束判定を満たさない場合があります

20 試行という閾値は、確信度が 4 段階 × 2 カテゴリ（Signal/Noise）= 8 セルに対して、1 セル平均 2.5 件以上を確保するための最低限の基準です。研究デザインとして 1 条件あたり 40 試行以上を確保することが推奨されます。

### 3.2 試行数不足時の挙動

`compute_mratio` / `compute_mratio_from_counts` は、試行数が `min_trials`（デフォルト 20）を下回る場合、`UserWarning` を発して `None` を返します。解析時に `None` が返った参加者・条件については、データ品質を確認してください。

```python
import warnings
# min_trials に満たない場合の例
result = compute_mratio(stimuli, responses, confidence, min_trials=20)
# UserWarning: 試行数が不足しています（15 < 20）。...
# result is None
```

---

## 4. 関数リファレンス

### 4.1 `compute_mratio` — 試行ごとのデータから M-ratio を算出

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

### 4.2 `compute_mratio_from_counts` — カウント集計済みデータから M-ratio を算出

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

## 5. 実験1 での使い方

### 5.1 データ構造

実験1では、参加者ごと・条件ごとに以下の配列が得られます：

| 変数名 | 説明 | 値の範囲 |
|--------|------|----------|
| `stimuli` | 各試行の刺激種別 | `1`（心拍系列）/ `0`（音系列） |
| `responses` | 参加者の応答 | `1`（「心拍」と判断）/ `0`（「音」と判断） |
| `confidence` | 確信度評定 | `1`〜`4`（4 段階） |

### 5.2 条件別 M-ratio の算出例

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

### 5.3 None が返った場合の対処

```python
if mratio_intero is None:
    print("警告: 内受容条件の M-ratio を算出できませんでした。"
          "試行数またはデータ品質を確認してください。")
```

### 5.4 LMM での使用

算出した M-ratio は参加者ごと・条件ごとのデータフレームにまとめ、`lmm_exp1.py` の LMM（群 × 条件 + JART スコア）に渡します。`None` の行は LMM 実行前に除外してください。

```python
import pandas as pd

df = pd.DataFrame({
    "subject_id": [...],
    "group": [...],           # "ASD" または "TD"
    "condition": [...],       # "intero" または "extero"
    "mratio": [...],          # None は除外済みであること
    "jart_score": [...],
})
df = df.dropna(subset=["mratio"])
```

---

## 6. None・NaN が返る条件のまとめ

| 関数 | 条件 | 返り値 |
|------|------|--------|
| `compute_mratio` | 試行数 < `min_trials` | `None`（+ `UserWarning`） |
| `compute_mratio` | d' が 0 または NaN | `None` |
| `compute_mratio` | MLE 推定エラー | `None`（+ `UserWarning`） |
| `compute_mratio_from_counts` | 総試行数 < `min_trials` | `None`（+ `UserWarning`） |
| `compute_mratio_from_counts` | d' が 0 | `None` |
| `compute_mratio_from_counts` | MLE 推定エラー | `None`（+ `UserWarning`） |

---

## 7. 参照文献

- Fleming, S. M. (2017). HMeta-d: hierarchical Bayesian estimation of metacognitive efficiency from confidence ratings. *Neuroscience of Consciousness*, 2017(1), nix007. https://doi.org/10.1093/nc/nix007
- Maniscalco, B., & Lau, H. (2012). A signal detection theoretic approach for estimating metacognitive sensitivity from confidence ratings. *Consciousness and Cognition*, 21(1), 422–430. https://doi.org/10.1016/j.concog.2011.09.021
- Hautus, M. J. (1995). Corrections for extreme proportions and their effect on estimated values of d'. *Behavior Research Methods, Instruments, & Computers*, 27(1), 46–51.
- Green, D. M., & Swets, J. A. (1966). *Signal detection theory and psychophysics*. Wiley.

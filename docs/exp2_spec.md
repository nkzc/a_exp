# 実験2 指標仕様書

## 対象モジュール

- `src/metrics/sdt.py` — d'（弁別感度）および c（判断基準）の算出
- `src/metrics/exp2_metrics.py` — Switch cost・Δd' の算出（別仕様書にて随時追記）

---

## 1. Signal Detection Theory（SDT）の基礎概念

### 1.1 なぜ SDT を使うのか

実験2では、参加者に「今感じているのは心拍か呼吸か」を判断させます。このとき、単純な「正解率」だけでは、参加者の**感覚の鋭さ（感度）**と**判断の偏り（バイアス）**を区別できません。たとえば、心拍を感じにくい参加者が「何でも心拍と答える」戦略をとれば、正解率は高くなりますが、感度が高いわけではありません。

SDT（Signal Detection Theory：信号検出理論）は、この2つを独立した指標として分離します。

- **d'（ディープライム）**：感度の指標。値が大きいほど Signal と Noise を正確に区別できている
- **c（シー）**：判断基準の指標。値がゼロなら中立、プラスなら「Noise と答えやすい（保守的）」、マイナスなら「Signal と答えやすい（自由的）」

### 1.2 本研究における Signal と Noise の定義

| 用語 | 本研究での意味 |
|------|---------------|
| Signal 試行 | 心拍同期刺激が提示された試行 |
| Noise 試行 | 呼吸同期刺激が提示された試行 |
| ヒット（Hit） | Signal 試行で「心拍」と正しく答えた |
| ミス（Miss） | Signal 試行で「呼吸」と誤って答えた |
| フォールスアラーム（FA） | Noise 試行で「心拍」と誤って答えた |
| 正棄却（CR）| Noise 試行で「呼吸」と正しく答えた |

---

## 2. ヒット率・フォールスアラーム率の計算

### 2.1 基本的な定義

$$H = \frac{n_{\text{hits}}}{n_{\text{hits}} + n_{\text{misses}}}$$

$$F = \frac{n_{\text{fas}}}{n_{\text{fas}} + n_{\text{crs}}}$$

ここで：
- $H$：ヒット率（Signal 試行のうち、正しく「心拍」と答えた割合）
- $F$：フォールスアラーム率（Noise 試行のうち、誤って「心拍」と答えた割合）

### 2.2 Hautus (1995) 補正

$H = 0$、$H = 1$、$F = 0$、$F = 1$ になると、後述の z 変換（$\Phi^{-1}$）が $-\infty$ または $+\infty$ になり、d' を計算できません。これを「極端な比率問題（extreme proportions problem）」と呼びます。

特に試行数が少ない場合（例：10試行中で全問正解など）に頻繁に発生します。

Hautus (1995) はこの問題に対する補正として、分子に 0.5、分母に 1 を加算する方法を提案しました。

$$H_{\text{corrected}} = \frac{n_{\text{hits}} + 0.5}{n_{\text{hits}} + n_{\text{misses}} + 1}$$

$$F_{\text{corrected}} = \frac{n_{\text{fas}} + 0.5}{n_{\text{fas}} + n_{\text{crs}} + 1}$$

この補正により、H および F は常に $(0, 1)$ の開区間内に収まり、z 変換が有限の値をとります。本研究ではデフォルトでこの補正を適用します。

> **参照文献**：Hautus, M. J. (1995). Corrections for extreme proportions and their effect on estimated values of d'. *Behavior Research Methods, Instruments, & Computers*, 27(1), 46–51.

---

## 3. 弁別感度 d'（ディープライム）

### 3.1 計算式

$$d' = \Phi^{-1}(H) - \Phi^{-1}(F)$$

ここで $\Phi^{-1}$ は標準正規分布の逆累積分布関数（z 変換）です。

**直感的な理解**：

- $d' = 0$：Signal と Noise をまったく区別できていない（チャンス水準）
- $d' > 0$：Signal を Noise より正確に検出できている
- $d'$ が大きいほど、感度が高い（内受容感覚が鋭い）

### 3.2 対応する Python 関数

```python
from src.metrics.sdt import compute_dprime

dprime = compute_dprime(
    n_hits=8,    # ヒット数
    n_misses=2,  # ミス数
    n_fas=2,     # フォールスアラーム数
    n_crs=8,     # 正棄却数
    correction="hautus",  # 補正方法（デフォルト）
)
# -> 約 2.19
```

#### 引数

| 引数名 | 型 | 説明 |
|--------|----|------|
| `n_hits` | int | ヒット数（Signal 試行で「心拍」と答えた回数） |
| `n_misses` | int | ミス数（Signal 試行で「呼吸」と答えた回数） |
| `n_fas` | int | フォールスアラーム数（Noise 試行で「心拍」と答えた回数） |
| `n_crs` | int | 正棄却数（Noise 試行で「呼吸」と答えた回数） |
| `correction` | str | 補正方法。`"hautus"`（デフォルト）または `"none"` |

#### 戻り値

| 型 | 説明 |
|----|------|
| float | 弁別感度 d' の値 |

以下の場合は `nan`（非数）を返します：

- Signal 試行数が 0（`n_hits + n_misses == 0`）
- Noise 試行数が 0（`n_fas + n_crs == 0`）
- `correction="none"` かつヒット率または FA 率が 0 または 1

---

## 4. 判断基準 c

### 4.1 計算式

$$c = -0.5 \times \left(\Phi^{-1}(H) + \Phi^{-1}(F)\right)$$

**直感的な理解**：

- $c = 0$：中立的な判断基準（Signal と Noise を同等に扱っている）
- $c > 0$：保守的（「心拍」と答えにくい傾向）
- $c < 0$：自由的（「心拍」と答えやすい傾向）

### 4.2 対応する Python 関数

```python
from src.metrics.sdt import compute_criterion

criterion = compute_criterion(
    n_hits=8,
    n_misses=2,
    n_fas=2,
    n_crs=8,
    correction="hautus",
)
# -> 0.0（対称な配置のため中立）
```

#### 引数・戻り値

引数は `compute_dprime` と同一です。戻り値は判断基準 c の値（float）で、`nan` の条件も `compute_dprime` と同じです。

---

## 5. d' と c の一括算出

### 5.1 対応する Python 関数

d' と c を同時に算出したい場合は `compute_sdt_metrics` を使用します。内部で z 変換を1回だけ計算して両指標を導出するため、個別関数を2回呼ぶより数値的に一貫性があります。

```python
from src.metrics.sdt import compute_sdt_metrics

result = compute_sdt_metrics(
    n_hits=8,
    n_misses=2,
    n_fas=2,
    n_crs=8,
    correction="hautus",
)
# -> {"dprime": 2.189..., "criterion": 0.0}
```

#### 戻り値の辞書

| キー | 型 | 説明 |
|------|----|------|
| `"dprime"` | float | 弁別感度 d'。算出不能時は `nan` |
| `"criterion"` | float | 判断基準 c。算出不能時は `nan` |

---

## 6. 実験2 における条件別指標

実験2では以下の3条件で d' を算出し、条件間の差分指標も計算します。

| 条件 | 説明 |
|------|------|
| Block | 単一モダリティを連続して提示 |
| Switch | 単一モダリティを切り替えながら提示 |
| Dual | 心拍と呼吸を同時に提示（二重課題） |

### 6.1 条件別 d' の算出：`compute_dprime_per_condition`

各条件の d' を一括して算出する関数です。内部では `compute_dprime`（セクション3）を条件ごとに呼び出しています。

#### 入力 DataFrame の列仕様

| 列名（デフォルト） | 値の型 | 値域と意味 |
|--------------------|--------|------------|
| `condition` | str | `"Block"` / `"Switch"` / `"Dual"`（条件ラベル） |
| `stimulus` | int | `1` = 心拍同期刺激（Signal）、`0` = 呼吸同期刺激（Noise） |
| `response` | int | `1` = 参加者が「心拍」と応答、`0` = 参加者が「呼吸」と応答 |

各行が1試行に対応します。

#### Signal と Noise の定義

本関数における Signal / Noise は以下の通り定義されます。

| 用語 | 本研究での意味 | `stimulus` 列の値 |
|------|---------------|------------------|
| Signal | 心拍同期刺激（Heartbeat-synced stimulus） | `1` |
| Noise | 呼吸同期刺激（Respiration-synced stimulus） | `0` |

#### 引数

| 引数名 | 型 | デフォルト | 説明 |
|--------|----|-----------|------|
| `df` | `pd.DataFrame` | 必須 | 試行データ。`condition`・`stimulus`・`response` 列を含む |
| `condition_col` | str | `"condition"` | 条件ラベルを格納した列名 |
| `stimulus_col` | str | `"stimulus"` | 刺激種別を格納した列名（1=Signal, 0=Noise） |
| `response_col` | str | `"response"` | 参加者応答を格納した列名（1=Heart, 0=Breath） |
| `conditions` | `list[str]` または `None` | `None` | 算出対象の条件ラベルリスト。`None` のとき `df[condition_col]` の全ユニーク値を使用 |
| `correction` | str | `"hautus"` | Hautus 補正の適用有無。`"hautus"` または `"none"` |

#### 戻り値

条件名をキー、d' の値を値とする辞書（`dict[str, float]`）。

| キー | 型 | 説明 |
|------|----|------|
| `"Block"` | float | Block 条件の d'。算出不能時は `nan` |
| `"Switch"` | float | Switch 条件の d'。算出不能時は `nan` |
| `"Dual"` | float | Dual 条件の d'。算出不能時は `nan` |

`conditions` に指定した条件がデータ内に存在しない場合（試行数ゼロ）、その条件の d' は `nan` になります。

#### 使用例

```python
import pandas as pd
from src.metrics.exp2_metrics import compute_dprime_per_condition

dprime_dict = compute_dprime_per_condition(
    df,
    condition_col="condition",   # 条件ラベル列
    stimulus_col="stimulus",     # 刺激種別列（1=心拍, 0=呼吸）
    response_col="response",     # 参加者応答列（1=Heart, 0=Breath）
    conditions=["Block", "Switch", "Dual"],  # 算出対象条件
    correction="hautus",         # Hautus (1995) 補正（デフォルト）
)
# -> {"Block": 1.5, "Switch": 1.2, "Dual": 1.8} のような辞書
```

---

### 6.2 Switch cost

$$\text{Switch cost} = d'_{\text{Switch}} - d'_{\text{Block}}$$

Block 条件を基準として、モダリティ切替に伴う認知コストを定量化する指標です。

#### 正負の解釈

| 値の符号 | 意味 |
|----------|------|
| 負（Switch cost < 0） | Switch 条件の感度が Block より低い。モダリティ切替に伴う認知コストが生じている（典型的なパターン） |
| 正（Switch cost > 0） | Switch 条件の感度が Block より高い。切替が弁別を促進した可能性（まれ） |
| `nan` | いずれかの条件で d' が算出不能（試行数不足など） |

#### 対応する Python 関数

```python
from src.metrics.exp2_metrics import compute_switch_cost

switch_cost = compute_switch_cost(
    dprime_block=dprime_dict["Block"],   # Block 条件の d'
    dprime_switch=dprime_dict["Switch"], # Switch 条件の d'
)
# 例: dprime_block=2.0, dprime_switch=1.5 -> switch_cost = -0.5
```

| 引数名 | 型 | 説明 |
|--------|----|------|
| `dprime_block` | float | Block 条件（単一モダリティ・連続提示）の d' |
| `dprime_switch` | float | Switch 条件（単一モダリティ・切替提示）の d' |

戻り値は Switch cost の値（float）。入力に `nan` が含まれる場合は `nan` を返します。

---

### 6.3 Δd'（デルタ・ディープライム）

$$\Delta d' = d'_{\text{Dual}} - d'_{\text{Block}}$$

Block 条件を基準として、二重モダリティ同時提示が弁別成績に与える影響を定量化する指標です。

#### 正負の解釈

| 値の符号 | 意味 |
|----------|------|
| 正（Δd' > 0） | Dual 条件で感度が向上。両モダリティを同時参照することによる相乗効果 |
| 負（Δd' < 0） | Dual 条件で感度が低下。二重課題負荷による弁別能力の低下 |
| `nan` | いずれかの条件で d' が算出不能（試行数不足など） |

#### 対応する Python 関数

```python
from src.metrics.exp2_metrics import compute_delta_dprime

delta_dprime = compute_delta_dprime(
    dprime_block=dprime_dict["Block"],  # Block 条件の d'
    dprime_dual=dprime_dict["Dual"],    # Dual 条件の d'
)
# 例: dprime_block=1.5, dprime_dual=2.0 -> delta_dprime = 0.5
```

| 引数名 | 型 | 説明 |
|--------|----|------|
| `dprime_block` | float | Block 条件（単一モダリティ・連続提示）の d' |
| `dprime_dual` | float | Dual 条件（二重モダリティ同時提示）の d' |

戻り値は Δd' の値（float）。入力に `nan` が含まれる場合は `nan` を返します。

---

### 6.4 3指標をまとめて算出する典型的なワークフロー

```python
import pandas as pd
from src.metrics.exp2_metrics import (
    compute_dprime_per_condition,
    compute_switch_cost,
    compute_delta_dprime,
)

# 1. 条件別 d' を一括算出
dprime_dict = compute_dprime_per_condition(
    df,
    conditions=["Block", "Switch", "Dual"],
)

# 2. Switch cost と Δd' を算出
switch_cost = compute_switch_cost(
    dprime_block=dprime_dict["Block"],
    dprime_switch=dprime_dict["Switch"],
)
delta_dprime = compute_delta_dprime(
    dprime_block=dprime_dict["Block"],
    dprime_dual=dprime_dict["Dual"],
)

print(f"d'_Block={dprime_dict['Block']:.3f}, "
      f"d'_Switch={dprime_dict['Switch']:.3f}, "
      f"d'_Dual={dprime_dict['Dual']:.3f}")
print(f"Switch cost={switch_cost:.3f}, Δd'={delta_dprime:.3f}")
```

---

## 7. nan（非数）が返る条件のまとめ

以下の状況では、各関数は数値の代わりに `nan` を返します。解析時に `nan` が多い参加者・条件は、データ品質を確認してください。

| 状況 | 説明 |
|------|------|
| Signal 試行が 1 件も存在しない | `n_hits + n_misses == 0` |
| Noise 試行が 1 件も存在しない | `n_fas + n_crs == 0` |
| 補正なし（`correction="none"`）かつ極端な比率 | H または F が 0 または 1 |

Hautus (1995) 補正（デフォルト）を使用している限り、試行数が 1 以上あれば `nan` にはなりません。

---

## 8. M-ratio（メタ認知効率）

実験2でも、各条件（Block / Switch / Dual）ごとに M-ratio を算出します。M-ratio の概念・計算式・閾値設定の根拠は `docs/exp1_spec.md` を参照してください。ここでは実験2に固有の使い方を説明します。

### 8.1 定義（再掲）

$$M\text{-ratio} = \frac{\text{meta-}d'}{d'}$$

$d'$ は各条件の弁別感度（`compute_dprime` による）、$\text{meta-}d'$ は確信度評定から MLE で推定されるメタ認知感度です。

### 8.2 実験2における条件別 M-ratio の算出例

```python
from src.metrics.hmeta_d import compute_mratio

# Block 条件の M-ratio
mratio_block = compute_mratio(
    stimuli=stimuli_block,
    responses=responses_block,
    confidence=confidence_block,
    nRatings=4,
    min_trials=20,
)

# Switch 条件の M-ratio
mratio_switch = compute_mratio(
    stimuli=stimuli_switch,
    responses=responses_switch,
    confidence=confidence_switch,
    nRatings=4,
    min_trials=20,
)

# Dual 条件の M-ratio
mratio_dual = compute_mratio(
    stimuli=stimuli_dual,
    responses=responses_dual,
    confidence=confidence_dual,
    nRatings=4,
    min_trials=20,
)
```

### 8.3 LMM での使用

算出した条件別 M-ratio を参加者 × 条件のロング形式データフレームにまとめ、`lmm_exp2.py` の LMM（群 × 提示形式 + JART スコア）に渡します。`None` の行は LMM 実行前に除外してください。

```python
import pandas as pd

df = pd.DataFrame({
    "subject_id": [...],
    "group": [...],        # "ASD" または "TD"
    "condition": [...],    # "block" / "switch" / "dual"
    "mratio": [...],       # None は除外済みであること
    "jart_score": [...],
})
df = df.dropna(subset=["mratio"])
```

### 8.4 注意事項

- 実験2では条件ごとに試行数が異なる場合があります。特に Dual 条件で試行数が少ない場合、`min_trials=20` の閾値を下回る可能性に注意してください。
- M-ratio はモダリティ切り替えや二重課題がメタ認知効率に与える影響を検討する際の補助的指標として使用します。

---

## 9. 参照文献

- Green, D. M., & Swets, J. A. (1966). *Signal detection theory and psychophysics*. Wiley.
- Hautus, M. J. (1995). Corrections for extreme proportions and their effect on estimated values of d'. *Behavior Research Methods, Instruments, & Computers*, 27(1), 46–51.
- Macmillan, N. A., & Creelman, C. D. (2005). *Detection theory: A user's guide* (2nd ed.). Lawrence Erlbaum Associates.
- Fleming, S. M. (2017). HMeta-d: hierarchical Bayesian estimation of metacognitive efficiency from confidence ratings. *Neuroscience of Consciousness*, 2017(1), nix007. https://doi.org/10.1093/nc/nix007
- Maniscalco, B., & Lau, H. (2012). A signal detection theoretic approach for estimating metacognitive sensitivity from confidence ratings. *Consciousness and Cognition*, 21(1), 422–430. https://doi.org/10.1016/j.concog.2011.09.021

---

## 10. 実験2 LMM の設計

本節では、d'・M-ratio・Switch cost・Δd' を従属変数とした線形混合モデル（LMM）の設計を説明します。実装は `src/analysis/lmm_exp2.py` にあります。

### 10.1 モデルの目的

実験2の主要な問いは「ASD 群と TD 群で、提示形式（Block / Switch / Dual）によって内受容感覚の弁別成績がどのように異なるか」です。この問いに答えるために、**群（ASD/TD）× 提示形式（Block/Switch/Dual）の交互作用**を主要な検定対象とします。

また、知的能力の個人差（JART スコア）が従属変数に影響する可能性があるため、JART スコアを共変量として固定効果に加えます。

参加者ごとに繰り返し測定があるため（各提示形式で1つの指標値）、ランダム効果として参加者の個人差を吸収します。

### 10.2 フォーミュラ

モデルのフォーミュラは以下のとおりです。

$$Y_{ij} = \beta_0 + \beta_1 \cdot \text{group}_i + \beta_2 \cdot \text{format}_j + \beta_3 \cdot (\text{group}_i \times \text{format}_j) + \beta_4 \cdot \text{JART}_i + u_i + \varepsilon_{ij}$$

ここで：

| 記号 | 意味 |
|------|------|
| $Y_{ij}$ | 参加者 $i$・提示形式 $j$ の従属変数（d'、M-ratio、Switch cost、Δd'） |
| $\beta_0$ | 切片（参照カテゴリ：ASD 群 × Block 条件） |
| $\beta_1$ | 群の主効果（ASD vs TD） |
| $\beta_2$ | 提示形式の主効果（Block 基準の Switch または Dual） |
| $\beta_3$ | 群 × 提示形式の交互作用効果（**主要な検定対象**） |
| $\beta_4$ | JART スコアの効果（共変量） |
| $u_i$ | 参加者のランダム切片（個人差の吸収） |
| $\varepsilon_{ij}$ | 残差誤差 |

Python コードでのフォーミュラ表現（statsmodels 記法）:

```
dependent_var ~ C(group) * C(presentation_format) + jart_score
```

`C(...)` はカテゴリ変数の指定、`*` は主効果と交互作用を一括で含めることを意味します。

### 10.3 提示形式の3水準と参照カテゴリ

提示形式は以下の3水準のカテゴリ変数です。

| 水準 | 列の値 | 意味 |
|------|--------|------|
| Block | `"Block"` | 単一モダリティを連続して提示（参照カテゴリ） |
| Switch | `"Switch"` | 単一モダリティを切り替えながら提示 |
| Dual | `"Dual"` | 心拍と呼吸を同時に提示（二重課題） |

statsmodels はカテゴリ変数の参照カテゴリをアルファベット順で自動設定します。`"Block"` < `"Dual"` < `"Switch"` の順になるため、**Block が参照カテゴリ**となります。これは研究デザイン上の基準条件（単一・連続提示）と一致しており、意図通りです。

### 10.4 `reml=False` の理由

statsmodels の LMM には `reml=True`（制限付き最尤法）と `reml=False`（最尤法）の2つの推定方法があります。本研究では `reml=False`（最尤法）を使用します。

理由：固定効果の構造が異なるモデル（例：交互作用あり vs なし）を**尤度比検定（Likelihood Ratio Test）**で比較するためには、同じ最尤法で推定された対数尤度が必要です。REML 法で得られた対数尤度は固定効果の数が異なるモデル間で比較できないため、仮説検定には不適切です。

---

## 11. 主要な検定仮説

### 11.1 仮説③：Switch cost の群差

**問い**：モダリティの切り替え（Switch 条件）が弁別成績に与えるコストは、ASD 群と TD 群で異なるか。

この問いは、Switch cost（= $d'_{\text{Switch}} - d'_{\text{Block}}$）を従属変数とした LMM の交互作用項で検定します。ただし、Switch cost を直接従属変数にする場合と、d' を従属変数にして交互作用で差を推定する場合の2通りのアプローチがあります。本実装では、d' を直接従属変数とした LMM において、対応する交互作用係数を用いて群差を検定します。

**対応する交互作用項**（statsmodels の係数名）:

```
C(group)[T.TD]:C(presentation_format)[T.Switch]
```

この係数は「TD 群における Switch vs Block の差分が、ASD 群における Switch vs Block の差分とどれだけ異なるか」を表します。係数が正であれば TD 群の方が Switch によるコストが小さい（または利得が大きい）ことを意味します。

**係数の読み方（図式）**:

```
係数の値 = (TD群のSwitch効果) - (ASD群のSwitch効果)
         = [(d'_Switch - d'_Block)_TD] - [(d'_Switch - d'_Block)_ASD]
```

### 11.2 仮説④：Δd' の群差

**問い**：二重モダリティの同時提示（Dual 条件）が弁別成績に与える影響は、ASD 群と TD 群で異なるか。

**対応する交互作用項**（statsmodels の係数名）:

```
C(group)[T.TD]:C(presentation_format)[T.Dual]
```

この係数は「TD 群における Dual vs Block の差分が、ASD 群における Dual vs Block の差分とどれだけ異なるか」を表します。

**係数の読み方（図式）**:

```
係数の値 = (TD群のDual効果) - (ASD群のDual効果)
         = [(d'_Dual - d'_Block)_TD] - [(d'_Dual - d'_Block)_ASD]
         = (Δd'_TD) - (Δd'_ASD)
```

### 11.3 交互作用項の解釈方法

`extract_interaction_stats` 関数（後述）を使うと、交互作用項の係数・標準誤差・z 値・p 値をまとめて取得できます。

```python
from src.analysis import extract_interaction_stats, fit_lmm_exp2

result = fit_lmm_exp2(df, "dprime")
stats = extract_interaction_stats(result)
# stats の例:
#                                                term   coef    se      z  p_value
# 0  C(group)[T.TD]:C(presentation_format)[T.Dual]   0.30  0.12   2.50    0.012
# 1  C(group)[T.TD]:C(presentation_format)[T.Switch]  0.15  0.10   1.50    0.134
```

p 値の解釈基準（参考）：

| p 値 | 解釈 |
|------|------|
| < 0.05 | 有意な交互作用（群によって提示形式の効果が異なる） |
| 0.05 〜 0.10 | 傾向あり（有意傾向） |
| ≥ 0.10 | 有意な交互作用なし |

---

## 12. 実装の構造：lmm_base.py との関係

### 12.1 共通処理の集約先

実験1・実験2の LMM は、フォーミュラの構造（2要因交互作用 + 共変量）・交互作用項の抽出ロジック・結果の CSV 保存処理が共通しています。これらの共通処理は `src/analysis/lmm_base.py` に集約されており、実験ごとのモジュール（`lmm_exp1.py`・`lmm_exp2.py`）はそれを内部で呼び出す薄いラッパーとして設計されています。

| 処理 | 集約先 | 実験2 での呼び出し |
|------|--------|-------------------|
| LMM の fitting（フォーミュラ構築・モデル推定） | `lmm_base.fit_lmm` | `lmm_exp2.fit_lmm_exp2` が内部で呼ぶ |
| 交互作用項の抽出 | `lmm_base.extract_interaction_stats` | `lmm_exp2` から再エクスポート済み |
| 結果の CSV 保存 | `lmm_base.save_lmm_results` | `lmm_exp2.save_lmm_exp2_results` が内部で呼ぶ |

### 12.2 研究者向けの利用推奨インターフェース

研究者が直接呼び出す関数は以下の3つです。`lmm_base` モジュールを直接 import する必要はありません。

```python
from src.analysis import (
    fit_lmm_exp2,           # 1つの従属変数について LMM を実行
    run_lmm_exp2_all,       # d'・M-ratio・Switch cost・Δd' の4変数をまとめて実行
    save_lmm_exp2_results,  # 結果を CSV に保存
    extract_interaction_stats,  # 交互作用項の統計量を抽出
)

# 典型的なワークフロー
results = run_lmm_exp2_all(df)           # 4変数をまとめて LMM
saved = save_lmm_exp2_results(results)   # CSV に保存

# 交互作用項の確認
for dv, result in results.items():
    print(f"\n--- {dv} ---")
    print(extract_interaction_stats(result))
```

### 12.3 保存されるファイル

`save_lmm_exp2_results` を実行すると、従属変数ごとに2つの CSV ファイルが `results/tables/` に保存されます。

| ファイル名 | 内容 |
|-----------|------|
| `lmm_exp2_{dv}_summary.csv` | 全固定効果の係数・標準誤差・z 値・p 値 |
| `lmm_exp2_{dv}_interaction.csv` | 交互作用項のみを抜き出した統計量 |

`{dv}` は従属変数名（`dprime`・`m_ratio`・`switch_cost`・`delta_dprime`）に対応します。4変数 × 2ファイル = 計8ファイルが保存されます。

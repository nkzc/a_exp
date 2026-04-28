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

### 6.1 Switch cost

$$\text{Switch cost} = d'_{\text{Switch}} - d'_{\text{Block}}$$

Block 条件を基準として、切り替えが生じたことによる感度の低下量を表します。値が負であれば、切り替えにより感度が下がったことを意味します。

### 6.2 Δd'（デルタ・ディープライム）

$$\Delta d' = d'_{\text{Dual}} - d'_{\text{Block}}$$

Block 条件を基準として、二重課題条件での感度の変化量を表します。値が負であれば、同時処理により感度が下がったことを意味します。

> Switch cost および Δd' の実装詳細は `src/metrics/exp2_metrics.py` を参照してください。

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

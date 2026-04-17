# Quant Research v2 — 純 OHLCV 自主策略開發

## 核心理念

**不使用任何傳統指標（RSI、MACD、MA、EMA、BB、ATR、Stochastic）**

只使用最原始的 OHLCV 數據，讓 AI 自由發掘市場規律。

---

## 數據來源

```
路徑: /Users/changrunlin/.openclaw/workspace/crypto-agent-platform/data/btcusdt_1d.parquet
欄位: open, high, low, close, volume, returns
筆數: 3144 根日K線 (2017-08-17 ~ 2026-03-26)
```

---

## 禁止使用的指標

| 指標 | 禁止原因 |
|------|----------|
| RSI | 傳統指標 |
| MACD | 傳統指標 |
| MA/EMA/SMA | 傳統指標 |
| Bollinger Bands | 傳統指標 |
| ATR | 傳統指標 |
| Stochastic | 傳統指標 |
| OBV | 傳統指標 |
| ADX | 傳統指標 |

---

## 可自由發明策略的方向

### 1. 價格型態
- N日內高低點突破（close > high_N 或 close < low_N）
- 價格缺口（gap = open > previous_close * 1.01）
- K線形態（陽線、陰線、十字星、吞沒型）
- 影線比例（上下影線 / body）
- 連續上漲/下跌天數（consecutive up/down）

### 2. 成交量型態
- 放量/縮量比率（volume / volume_MA）
- 成交量創新高/新低
- 量價配合（價格上漲 + 成交量放大）
- 量價背離（價格創新高但成交量萎縮）
- 流動性窒息後放量反轉

### 3. 波動性
- N日價格範圍（high_N - low_N）
- 日內波幅（high - low）/ close
- 收益率標準差（rolling std）
- 收盤價與開盤價差距（body_abs）
- 極端日反轉

### 4. 價格行為
- 收盤 vs 開盤（bullish = close > open）
- 上影線 / 下影線長度
- 價格動量（ret_1d, ret_3d, ret_5d）
- N日動能（price > close_N）

### 5. 完全原創
- 任何你想到的新指標
- 不受任何限制

---

## 數據預處理（可使用）

```python
import pandas as pd
import numpy as np

df = pd.read_parquet('data/btcusdt_1d.parquet')

# 價格型態
df['body'] = df['close'] - df['open']
df['body_abs'] = df['body'].abs()
df['range'] = df['high'] - df['low']
df['bullish'] = df['close'] > df['open']
df['bearish'] = df['close'] < df['open']

# 收益率
df['ret_1d'] = df['close'].pct_change(1)
df['ret_3d'] = df['close'].pct_change(3)
df['ret_5d'] = df['close'].pct_change(5)
df['ret_7d'] = df['close'].pct_change(7)

# 成交量均值
df['vol_ma5'] = df['volume'].rolling(5).mean()
df['vol_ma10'] = df['volume'].rolling(10).mean()
df['vol_ratio'] = df['volume'] / df['vol_ma10']

# 價格高低點
df['high_5'] = df['high'].rolling(5).max()
df['low_5'] = df['low'].rolling(5).min()
df['high_10'] = df['high'].rolling(10).max()
df['low_10'] = df['low'].rolling(10).min()

# 連續性
df['consec_up'] = (df['close'] > df['close'].shift(1)).rolling(5).sum()
df['consec_down'] = (df['close'] < df['close'].shift(1)).rolling(5).sum()
```

---

## ⭐ 標準回測函數（必須使用）

### 重要：Same-bar Re-entry 邏輯

**必須支援當日反轉進場（Same-bar Re-entry）**：
- 當倉位被止損/止盈觸發時
- 如果當前 bar 出現反向信號
- **允許在同一天開啟新倉位**

### ATR 計算

```python
def compute_atr(df, period=14):
    """計算 ATR (Average True Range)"""
    high = df['high'].values
    low = df['low'].values
    close = df['close'].values
    n = len(df)
    
    tr1 = high - low
    tr2 = np.abs(high - np.roll(close, 1))
    tr3 = np.abs(low - np.roll(close, 1))
    atr = np.zeros(n)
    for i in range(1, n):
        tr_vals = [tr1[i], tr2[i], tr3[i]]
        atr[i] = np.mean(tr_vals)  # 簡化版 ATR
    return atr
```

### 標準回測函數

```python
def backtest_atr(signals, sl_atr_mult=2.0, tp_atr_mult=3.0, initial=100_000.0):
    """
    ATR 動態止損止盈回測
    
    重要：支援 Same-bar Re-entry
    - 當倉位被止損/止盈平倉後
    - 如果當前 bar 有反向信號，允許當日開新倉
    
    參數：
    - signals: pd.Series, values = 1(LONG), -1(SHORT), 0(無信號)
    - sl_atr_mult: 止損 ATR 倍數
    - tp_atr_mult: 止盈 ATR 倍數
    - initial: 初始資金
    
    返回：
    - dict: {win_rate, profit_factor, max_drawdown, sharpe, total_trades, ...}
    """
    n = len(signals)
    close_arr = df['close'].values.astype(float)
    atr = compute_atr(df)  # 預先計算 ATR
    
    sig = signals.values.astype(int)
    trades = []
    
    in_pos = 0      # 0=無倉位, 1=多, -1=空
    entry_price = 0.0
    entry_bar = 0
    
    for i in range(1, n):
        if in_pos == 0:
            # 無倉位：檢查進場信號
            if sig[i] == 1:
                in_pos, entry_price, entry_bar = 1, close_arr[i], i
            elif sig[i] == -1:
                in_pos, entry_price, entry_bar = -1, close_arr[i], i
        else:
            # 有倉位：檢查止損/止盈
            pnl_pct = in_pos * (close_arr[i] - entry_price) / entry_price
            sl_pct = sl_atr_mult * atr[i] / entry_price
            tp_pct = tp_atr_mult * atr[i] / entry_price
            
            sl_hit = pnl_pct <= -sl_pct
            tp_hit = pnl_pct >= tp_pct
            
            if sl_hit or tp_hit:
                # 平倉
                real_pnl = in_pos * (close_arr[i] - entry_price) / entry_price
                trades.append({
                    'dir': in_pos,
                    'pnl': real_pnl,
                    'exit': 'SL' if sl_hit else 'TP',
                    'bars': i - entry_bar
                })
                in_pos = 0
                
                # ⭐ Same-bar Re-entry：允許當日反向進場
                if sig[i] == 1:
                    in_pos, entry_price, entry_bar = 1, close_arr[i], i
                elif sig[i] == -1:
                    in_pos, entry_price, entry_bar = -1, close_arr[i], i
    
    # 最後一天強制平倉
    if in_pos != 0:
        pnl = in_pos * (close_arr[-1] - entry_price) / entry_price
        trades.append({
            'dir': in_pos,
            'pnl': pnl,
            'exit': 'END',
            'bars': n - 1 - entry_bar
        })
    
    if not trades:
        return {'WR': 0, 'PF': 0, 'DD': 0.0, 'Sharpe': 0,
                'Trades': 0, 'WinCount': 0, 'LossCount': 0, 'Return': 0.0}
    
    # 計算績效
    pnls = [t['pnl'] for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    wc = len(wins)
    lc = len(losses)
    
    wr = wc / (wc + lc) * 100 if (wc + lc) > 0 else 0
    avg_w = np.mean(wins) if wins else 0
    avg_l = np.mean(losses) if losses else 0
    pf = (avg_w * wc) / (abs(avg_l) * lc) if lc > 0 and avg_l != 0 else 0
    
    # Equity curve
    eq = np.zeros(len(trades))
    eq[0] = initial * (1 + trades[0]['pnl'])
    for k in range(1, len(trades)):
        eq[k] = eq[k-1] * (1 + trades[k]['pnl'])
    
    # 最大回撤
    cummax = np.maximum.accumulate(eq)
    dd_arr = (cummax - eq) / cummax * 100
    max_dd = np.max(dd_arr)
    
    # Sharpe（年化，假设每周交易）
    rets = np.array(pnls)
    sharpe = (np.mean(rets) / np.std(rets) * np.sqrt(365/7)) if np.std(rets) > 0 else 0
    
    total_ret = (eq[-1] - initial) / initial * 100
    
    return {
        'WR': round(wr, 2),
        'PF': round(pf, 2),
        'DD': round(max_dd, 2),
        'Sharpe': round(sharpe, 2),
        'Trades': wc + lc,
        'WinCount': wc,
        'LossCount': lc,
        'Return': round(total_ret, 2)
    }
```

---

## 門檻標準

| 指標 | 門檻 | 說明 |
|------|------|------|
| 勝率 (WR) | ≥ 50% | 赢率 |
| 盈虧比 (PF) | ≥ 2.0 | 平均盈利 / 平均虧損 |
| 最大回撤 (DD) | ≤ 30% | 最大跌幅 |
| 夏普 (Sharpe) | ≥ 1.5 | 風險調整後報酬 |

---

## Agent 約束（必須遵守）

### 1. 數據約束
```
✅ 必須使用: btcusdt_1d.parquet（3144 筆）
❌ 禁止使用: 隨機生成的數據
❌ 禁止使用: 其他市場數據
```

### 2. 代碼約束
```
✅ 必須使用: 自己實作的回測引擎
✅ 可以用: ATR / 固定百分比 / 其他止損止盈方式
❌ 禁止使用: 迭代重寫代碼（不要一直改代碼）
❌ 禁止使用: 隨機生成的數據
```

### 3. 輸出約束
```
✅ 必須輸出: 數據筆數確認（必須是 3144）
✅ 必須輸出: 所有策略的 WR/PF/DD/Sharpe
✅ 必須輸出: 4/4 達標的策略
✅ 每找到一個達標策略就立刻 Save（不要等到最後）
✅ 必須保存: 完整回測引擎代碼（見下方說明）
❌ 禁止: 不輸出結果就結束
❌ 禁止: 不斷重寫代碼
```

### 3.1 必須保存的代碼

研究者**必須**保存以下代碼到 md 檔案：

```python
# ===== 回測引擎核心代碼（必須完整保存）=====
# 這部分代碼用於 QA 比對邏輯差異

def backtest(signals, params):
    # 進場/出場邏輯
    # ATR/SL/TP 計算
    # Same-bar Re-entry 處理
    # Equity 計算
    pass

# ===== 指標計算代碼（必須完整保存）=====
def compute_indicators(df):
    # 每個指標的完整計算邏輯
    pass
```

**為什麼要保存代碼？**
- QA 可能實作錯誤，需要比對雙方代碼找出差異
- Same-bar Re-entry 邏輯複雜，文字描述不足以確保一致
- Equity 計算方式多種多樣，必須統一

### 4. 時間約束
```
⏱️ 研究者最大運行時間: 20 分鐘
⏱️ QA 最大運行時間: 20 分鐘
⏱️ 策略測試上限: 10 種策略 × 4 種參數 = 40 種組合
```

---

## 執行流程

```
1. 載入數據
   └→ pd.read_parquet('data/btcusdt_1d.parquet')
   └→ print(f"數據筆數: {len(df)}")  # 必須顯示 3144

2. 策略發想
   └→ 從「可自由發明策略的方向」中選擇
   └→ 自己定義進場邏輯

3. 向量化實現
   └→ 轉換為 boolean Series（信號）
   └→ 不使用迗圈，用 pandas 向量化

4. ATR 計算
   └→ 使用 compute_atr() 自己計算
   └→ 或用 pandas 內建方法

5. Grid Search 參數
   └→ 固定 4-5 種參數組合
   └→ 不要過度調參

6. 回測驗證
   └→ 使用 backtest_atr() 或自己實作
   └→ 檢查 4/4 門檻

7. 每輪結束立即 Save（不要等到最後）
   └→ 每找到一個達標策略就立刻寫入磁盤
   └→ 使用 write tool 保存到 researcher_X_final.md

8. 輸出結果
   └→ 如果 4/4 達標 → 保存策略到 researcher_X_final.md
   └→ 如果未達標 → 顯示最接近的策略
   └→ 必須包含完整的策略描述（QA 會用到）
```

---

## QA 策略描述格式

### 研究者必須詳細記錄

研究者輸出時，**必須在 `params` 區塊明確說明**：
- 止損方式：`atr` (ATR倍數) 或 `fixed_percent` (固定百分比)
- 如果用 ATR：atr_method, atr_period, sl_atr_mult, tp_atr_mult
- 如果用固定百分比：stop_loss_pct, take_profit_pct
- Same-bar Re-entry 是否啟用

### 格式範本

```yaml
params:
  # 止損止盈方式（必填二選一）
  exit_method: "atr"           # "atr" 或 "fixed_percent"
  
  # 如果 exit_method = "atr"
  atr_method: "Wilder"          # ATR 計算方式（必填）
  atr_period: 14                 # ATR 週期（必填）
  sl_atr_mult: 1.5              # 止損 ATR 倍數（必填）
  tp_atr_mult: 2.0              # 止盈 ATR 倍數（必填）
  
  # 如果 exit_method = "fixed_percent"
  stop_loss_pct: 0.02           # 固定 2% 止損
  take_profit_pct: 0.05          # 固定 5% 止盈
  
  # 其他參數
  same_bar_reentry: true        # 是否啟用 Same-bar Re-entry（必填）

# ===== 指標數學定義（必填）=====
indicators:
  # 必須提供精確的數學定義，不能是代碼也不能是模糊描述
  # 這樣 QA 才能獨立實作，又能確保雙方理解一致
  
  # 正確格式：
  # 變量名:
  #   自然語言: "描述"
  #   數學定義: "封閉公式"
  #   備註: "如有必要，解釋窗口定義"
  
  daily_range_pct:
    自然語言: "日內波幅百分比"
    數學定義: "(high[t] - low[t]) / close[t]"
  
  vol_ratio10:
    自然語言: "成交量與10日均量的比值"
    數學定義: "volume[t] / mean(volume[t-10:t])"
    備註: "窗口為 t-10 到 t-1（不包含 t）"
  
  ret_10d_std:
    自然語言: "過去10日收益率的標準差"
    數學定義: "std((close[i]/close[i-1]-1) for i in t-9 to t)"
    備註: "滾動窗口，計算近10日每日收益率的標準差"

# ===== Same-bar Re-entry 必須明確定義=====
same_bar_reentry:
  # 必須說明以下行為：
  
  進場時機:
    說明: "進場價格用哪個時間點？"
    選項:
      - "信號產生的同一根 bar 的收盤價"
      - "下一根 bar 的開盤價"
  
  止損/止盈後反向進場:
    說明: "止損/止盈觸發後，同一根 bar 是否允許反向進場？"
    選項:
      - "允許，用止損/止盈後的價格進場"
      - "允許，用當日剩餘時段價格進場"
      - "不允許"
  
  同向倉位處理:
    說明: "如果已有同向倉位，同一根 bar 又產生信號，如何處理？"
    選項:
      - "忽略新信號"
      - "加倉"
      - "先平倉再進場"

data_requirements:
  - open
  - high
  - low
  - close
  - volume
```

### 範例：S7_成交量突增

```yaml
params:
  # 止損止盈方式（必填二選一）
  exit_method: "atr"           # 使用 ATR 倍數
  
  # ATR 參數
  atr_method: "Wilder"          # ATR 計算方式
  atr_period: 14                 # ATR 週期
  sl_atr_mult: 1.5              # 止損 ATR 倍數
  tp_atr_mult: 2.0              # 止盈 ATR 倍數
  
  # 其他參數
  same_bar_reentry: true        # 是否啟用 Same-bar Re-entry
```
  - 收盤價 < MA50

params:
  vol_period: 20      # 均量窗口
  surge_mult: 2.0     # 放量倍數
  ma_period: 50       # MA 窗口

entry_conditions:
  LONG: "(volume > vol_ma(vol_period) * surge_mult) AND bullish AND (close > ma(ma_period))"
  SHORT: "(volume > vol_ma(vol_period) * surge_mult) AND bearish AND (close < ma(ma_period))"

exit_conditions:
  stop_loss: 2.0      # 2 × ATR
  take_profit: 3.0    # 3 × ATR

data_requirements:
  - volume
  - close
  - open
  - high
  - low
```

---

## QA 驗證流程（完全獨立）

### 核心原則：QA 必須與研究者完全獨立

**目的**：避免互相抄襲答案，讓 bug 無所遁形。

**限制**：只有回測引擎實作方式需要不同。止損止盈、策略參數等全部自由。

---

### 研究者職責

```
1. 自己實作策略信號邏輯
2. 自己設計止損止盈方式（ATR/百分比/其他）
3. 自己實作回測引擎
4. 輸出結果（WR/PF/DD/Sharpe + 完整策略描述）
5. 【必填】保存完整回測引擎代碼到同一個 md 檔案（這樣 QA 才能比對邏輯）
```

### QA 職責

```
1. 完全不看研究者的代碼（❌ 禁止閱讀研究者代碼）
2. 只根據研究者的策略描述（description + entry_conditions）實作策略
3. 嚴格按照研究者的 ATR 參數（atr_method, atr_period, sl_atr_mult, tp_atr_mult）
4. 嚴格按照研究者的 Same-bar Re-entry 設置
5. 使用向量化 pandas 方式實作回測引擎（代碼必須獨立）
6. 獨立得出結果後，再與研究者對比
```

**❌ 重要：QA 禁止閱讀研究者的代碼，只能根據策略描述實作。**

**⚠️ 關鍵：必須嚴格按照研究者描述的 ATR 參數實作，不能用自己的默認值。**

### QA 驗證流程（嚴格順序）

```
1. 讀取研究者策略描述（YAML 中的 params、indicators、same_bar_reentry）
2. 【絕對禁止此時看研究者代碼】
3. 自己實作 backtest 引擎
4. 獨立得出結果（WR/PF/DD/Sharpe）
5. 與研究者結果對比
   - 如果結果一致 → 驗證通過 ✅
   - 如果結果不一致 → 才去看研究者代碼，找出差異原因 ❌
```

**只有當 QA 結果與研究者不一致時，才允許閱讀研究者代碼。**

### 核心差異：只有代碼實作方式不同

研究者與 QA 的策略邏輯、止損止盈、參數**必須完全一致**。

| 方面 | 研究者 | QA |
|------|--------|-----|
| 策略邏輯 | 自由設計 | **按照研究者描述** |
| 止損止盈 | 自行設計 | **按照研究者方式** |
| 進場參數 | 自行測試 | **按照研究者參數** |
| 回測引擎實作 | 任意方式 | **向量化 pandas** |

**只有回測引擎的代碼實作方式不同，策略本身必須完全一致。**

### 獨立回測引擎示例

#### 研究者：可用任何方式

```python
# 方式自由發揮
def researcher_backtest(df, entry_long, entry_short, sl, tp, ...):
    # 自己設計止損止盈方式
    # 自己實作回測引擎
    pass
```

#### QA：必須用向量化 pandas

```python
# QA 必須用向量化 pandas 方式
# 但止損止盈參數必須與研究者完全一致
def qa_backtest_vectorized(df, entry_long, entry_short, sl_pct, tp_pct):
    """
    向量化回測：使用 pd.Series 操作
    止損止盈參數必須與研究者描述完全一致
    """
    # 用 pandas 向量化實現
    # 不使用 for 迗圈
    pass
```

### 對比標準

研究者與 QA 結果對比：

| 指標 | 誤差容忍 |
|------|----------|
| WR | < 5% |
| PF | < 10% |
| DD | < 10% |
| Sharpe | < 15% |

### 結論判定

- **VERIFIED**：所有指標都在誤差範圍內
- **MISMATCH**：有指標超出誤差範圍，需要分析原因
- **FAILED**：策略邏輯或數據有根本性錯誤

---

## 輸出格式

### research_log.md

```markdown
### 實驗 #N — YYYY-MM-DD HH:MM

**策略ID**: STRATEGY_ID
**策略名**: 策略名稱
**方向**: LONG/SHORT/BOTH

#### STEP 1 — 市場分析
- Regime: ...
- RSI: ...
- Vol: ...

#### STEP 2 — 策略邏輯
- 進場條件：...
- 止盈：X%
- 止損：Y%

#### 回測結果
- 總交易：N 筆
- 勝率：XX%
- 盈虧比：X.XX
- 最大回撤：XX%
- Sharpe：X.XX

#### TARGET 對比
- WR ≥ 50% → ✅ PASS
- PF ≥ 2.0 → ✅ PASS
- DD ≤ 30% → ✅ PASS
- Sharpe ≥ 1.5 → ✅ PASS

#### 評估
✅ KEEP / ❌ DISCARD
```

---

## 檔案位置

- 數據：`data/btcusdt_1d.parquet`
- 回測函數：`backtest_atr()` + `compute_atr()`（本文件）
- 策略庫：`autoresearch/memory/best_strategies.json`
- 研究日誌：`autoresearch/memory/research_log.md`

---

## 注意事項

1. **嚴格使用本地 BTC 數據** — 不使用其他市場
2. **不使用傳統指標** — 只能自己發明
3. **向量化實作** — 不使用迗圈
4. **嚴格 QA** — 獨立驗證結果
5. **禁止迭代重寫** — 一次寫好，不要一直改

---

# 完整工作流程（正式版）

## 流程總覽

```
研究者 Agent
    │
    ├─→ 研究策略
    ├─→ 保存策略描述（_strategy.md）
    │      ├─ 數學定義
    │      ├─ 完整描述
    │      └─ 計算方式
    │
    └─→ 保存研究代碼（_code.py）
           └─ 完整 backtest 引擎代碼
           
QA Agent（只看策略描述）
    │
    ├─→ 讀取策略描述（不看代碼）
    ├─→ 獨立實作 backtest
    └─→ 得出結果
    
比較
    │
    ├─→ 一致 → 驗證通過 ✅
    └─→ 不一致 → 進入 Debug 流程
    
Debug 流程
    │
    ├─→ 讀取研究者代碼
    ├─→ 讀取 QA 代碼
    ├─→ 比對找出差異點
    └─→ 反饋給研究者
    
研究者根據反饋修正
```

---

## 階段一：研究者

### 研究者職責

1. **研究策略**
   - 使用真實 BTC 數據（btcusdt_1d.parquet）
   - 純 OHLCV，無傳統指標
   - 獨立實作 backtest 引擎

2. **保存策略描述**（`研究者_X_strategy.md`）
   
   每個策略必須包含以下三大要素：

   ```yaml
   # ===== 1. 數學定義 =====
   indicators:
     indicator_name:
       自然語言: "描述"
       數學定義: "封閉公式"
       備註: "窗口定義、計算順序"
   
   # ===== 2. 完整描述 =====
   entry_conditions:
     LONG: "自然語言描述"
     SHORT: "自然語言描述"
   
   # ===== 3. 計算方式 =====
   params:
     atr_method: "Wilder"      # 明確說明 ATR 計算方式
     atr_period: 14
     sl_atr_mult: 2.5
     tp_atr_mult: 3.5
   
   same_bar_reentry:
     進場時機: "收盤價"
     止損後反向進場: "允許"
     同向倉位處理: "忽略新信號"
   ```

3. **保存研究代碼**（`研究者_X_code.py`）
   
   ```python
   # 完整 backtest 引擎代碼
   # 包含：
   # - compute_atr()
   # - compute_indicators()
   # - backtest()
   # - equity calculation
   ```

### 研究者輸出結構

```
autoresearch/memory/
  研究者_1_strategy.md    ← 策略描述（給 QA 讀取）
  研究者_1_code.py       ← 研究代碼（Debug 時才讀取）
  研究者_2_strategy.md    ← 策略描述
  研究者_2_code.py       ← 研究代碼
```

---

## 階段二：QA 驗證

### QA 職責

1. **只讀取策略描述**（不看代碼）
   ```
   讀取：研究者_X_strategy.md
   禁止：研究者_X_code.py
   ```

2. **獨立實作 backtest**
   - 使用向量化 pandas
   - 嚴格按照策略描述實作
   - 不參考研究代碼

3. **得出結果**
   ```
   WR, PF, DD, Sharpe, Trades
   ```

4. **與研究者結果對比**
   ```
   | 指標 | 研究者 | QA | 差距 |
   | WR   | 90.91% | 90% | < 5% |
   ...
   ```

### QA 結果判定

| 結果 | 判定 |
|------|------|
| 所有指標差距在容忍範圍內 | ✅ 通過 |
| 有指標差距超出容忍範圍 | ❌ 進入 Debug |

### 誤差容忍範圍

| 指標 | 容忍範圍 |
|------|----------|
| WR | < 5% |
| PF | < 10% |
| DD | < 10% |
| Sharpe | < 15% |
| Trades | < 10% |

---

## 階段三：Debug（結果不一致時）

### Debug 觸發條件

QA 結果與研究者結果有任何指標超出容忍範圍。

### Debug 流程

1. **讀取研究者代碼**
   ```
   研究者_X_code.py
   ```

2. **讀取 QA 代碼**（QA 需保存自己的實作）

3. **比對差異點**
   ```
   檢查清單：
   - ATR 計算方式是否一致？
   - 指標窗口是否一致？
   - Same-bar Re-entry 邏輯是否一致？
   - Equity 計算是否一致？
   - 止損/止盈觸發條件是否一致？
   ```

4. **找出問題**
   ```
   問題分類：
   - 研究者 bug
   - QA bug
   - 描述不清導致理解差異
   ```

5. **反饋給研究者**
   ```
   - 具體差異點
   - 問題歸屬
   - 修正建議
   ```

---

## 階段四：反饋與修正

### 研究者收到反饋後

1. **分析問題**
   - 是自己的 bug？
   - 是描述不清？

2. **修正**
   - 修正代碼 bug
   - 或修正策略描述，使其更清楚

3. **重新保存**
   ```
   - 更新研究者_X_strategy.md（更清楚的描述）
   - 更新研究者_X_code.py（修正後的代碼）
   ```

4. **QA 重新驗證**（如有必要）

---

## ATR 計算方式參考

### Wilder ATR（標準）
```python
atr[period-1] = mean(tr[1:period])
for i in range(period, n):
    atr[i] = (atr[i-1] * (period-1) + tr[i]) / period
```

### EMA ATR
```python
atr = tr.ewm(span=period, adjust=False).mean()
```

### SMA ATR
```python
atr = tr.rolling(period).mean()
```

**研究者必須明確說明使用哪種 ATR 計算方式。**

---

## Session Compaction 問題的解決方案

### 問題描述
當 Auto Research 流程運行中（研究 → QA → Debug → 修正 → QA 重新驗證），如果 main session 進行 Session Compaction，已完成 subagent 的結果可能會遺失或無法送達用戶。

### 解決方案：Subagent 結果持久化

每個 subagent 完成後，必須將結果寫入日誌檔案，而不是只依賴 push notification。

#### 研究者 Agent 完成後
```
寫入：autoresearch/memory/研究者_X_result.md
內容：策略結果、回測指標、檔案路徑
```

#### QA Agent 完成後
```
寫入：autoresearch/memory/qa_X_result.md
內容：驗證結果、通過/失敗、誤差百分比
```

#### Debug Agent 完成後
```
寫入：autoresearch/memory/debug_X_result.md
內容：問題分析、差異點、修正建議
```

#### 最終報告
```
寫入：autoresearch/memory/final_report.md
內容：所有策略的最終狀態（通過/失敗）、門檻達成情況
```

### 流程檢查點

每個階段完成後，subagent 必須：
1. ✅ 將結果寫入對應的 md 檔案
2. ✅ 在 Discord 回報（如果需要）
3. ✅ 明確標記階段完成

### 流程重啟機制

如果發現流程中斷，可以從日誌檔案恢復：
```bash
# 檢查研究進度
ls -la autoresearch/memory/*_result.md

# 檢查哪個階段未完成
cat autoresearch/memory/final_report.md
```

### 強制規定

**所有 subagent 都必須將結果寫入檔案，即使是最後一個完成的環節也不例外。**

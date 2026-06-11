import pandas as pd
import numpy as np
import os

# ================= 1. 全局配置 =================
DATA_DIR = './data'

LOCAL_STOCKS = {
    "华电能源": "stock_600726.csv",
    "兖矿能源": "stock_600188.csv",
    "工业富联": "stock_601138.csv",
    "工商银行": "stock_601398.csv",
    "中天科技": "stock_600522.csv"
}

INDEX_FILE = "index_000001.csv"
INDEX_NAME = "上证指数"

# 设置 Pandas 打印无死角显示
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
pd.set_option('display.unicode.east_asian_width', True) # 对齐中文字符

# ================= 2. 健壮的数据加载器 =================
def robust_load_full_csv(filepath):
    """读取并清洗 CSV 数据，返回包含 O/H/L/C/V/A 的完整 DataFrame"""
    if not os.path.exists(filepath):
        return None
        
    try:
        with open(filepath, 'r', encoding='gbk', errors='ignore') as f:
            lines = f.readlines()
            
        if not lines: return None

        header = [x.strip().capitalize() for x in lines[0].split(',')]
        data = []
        for line in lines[1:]:
            line = line.strip()
            if not line: continue
            line = line.replace(',', '\t', 1).replace(',', '')
            parts = [x.strip() for x in line.split('\t') if x.strip()]
            
            if len(parts) > 1 and not parts[1].replace('.', '').replace('-', '').isnumeric():
                parts.pop(1)
                
            if len(parts) > len(header): parts = parts[:len(header)]
            elif len(parts) < len(header): parts.extend([None] * (len(header) - len(parts)))
            data.append(parts)
            
        df = pd.DataFrame(data, columns=header)
        for col in df.columns:
            if col != 'Date':
                df[col] = df[col].astype(str).str.replace('%', '', regex=False)
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date'])
            df.set_index('Date', inplace=True)
            df.sort_index(ascending=True, inplace=True)
            return df
        return None
    except Exception as e:
        return None

# ================= 3. 大盘体检与打分模块 =================
def calculate_technical_indicators(df):
    """计算 MACD, RSI, 均线等技术指标"""
    df = df.copy()
    df['MA5'] = df['Close'].rolling(window=5).mean()
    df['MA20'] = df['Close'].rolling(window=20).mean()
    df['MA60'] = df['Close'].rolling(window=60).mean()
    
    exp1 = df['Close'].ewm(span=12, adjust=False).mean()
    exp2 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD_DIF'] = exp1 - exp2
    df['MACD_DEA'] = df['MACD_DIF'].ewm(span=9, adjust=False).mean()
    df['MACD_HIST'] = (df['MACD_DIF'] - df['MACD_DEA']) * 2
    
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI_14'] = 100 - (100 / (1 + rs))
    
    df['Daily_Return'] = df['Close'].pct_change()
    df['Volatility_20'] = df['Daily_Return'].rolling(window=20).std() * np.sqrt(252)
    return df

def diagnose_market_day(df, target_date):
    """针对指定日期进行量化诊断打分，返回(分数, 研判状态)"""
    print(f"\n" + "="*80)
    print(f" 🔍 大盘状态宏观诊断雷达 | 诊断日: {target_date}")
    print("="*80)
    
    if target_date not in df.index:
        available_dates = df.index[df.index <= pd.to_datetime(target_date)]
        if available_dates.empty: 
            print("[!] 该日期之前没有任何数据。")
            return None
        target_date = available_dates[-1].strftime('%Y-%m-%d')
        print(f"[*] 自动回退至最近交易日: {target_date}")

    idx = df.index.get_loc(target_date)
    if idx < 15:
        print(f"[!] 截止 {target_date} 数据量仅 {idx} 天，不足以计算 RSI(14) 等长线指标。")
        return None
        
    today = df.iloc[idx]
    yest = df.iloc[idx-1]
    
    score = 0  
    reasons = []

    # 1: 均线趋势
    if pd.notnull(today['MA60']) and today['Close'] > today['MA20'] and today['MA20'] > today['MA60']:
        score += 1
        reasons.append("🟢 [趋势] 价格站上20日线且多头排列 (+1)")
    elif pd.notnull(today['MA60']) and today['Close'] < today['MA20'] and today['MA20'] < today['MA60']:
        score -= 1
        reasons.append("🔴 [趋势] 价格跌破20日线且空头排列 (-1)")
    else:
        reasons.append("⚪ [趋势] 均线系统处于纠缠状态或长期数据不足 (0)")
        
    # 2: 量价关系
    vol_ma5 = df['Volume'].iloc[idx-5:idx].mean()
    if today['Daily_Return'] > 0 and today['Volume'] > vol_ma5:
        score += 1
        reasons.append("🟢 [量价] 放量上涨，资金承接良好 (+1)")
    elif today['Daily_Return'] > 0 and today['Volume'] < vol_ma5:
        score -= 1
        reasons.append("🔴 [预警] 缩量上涨 (量价背离)，顶部诱多风险 (-1)")
    elif today['Daily_Return'] < 0 and today['Volume'] > vol_ma5:
        lower_shadow = min(today['Open'], today['Close']) - today['Low']
        body = abs(today['Open'] - today['Close'])
        if lower_shadow > body * 2:
            score += 2
            reasons.append("🔥 [极值] 放量大跌但留长下影线，疑似恐慌盘涌出、底部承接 (+2)")
        else:
            score -= 1
            reasons.append("🔴 [量价] 放量下跌，主力资金坚决出逃 (-1)")

    # 3: 动量与背离
    if pd.notnull(today['RSI_14']):
        if today['RSI_14'] > 75:
            score -= 2
            reasons.append("🔴 [极值] RSI极度超买，短线见顶风险剧增 (-2)")
        elif today['RSI_14'] < 25:
            score += 2
            reasons.append("🟢 [极值] RSI极度超卖，随时可能触底反弹 (+2)")
        
    if today['Close'] < df['Close'].iloc[max(0, idx-10):idx].min() and today['MACD_HIST'] > yest['MACD_HIST']:
        score += 2
        reasons.append("🔥 [极值] 价格创新低但 MACD 绿柱缩短，底背离初现 (+2)")
    elif today['Close'] > df['Close'].iloc[max(0, idx-10):idx].max() and today['MACD_HIST'] < yest['MACD_HIST']:
        score -= 2
        reasons.append("💥 [极值] 价格创新高但 MACD 红柱缩短，顶背离初现 (-2)")

    # 状态研判规则
    if score >= 3:
        state = "🌟 【底部转向点 / 强反弹确立】 - 恐慌出清，建议进攻"
    elif score == 1 or score == 2:
        state = "🚀 【稳健上涨区间】 - 顺势而为"
    elif score == 0:
        state = "⚖️  【震荡无序区间】 - 动能不明"
    elif score == -1 or score == -2:
        state = "🧊 【阴跌下降区间】 - 趋势向下，建议防守"
    elif score <= -3:
        state = "⚠️ 【顶部转向点 / 极度危险】 - 建议清仓避险"
        
    print(f"📊 收盘点位: {today['Close']:.2f} | 涨跌幅: {today['Daily_Return']*100:.2f}%")
    print("【诊断明细】:")
    for r in reasons: print("  " + r)
    print(f"\n🎯 综合大盘得分: 【 {score} 】 -> {state}")
    
    return score # 关键修复：返回大盘分数给下一步个股使用

# ================= 4. 个股微观指标与共振打分模块 =================
def calculate_stock_micro_technicals(df):
    """计算个股微观形态指标"""
    df = df.copy()
    df['MA10'] = df['Close'].rolling(window=10).mean()
    df['MA30'] = df['Close'].rolling(window=30).mean()
    df['MA60'] = df['Close'].rolling(window=60).mean()
    df['Vol_MA5'] = df['Volume'].rolling(window=5).mean()
    
    df['BOLL_MID'] = df['Close'].rolling(window=20).mean()
    df['BOLL_STD'] = df['Close'].rolling(window=20).std()
    df['BOLL_UP'] = df['BOLL_MID'] + 2 * df['BOLL_STD']
    df['BOLL_DN'] = df['BOLL_MID'] - 2 * df['BOLL_STD']
    df['BOLL_WIDTH'] = df['BOLL_UP'] - df['BOLL_DN']
    return df

def score_stock_resonance(stock_name, df_stock, quant_metrics, target_date, market_score):
    if target_date not in df_stock.index:
        return None
        
    idx = df_stock.index.get_loc(target_date)
    if idx < 60:
        return {"股票名称": stock_name, "总分": 0, "是否通过强制筛选": False, "诊断明细": ["数据不足 60 天"]}
        
    today = df_stock.iloc[idx]
    yest = df_stock.iloc[idx-1]
    reasons = []
    
    # --- 评分 1：宏观因子匹配度 (自适应大盘) ---
    score1 = 0
    beta = quant_metrics.get('Beta', 1.0)
    alpha = quant_metrics.get('年化Alpha(%)', 0.0)
    up_cap = quant_metrics.get('上行捕获(%)', 100.0)
    dn_cap = quant_metrics.get('下行捕获(%)', 100.0)
    
    if market_score >= 1:
        score1 = (beta - 1.0) * 15 + (up_cap - 100) * 0.2 + alpha * 0.5
        reasons.append(f"因子匹配[进攻向]: Beta={beta:.2f}, 上行捕获={up_cap:.1f}%")
    elif market_score <= -1:
        score1 = (1.0 - beta) * 20 + (100 - dn_cap) * 0.3 + alpha * 0.5
        reasons.append(f"因子匹配[防守向]: Beta={beta:.2f}, 下行捕获={dn_cap:.1f}%")
    else:
        score1 = alpha * 1.0
        reasons.append(f"因子匹配[震荡向]: 纯看Alpha打分 ({alpha:.2f}%)")
        
    score1 = max(0, min(50, 25 + score1))
    
    # --- 评分 2：微观技术形态 (强制规则) ---
    score2 = 0
    is_valid = True
    
    dist_to_ma30 = today['Close'] - today['MA30']
    if 0 <= dist_to_ma30 <= 1.0:
        reasons.append("🟢 [强制通过] 股价精准回踩/贴合 MA30")
    else:
        reasons.append(f"🔴 [强制淘汰] 偏离 MA30 过多或跌破 (差值: {dist_to_ma30:.2f}元)")
        is_valid = False

    if today['Volume'] < today['Vol_MA5'] * 0.9:
        reasons.append("🟢 [强制通过] 显著缩量，抛压减轻")
    else:
        reasons.append("🔴 [强制淘汰] 未能有效缩量")
        is_valid = False

    if today['BOLL_MID'] > yest['BOLL_MID']:
        reasons.append("🟢 [强制通过] BOLL中轨保持多头向上")
    else:
        reasons.append("🔴 [强制淘汰] BOLL中轨向下或走平")
        is_valid = False

    if today['MA10'] > today['MA30'] and today['MA30'] > today['MA60']:
        reasons.append("🟢 [强制通过] 均线完美多头排列")
    else:
        reasons.append("🔴 [强制淘汰] 均线未多头排列")
        is_valid = False

    if is_valid:
        score2 += 30
        if today['Close'] > today['Open']:
            score2 += 10
            reasons.append("➕ [加分] 当日收红盘阳线 (+10分)")
        if today['BOLL_WIDTH'] < yest['BOLL_WIDTH']:
            score2 += 10
            reasons.append("➕ [加分] BOLL通道缩口变盘预警 (+10分)")

    total_score = score1 + score2 if is_valid else 0
    return {
        "股票名称": stock_name, "总分": total_score,
        "因子匹配分": score1, "是否通过强制筛选": is_valid, "诊断明细": reasons
    }

def run_stock_screener(target_date, market_score, all_stock_data_dict, global_quant_metrics):
    print("\n" + "="*80)
    print(f" 🎯 个股微观形态与宏观共振筛选池 (大盘基调: {market_score})")
    print("="*80)
    
    results = []
    for stock, df in all_stock_data_dict.items():
        df_tech = calculate_stock_micro_technicals(df)
        quant_features = global_quant_metrics.get(stock, {})
        res = score_stock_resonance(stock, df_tech, quant_features, target_date, market_score)
        if res: results.append(res)
            
    results = sorted(results, key=lambda x: x["总分"], reverse=True)
    for res in results:
        status_icon = "🏆 [形态过关 - 重点关注]" if res["是否通过强制筛选"] else "❌ [形态破位 - 过滤淘汰]"
        print(f"\n{status_icon} 【{res['股票名称']}】 | 综合评分: {res['总分']:.1f}")
        for r in res['诊断明细']: print("   ▶ " + r)


# ================= 5. 主执行入口 =================
if __name__ == "__main__":
    # 1. 预加载大盘与计算
    idx_df = robust_load_full_csv(os.path.join(DATA_DIR, INDEX_FILE))
    if idx_df is None:
        print("[!] 无法加载大盘数据，程序退出。")
        exit()
    idx_df_tech = calculate_technical_indicators(idx_df)
    
    # 2. 预加载个股
    all_stocks = {}
    for name, file in LOCAL_STOCKS.items():
        df_stk = robust_load_full_csv(os.path.join(DATA_DIR, file))
        if df_stk is not None:
            all_stocks[name] = df_stk
            
    # 3. 预计算个股的全局量化指标 (用于因子匹配度计算)
    global_metrics = {}
    idx_ret = idx_df['Close'].pct_change().dropna()
    for name, df_stk in all_stocks.items():
        stk_ret = df_stk['Close'].pct_change().dropna()
        align_df = pd.concat([idx_ret, stk_ret], axis=1, join='inner').dropna()
        if not align_df.empty:
            i_ret, s_ret = align_df.iloc[:, 0], align_df.iloc[:, 1]
            beta = s_ret.cov(i_ret) / i_ret.var() if i_ret.var() != 0 else 1.0
            alpha = (s_ret.mean() - beta * i_ret.mean()) * 252 * 100
            
            idx_up_mean = i_ret[i_ret > 0].mean()
            idx_dn_mean = i_ret[i_ret < 0].mean()
            global_metrics[name] = {
                "Beta": beta,
                "年化Alpha(%)": alpha,
                "上行捕获(%)": (s_ret[i_ret > 0].mean() / idx_up_mean * 100) if idx_up_mean else 100,
                "下行捕获(%)": (s_ret[i_ret < 0].mean() / idx_dn_mean * 100) if idx_dn_mean else 100
            }

    # 4. 执行多日期的穿越模拟测试
    # 你可以随时在下面修改日期，测试不同时间点的结果！
    target_dates_to_test = ["2026-05-21", "2026-03-24"]
    
    for dt in target_dates_to_test:
        # 第一步：诊断大盘，拿到宏观基准分
        m_score = diagnose_market_day(idx_df_tech, dt)
        
        # 第二步：如果大盘数据存在，立刻执行个股筛选
        if m_score is not None:
            run_stock_screener(dt, m_score, all_stocks, global_metrics)
        print("\n" + "*" * 80 + "\n")

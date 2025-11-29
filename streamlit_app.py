import streamlit as st
import akshare as ak
import pandas as pd
import requests
import pdfplumber
import io
from datetime import datetime, timedelta
from openai import OpenAI

# ================= 配置页面 =================
st.set_page_config(page_title="A股科技研报AI助手", page_icon="📈", layout="wide")

# ================= 核心功能函数 =================

# 1. 获取研报列表 (增加缓存，避免每次刷新都重新请求Akshare)
@st.cache_data(ttl=3600)  # 缓存1小时
def get_tech_reports_list():
    # 获取最近2天的研报，确保有数据
    start_date = (datetime.now() - timedelta(days=2)).strftime("%Y%m%d")
    end_date = datetime.now().strftime("%Y%m%d")
    
    try:
        df = ak.stock_report_layout_em(start_date=start_date, end_date=end_date)
    except Exception as e:
        return pd.DataFrame() # 返回空表

    # 筛选科技关键词
    tech_keywords = ['电子', '半导体', '计算机', '人工智能', '通信', '软件', '芯片', '算力', '大模型']
    
    # 确保字段存在（Akshare字段名可能会变，这里做容错处理）
    if 'industry' in df.columns and 'report_title' in df.columns:
        filtered_df = df[
            df['industry'].str.contains('|'.join(tech_keywords), na=False) |
            df['report_title'].str.contains('|'.join(tech_keywords), na=False)
        ]
        return filtered_df
    return df # 如果筛选失败返回原表

# 2. 解析PDF
def parse_pdf_from_url(url):
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        response = requests.get(url, headers=headers, timeout=10)
        f = io.BytesIO(response.content)
        text_content = ""
        with pdfplumber.open(f) as pdf:
            # 只读前3页，节省时间和Token
            max_pages = min(3, len(pdf.pages))
            for i in range(max_pages):
                page_text = pdf.pages[i].extract_text()
                if page_text:
                    text_content += page_text + "\n"
        return text_content
    except Exception as e:
        return None

# 3. LLM 总结
def get_ai_summary(text, api_key, base_url, model_name):
    if not text:
        return "⚠️ PDF解析失败，无法生成摘要。"
    
    client = OpenAI(api_key=api_key, base_url=base_url)
    
    prompt = f"""
    请对这份A股科技类研报进行简要总结。
    内容：{text[:6000]}
    
    请严格按以下Markdown格式输出：
    **核心观点**: (一句话总结)
    **关键指标**: (营收/净利预测、目标价)
    **主要逻辑**: (1. xxx; 2. xxx)
    **风险提示**: (简述)
    """
    
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"❌ AI调用失败: {str(e)}"

# ================= 网页界面布局 =================

st.title("🤖 A股科技研报 AI 每日速递")
st.markdown("自动抓取最新研报 -> PDF解析 -> 大模型提炼核心逻辑")

# --- 侧边栏设置 ---
with st.sidebar:
    st.header("⚙️ 设置")
    
    # 可以在这里换成 "gpt-4o" 或 "qwen-plus"
    api_provider = st.selectbox("选择模型厂商", ["DeepSeek", "Moonshot(Kimi)", "Aliyun(Qwen)"])
    
    # 默认配置（这里只是示例，根据你实际用的模型修改）
    if api_provider == "DeepSeek":
        base_url = "https://api.deepseek.com"
        model_name = "deepseek-chat"
    elif api_provider == "Moonshot(Kimi)":
        base_url = "https://api.moonshot.cn/v1"
        model_name = "moonshot-v1-8k"
    else:
        base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        model_name = "qwen-plus"

    api_key = st.text_input("输入 API Key", type="password", help="请输入对应的API Key")
    
    max_reports = st.slider("每次分析研报数量", 1, 10, 3)
    
    st.info("点击右侧按钮开始抓取并分析 👉")

# --- 主界面 ---

if st.button("🚀 刷新并获取最新研报解读", type="primary"):
    if not api_key:
        st.error("请先在左侧侧边栏输入 API Key！")
    else:
        with st.status("正在联网获取数据...", expanded=True) as status:
            
            # 1. 获取列表
            st.write("📡 正在连接交易所接口获取最新研报列表...")
            df_reports = get_tech_reports_list()
            
            if df_reports.empty:
                st.warning("这两天没有发现符合条件的科技类研报。")
                status.update(label="未获取到数据", state="error")
            else:
                st.write(f"✅ 获取成功！筛选出 {len(df_reports)} 份科技研报，准备分析前 {max_reports} 份...")
                
                # 选取前 N 条
                targets = df_reports.head(max_reports)
                
                # 进度条
                progress_bar = st.progress(0)
                
                for index, row in targets.iterrows():
                    current_progress = (index + 1) / max_reports
                    progress_bar.progress(current_progress)
                    
                    report_title = row['report_title']
                    stock_name = row['stock_name']
                    pdf_url = row['report_pdf_url']
                    
                    st.write(f"🕵️ 正在阅读: **{stock_name}** - {report_title}...")
                    
                    # 2. 解析PDF
                    pdf_text = parse_pdf_from_url(pdf_url)
                    
                    # 3. AI 总结
                    if pdf_text:
                        summary = get_ai_summary(pdf_text, api_key, base_url, model_name)
                        
                        # --- 展示结果 ---
                        with st.expander(f"📄 {stock_name}: {report_title}", expanded=True):
                            col1, col2 = st.columns([3, 1])
                            with col1:
                                st.markdown(summary)
                            with col2:
                                st.image("https://data.eastmoney.com/theme/2016/images/report_pdf.png", width=50)
                                st.link_button("下载/查看原文", pdf_url)
                    else:
                        st.error(f"{report_title} PDF下载失败")
                
                status.update(label="所有任务已完成！", state="complete")

# --- 底部展示原始数据表 ---
st.divider()
st.subheader("📋 今日研报原始列表")
if st.button("加载列表"):
    raw_df = get_tech_reports_list()
    if not raw_df.empty:
        # 展示简单字段
        display_cols = ['publish_date', 'stock_name', 'stock_code', 'report_title', 'org_name']
        # 确保字段存在
        cols = [c for c in display_cols if c in raw_df.columns]
        st.dataframe(raw_df[cols], use_container_width=True)

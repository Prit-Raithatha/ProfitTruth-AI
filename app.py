import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timezone

st.set_page_config(page_title="ProfitTruth AI",page_icon="🔎",layout="wide")
st.title("🔎 ProfitTruth AI")
st.caption("A multi-view earnings-quality research terminal for listed companies")
st.info("Live market and statement data are retrieved from Yahoo Finance via yfinance. Coverage, labels and reporting periods can vary. Verify every material figure against NSE/BSE filings and audited annual reports. Signals are prompts for investigation, not proof of fraud or investment advice.")

REQ=["Year","Revenue","PAT","CFO","Capex","Total_Assets","Receivables","Current_Assets","Current_Liabilities","Inventory","COGS","Depreciation","Total_Debt","Total_Liabilities","Equity"]

def fetch_data(symbol):
    import yfinance as yf
    t=yf.Ticker(symbol.strip().upper())
    inc,cf,bs=t.financials,t.cashflow,t.balance_sheet
    if inc is None or inc.empty or cf is None or cf.empty or bs is None or bs.empty:
        raise ValueError("Annual income statement, cash-flow statement and balance sheet are not all available.")
    def get(frame,labels,date):
        for label in labels:
            if label in frame.index:
                value=frame.loc[label,date]
                if pd.notna(value): return float(value)
        return np.nan
    dates=sorted(set(inc.columns)&set(cf.columns)&set(bs.columns))
    rows=[]
    for date in dates:
        rows.append({
        "Year":pd.Timestamp(date).year,
        "Revenue":get(inc,["Total Revenue","Operating Revenue"],date),
        "PAT":get(inc,["Net Income","Net Income Common Stockholders","Net Income Continuous Operations"],date),
        "CFO":get(cf,["Operating Cash Flow","Cash Flow From Continuing Operating Activities"],date),
        "Capex":abs(get(cf,["Capital Expenditure","Capital Expenditures"],date)),
        "Total_Assets":get(bs,["Total Assets"],date),
        "Receivables":get(bs,["Accounts Receivable","Net Receivables","Receivables"],date),
        "Current_Assets":get(bs,["Current Assets"],date),
        "Current_Liabilities":get(bs,["Current Liabilities"],date),
        "Inventory":get(bs,["Inventory"],date),
        "COGS":get(inc,["Cost Of Revenue","Cost of Revenue"],date),
        "Depreciation":abs(get(cf,["Depreciation And Amortization","Depreciation"],date)),
        "Total_Debt":get(bs,["Total Debt","Long Term Debt And Capital Lease Obligation"],date),
        "Total_Liabilities":get(bs,["Total Liabilities Net Minority Interest","Total Liabilities"],date),
        "Equity":get(bs,["Stockholders Equity","Total Equity Gross Minority Interest"],date),
        "Gross_Profit":get(inc,["Gross Profit","Gross Profit From Business"],date),"Operating_Income":get(inc,["Operating Income","Operating Income Loss","EBIT"],date),"Operating_Expenses":get(inc,["Operating Expense","Operating Expenses","Total Operating Expenses"],date),"Interest_Expense":abs(get(inc,["Interest Expense","Interest Expense Non Operating"],date)),"EBITDA":get(inc,["EBITDA"],date),"Cash":get(bs,["Cash And Cash Equivalents","Cash Cash Equivalents And Short Term Investments"],date),"Accounts_Payable":get(bs,["Accounts Payable","Payables And Accrued Expenses"],date)})
    df=pd.DataFrame(rows).sort_values("Year").reset_index(drop=True)
    # Provider labels differ by company. Derive gross profit only when revenue and COGS are both reported.
    df["Gross_Profit"]=df["Gross_Profit"].where(df["Gross_Profit"].notna(),df["Revenue"]-df["COGS"])
    # Use reported EBIT/operating income first; otherwise derive from gross profit less operating expenses.
    df["Operating_Income"]=df["Operating_Income"].where(df["Operating_Income"].notna(),df["Gross_Profit"]-df["Operating_Expenses"])
    df["Prior_Total_Assets"]=df["Total_Assets"].shift(1)
    df["Prior_Receivables"]=df["Receivables"].shift(1)
    df["Prior_Inventory"]=df["Inventory"].shift(1)
    df["Prior_Equity"]=df["Equity"].shift(1)
    df["Prior_Payables"]=df["Accounts_Payable"].shift(1)
    return t,df

def calculate(raw):
    d=raw.copy().sort_values("Year").reset_index(drop=True)
    for col in REQ[1:]+["Prior_Total_Assets","Prior_Receivables","Gross_Profit","Operating_Income","Operating_Expenses","Interest_Expense","EBITDA","Cash","Accounts_Payable","Prior_Inventory","Prior_Equity","Prior_Payables"]:
        if col not in d: d[col]=np.nan
        d[col]=pd.to_numeric(d[col],errors="coerce")
    def div(a,b): return np.where(pd.notna(b)&(b!=0),a/b,np.nan)
    d["FCF"]=d["CFO"]-d["Capex"]
    d["CFO_PAT"]=div(d["CFO"],d["PAT"])
    d["FCF_PAT"]=div(d["FCF"],d["PAT"])
    d["Sloan_TATA"]=div(d["PAT"]-d["CFO"],(d["Total_Assets"]+d["Prior_Total_Assets"])/2)
    d["Current_Ratio"]=div(d["Current_Assets"],d["Current_Liabilities"])
    d["OCF_CL"]=div(d["CFO"],d["Current_Liabilities"])
    d["Receivables_Growth"]=div(d["Receivables"]-d["Prior_Receivables"],d["Prior_Receivables"])
    d["Revenue_Growth"]=d["Revenue"].pct_change()
    d["Debt_Equity"]=div(d["Total_Debt"],d["Equity"])
    d["Liabilities_Assets"]=div(d["Total_Liabilities"],d["Total_Assets"])
    d["Asset_Turnover"]=div(d["Revenue"],(d["Total_Assets"]+d["Prior_Total_Assets"])/2)
    d["Gross_Margin"]=div(d["Gross_Profit"],d["Revenue"])
    d["Operating_Margin"]=div(d["Operating_Income"],d["Revenue"])
    d["Net_Margin"]=div(d["PAT"],d["Revenue"])
    d["ROA"]=div(d["PAT"],(d["Total_Assets"]+d["Prior_Total_Assets"])/2)
    d["ROE"]=div(d["PAT"],(d["Equity"]+d["Prior_Equity"])/2)
    d["Equity_Multiplier"]=div((d["Total_Assets"]+d["Prior_Total_Assets"])/2,(d["Equity"]+d["Prior_Equity"])/2)
    d["DuPont_ROE"]=d["Net_Margin"]*d["Asset_Turnover"]*d["Equity_Multiplier"]
    d["Quick_Ratio"]=div(d["Current_Assets"]-d["Inventory"],d["Current_Liabilities"])
    d["Cash_Ratio"]=div(d["Cash"],d["Current_Liabilities"])
    d["Debt_Assets"]=div(d["Total_Debt"],d["Total_Assets"])
    d["Debt_Capital"]=div(d["Total_Debt"],d["Total_Debt"]+d["Equity"])
    d["Interest_Coverage"]=div(d["Operating_Income"],d["Interest_Expense"])
    d["Inventory_Turnover"]=div(d["COGS"],(d["Inventory"]+d["Prior_Inventory"])/2)
    d["Days_Inventory"]=div(365,d["Inventory_Turnover"])
    d["Receivables_Turnover"]=div(d["Revenue"],(d["Receivables"]+d["Prior_Receivables"])/2)
    d["DSO"]=div(365,d["Receivables_Turnover"])
    d["Payables_Turnover"]=div(d["COGS"],(d["Accounts_Payable"]+d["Prior_Payables"])/2)
    d["DPO"]=div(365,d["Payables_Turnover"])
    d["Cash_Conversion_Cycle"]=d["DSO"]+d["Days_Inventory"]-d["DPO"]
    d["ROCE"]=div(d["Operating_Income"],d["Total_Assets"]-d["Current_Liabilities"])
    d["Revenue_Index"]=div(d["Revenue"],d["Revenue"].iloc[0])*100
    d["PAT_Index"]=div(d["PAT"],d["PAT"].iloc[0])*100
    return d

def score_row(r):
    components=[
    0 if pd.isna(r.CFO_PAT) else float(np.clip(r.CFO_PAT,0,1)*20),
    0 if pd.isna(r.FCF_PAT) else float(np.clip((r.FCF_PAT+.25)/1.25,0,1)*20),
    0 if pd.isna(r.Sloan_TATA) else float(np.clip((.20-r.Sloan_TATA)/.25,0,1)*20),
    10 if pd.isna(r.Receivables_Growth) or pd.isna(r.Revenue_Growth) else float(np.clip((.30-(r.Receivables_Growth-r.Revenue_Growth))/.60,0,1)*20),
    0 if pd.isna(r.OCF_CL) else float(np.clip(r.OCF_CL/.5,0,1)*20)]
    return round(sum(components),1),components

def alerts(r):
    out=[]
    if pd.notna(r.CFO_PAT) and r.CFO_PAT<.8: out.append(("Cash conversion","Operating cash flow is below 80% of net income. Examine working capital and non-cash items."))
    if pd.notna(r.Sloan_TATA) and r.Sloan_TATA>.10: out.append(("Accrual quality","Sloan/TATA exceeds 10%. Review accrual composition and multi-year trend; sector context matters."))
    if pd.notna(r.Receivables_Growth) and pd.notna(r.Revenue_Growth) and r.Receivables_Growth>r.Revenue_Growth+.10: out.append(("Receivables","Receivables growth is over 10 percentage points above revenue growth. Inspect ageing and collections."))
    if pd.notna(r.FCF) and r.FCF<0: out.append(("Free cash flow","FCF is negative. Determine whether this reflects growth capex or funding pressure."))
    if pd.notna(r.OCF_CL) and r.OCF_CL<.20: out.append(("Liquidity","Operating cash flow covers less than 20% of current liabilities. Review maturities and cash balances."))
    if pd.notna(r.Debt_Equity) and r.Debt_Equity>2: out.append(("Leverage","Debt/equity exceeds 2x. Review debt maturity, interest cost and sector norms."))
    return out

def fmt(x,kind="num"):
    if pd.isna(x): return "Not available"
    if kind=="pct": return f"{x:.1%}"
    if kind=="ratio": return f"{x:.2f}x"
    return f"{x:,.0f}"

def dashboard(raw,company,source,ticker=None,price=None):
    d=calculate(raw)
    if d.empty: st.error("No annual data available."); st.stop()
    r=d.iloc[-1]; score,parts=score_row(r); flags=alerts(r)
    missing=[x for x in ["Revenue","PAT","CFO","Capex","Total_Assets","Receivables","Current_Assets","Current_Liabilities"] if pd.isna(r[x])]
    st.markdown(f"**{company}** · {source} · Latest financial year: **{int(r.Year)}**")
    if missing: st.warning("Unavailable latest-year fields: "+", ".join(missing)+". Ratios and score may be incomplete.")
    k=st.columns(5)
    k[0].metric("ProfitTruth signal",f"{score:.0f}/100",help="Experimental, non-validated heuristic. Not a credit or investment rating.")
    k[1].metric("Revenue",fmt(r.Revenue))
    k[2].metric("PAT / net income",fmt(r.PAT))
    k[3].metric("CFO / PAT",fmt(r.CFO_PAT,"ratio"))
    k[4].metric("Free cash flow",fmt(r.FCF))
    st.caption("Financial amounts are displayed in the units/currency returned by the provider or supplied CSV. Check filings for scale and currency.")
    tabs=st.tabs(["Executive overview","Earnings quality","Profitability & DuPont","Efficiency & cash cycle","Working capital","Liquidity & leverage","Common-size & trends","Market context","Alerts & analyst brief","Data & methodology"])
    with tabs[0]:
        a,b=st.columns([1.5,1])
        with a:
            st.subheader("Profit vs cash generation")
            st.line_chart(d.set_index("Year")[["PAT","CFO","FCF"]],use_container_width=True)
        with b:
            st.subheader("Signal score composition")
            st.bar_chart(pd.DataFrame({"Points":parts},index=["CFO / PAT","FCF / PAT","Accruals","Receivables","Cash liquidity"]),use_container_width=True)
        st.subheader("Latest-year watchlist")
        if flags:
            for name,msg in flags: st.warning(f"**{name}:** {msg}")
        else: st.success("No configured threshold fired. This is not evidence of low risk.")
        st.subheader("Multi-year financial snapshot")
        st.dataframe(d[["Year","Revenue","PAT","CFO","FCF","CFO_PAT","Sloan_TATA","Current_Ratio","Debt_Equity"]],use_container_width=True,hide_index=True)
    with tabs[1]:
        st.subheader("Earnings quality and accruals")
        a,b=st.columns(2)
        with a: st.line_chart(d.set_index("Year")[["PAT","CFO"]],use_container_width=True)
        with b: st.line_chart(d.set_index("Year")[["CFO_PAT","FCF_PAT"]],use_container_width=True)
        st.metric("Latest Sloan / TATA",fmt(r.Sloan_TATA,"pct"))
        st.write("Sloan/TATA is calculated as (PAT − CFO) divided by average total assets. A higher positive value indicates a larger accrual component; interpretation requires accounting and industry context.")
        st.dataframe(d[["Year","PAT","CFO","FCF","CFO_PAT","FCF_PAT","Sloan_TATA"]],use_container_width=True,hide_index=True)
    with tabs[2]:
        st.subheader("Profitability and returns")
        q=st.columns(4)
        q[0].metric("Gross margin",fmt(r.Gross_Margin,"pct"))
        q[1].metric("Operating margin",fmt(r.Operating_Margin,"pct"))
        q[2].metric("Net margin",fmt(r.Net_Margin,"pct"))
        q[3].metric("ROE",fmt(r.ROE,"pct"))
        st.line_chart(d.set_index("Year")[["Gross_Margin","Operating_Margin","Net_Margin"]],use_container_width=True)
        st.subheader("ROA, ROE and ROCE")
        st.line_chart(d.set_index("Year")[["ROA","ROE","ROCE"]],use_container_width=True)
        st.subheader("Three-step DuPont")
        st.write("ROE = net profit margin × total asset turnover × equity multiplier.")
        st.dataframe(d[["Year","Net_Margin","Asset_Turnover","Equity_Multiplier","ROE","DuPont_ROE"]],use_container_width=True,hide_index=True)
    with tabs[3]:
        st.subheader("Efficiency and cash conversion cycle")
        q=st.columns(4)
        q[0].metric("Inventory turnover",fmt(r.Inventory_Turnover,"ratio"))
        q[1].metric("Days inventory",fmt(r.Days_Inventory))
        q[2].metric("Days sales outstanding",fmt(r.DSO))
        q[3].metric("Cash conversion cycle",fmt(r.Cash_Conversion_Cycle))
        st.line_chart(d.set_index("Year")[["Inventory_Turnover","Receivables_Turnover","Payables_Turnover"]],use_container_width=True)
        st.dataframe(d[["Year","Inventory_Turnover","Days_Inventory","Receivables_Turnover","DSO","Payables_Turnover","DPO","Cash_Conversion_Cycle"]],use_container_width=True,hide_index=True)
        st.caption("CCC = DSO + days inventory − DPO. COGS is used as a proxy for purchases when purchase data are unavailable.")
    with tabs[4]:
        st.subheader("Working-capital quality")
        a,b=st.columns(2)
        with a: st.line_chart(d.set_index("Year")[["Receivables","Inventory"]],use_container_width=True)
        with b: st.line_chart(d.set_index("Year")[["Receivables_Growth","Revenue_Growth"]],use_container_width=True)
        st.dataframe(d[["Year","Revenue","Receivables","Receivables_Growth","Revenue_Growth","Inventory","COGS"]],use_container_width=True,hide_index=True)
        st.write("Investigate receivables ageing, overdue balances, provisions, customer concentration and inventory obsolescence.")
    with tabs[5]:
        st.subheader("Liquidity and solvency")
        q=st.columns(3)
        q[0].metric("Quick ratio",fmt(r.Quick_Ratio,"ratio"))
        q[1].metric("Cash ratio",fmt(r.Cash_Ratio,"ratio"))
        q[2].metric("Interest coverage",fmt(r.Interest_Coverage,"ratio"))
        a,b=st.columns(2)
        with a: st.line_chart(d.set_index("Year")[["Current_Ratio","Quick_Ratio","Cash_Ratio"]],use_container_width=True)
        with b: st.line_chart(d.set_index("Year")[["Debt_Equity","Debt_Assets","Debt_Capital"]],use_container_width=True)
        st.dataframe(d[["Year","Current_Ratio","Quick_Ratio","Cash_Ratio","Debt_Equity","Debt_Assets","Debt_Capital","Interest_Coverage"]],use_container_width=True,hide_index=True)
    with tabs[6]:
        st.subheader("Common-size income statement")
        common=pd.DataFrame({"Gross profit":d["Gross_Profit"]/d["Revenue"],"Operating income":d["Operating_Income"]/d["Revenue"],"Net income":d["PAT"]/d["Revenue"]},index=d["Year"])
        st.dataframe(common.style.format("{:.1%}",na_rep="—"),use_container_width=True)
        st.subheader("Common-size balance sheet")
        common_bs=pd.DataFrame({"Receivables":d["Receivables"]/d["Total_Assets"],"Inventory":d["Inventory"]/d["Total_Assets"],"Current assets":d["Current_Assets"]/d["Total_Assets"],"Total liabilities":d["Total_Liabilities"]/d["Total_Assets"],"Equity":d["Equity"]/d["Total_Assets"]},index=d["Year"])
        st.dataframe(common_bs.style.format("{:.1%}",na_rep="—"),use_container_width=True)
        st.subheader("Horizontal trend index (first year = 100)")
        st.line_chart(d.set_index("Year")[["Revenue_Index","PAT_Index"]],use_container_width=True)
    with tabs[7]:
        st.subheader("Market context — separate from accounting score")
        if price is not None and not price.empty:
            st.line_chart(price[["Close"]],use_container_width=True)
            st.caption("Historical adjusted market price supplied by Yahoo Finance. It is not used in the ProfitTruth score.")
        else: st.info("Historical market prices are unavailable for this ticker.")
        if ticker is not None:
            try:
                info=ticker.get_info()
                fields=["marketCap","trailingPE","forwardPE","priceToBook","dividendYield","beta","sector","industry","currency"]
                st.json({x:info.get(x) for x in fields if info.get(x) is not None})
            except Exception: st.caption("Company profile and valuation fields were not returned.")
    with tabs[8]:
        st.subheader("Investigation alerts")
        if flags:
            for name,msg in flags: st.warning(f"**{name}:** {msg}")
        else: st.write("No preset alert threshold fired.")
        st.markdown("**Evidence checklist**")
        st.markdown("- Reconcile PAT and CFO to the audited cash-flow statement.\n- Inspect receivables ageing, overdue balances, provisions and related-party disclosures.\n- Compare capex additions with cash paid for property, plant and equipment.\n- Review auditor qualifications, contingent liabilities and accounting-policy changes.\n- Compare with peers in the same industry and examine several years.")
        brief="Act as an earnings-quality research assistant. Use only the table and alerts below. Do not allege fraud or recommend buying/selling. Explain patterns, give benign and adverse explanations, list filing checks and disclose missing data.\n\n"+d.to_string(index=False)+"\n\nAlerts: "+str(flags)
        with st.expander("AI analyst brief (copy into your preferred AI assistant)"):
            st.code(brief)
            st.download_button("Download analyst brief",brief.encode(),"profittruth_analyst_brief.txt")
    with tabs[9]:
        st.write("Live ticker data and market prices are retrieved from Yahoo Finance through yfinance, an unofficial interface. Yahoo Finance is an aggregator, not the legal filing source. Verify figures against exchange disclosures and audited annual reports.")
        st.write("Net Income is used as a PAT proxy when available. FCF = CFO − positive capex spend. Prior-year assets and receivables are derived from the preceding annual period.")
        st.write("The 0–100 score equally weights five heuristic indicators. It is not statistically validated, sector-adjusted, or a fraud detector. Missing fields remain unavailable; they are not silently imputed.")
        st.write("If source labels, consolidated/standalone basis or fiscal year differ from the annual report, reconcile before using the analysis.")
    st.download_button("Download calculated dataset (CSV)",d.to_csv(index=False).encode(),"profittruth_analysis.csv","text/csv")

st.sidebar.header("Company research")
mode=st.sidebar.radio("Select workspace",["Live listed company","Upload verified CSV","Demo data"])
if mode=="Live listed company":
    symbol=st.sidebar.text_input("Ticker","RELIANCE.NS",help="India examples: RELIANCE.NS, TCS.NS, INFY.NS, HDFCBANK.NS. BSE: .BO where available. US: AAPL, MSFT.")
    st.sidebar.caption("NSE tickers commonly end .NS; BSE tickers commonly end .BO.")
    if st.sidebar.button("Load / refresh company",type="primary"): st.cache_data.clear()
    try:
        with st.spinner("Fetching annual statements and market data…"):
            t,df=fetch_data(symbol)
            prices=t.history(period="1y",auto_adjust=True)
            try:
                info=t.get_info(); company=info.get("longName") or info.get("shortName") or symbol.upper()
            except Exception: company=symbol.upper()
        dashboard(df,company,f"Yahoo Finance · {symbol.upper()}",t,prices if not prices.empty else None)
    except Exception as e:
        st.error(f"Unable to load {symbol}: {e}")
        st.write("Check the symbol and exchange suffix. Coverage varies and Yahoo may rate-limit requests. Alternatively upload verified annual statement data.")
elif mode=="Upload verified CSV":
    st.write("Upload a completed annual-data CSV. Keep the same currency and units across every year. Include the required column headings from annual_data_template.csv.")
    file=st.sidebar.file_uploader("Financial data CSV",type=["csv"])
    if file is not None:
        raw=pd.read_csv(file); missing=[x for x in REQ if x not in raw.columns]
        if missing: st.error("Missing required columns: "+", ".join(missing))
        else: dashboard(raw,st.sidebar.text_input("Company name","Uploaded company"),"User-uploaded data")
    else: st.info("Upload a CSV to open the full set of dashboards.")
else:
    demo=pd.DataFrame([[2023,1000,90,105,55,900,130,360,220,115,560,38,180,420,480],[2024,1180,112,92,78,1010,175,410,270,145,660,42,220,490,520],[2025,1390,145,78,95,1180,245,455,330,185,770,48,280,590,590]],columns=REQ)
    demo["Prior_Total_Assets"]=[np.nan,900,1010]; demo["Prior_Receivables"]=[np.nan,130,175]
    st.warning("Synthetic demonstration data only. Do not treat these as real company figures.")
    dashboard(demo,"Illustrative company","Synthetic demo")

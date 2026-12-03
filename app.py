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
        "Gross_Profit":get(inc,["Gross Profit","Gross Profit From Business"],date),"Operating_Income":get(inc,["Operating Income","Operating Income Loss","EBIT"],date),"Operating_Expenses":get(inc,["Operating Expense","Operating Expenses","Total Operating Expenses"],date),"SGA":get(inc,["Selling General And Administration","Selling General Administrative","Selling And Marketing Expense"],date),"PPE":get(bs,["Net PPE","Property Plant And Equipment Net","Properties"],date),"Retained_Earnings":get(bs,["Retained Earnings"],date),"PBT":get(inc,["Pretax Income","Pretax Income","Income Before Tax"],date),"Interest_Expense":abs(get(inc,["Interest Expense","Interest Expense Non Operating"],date)),"EBITDA":get(inc,["EBITDA"],date),"Cash":get(bs,["Cash And Cash Equivalents","Cash Cash Equivalents And Short Term Investments"],date),"Accounts_Payable":get(bs,["Accounts Payable","Payables And Accrued Expenses"],date)})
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
    df["Prior_PPE"]=df["PPE"].shift(1)
    df["Prior_SGA"]=df["SGA"].shift(1)
    df["Prior_Total_Debt"]=df["Total_Debt"].shift(1)
    df["Prior_Gross_Profit"]=df["Gross_Profit"].shift(1)
    return t,df

def calculate(raw):
    d=raw.copy().sort_values("Year").reset_index(drop=True)
    for col in REQ[1:]+["Prior_Total_Assets","Prior_Receivables","Gross_Profit","Operating_Income","Operating_Expenses","SGA","PPE","Retained_Earnings","PBT","Interest_Expense","EBITDA","Cash","Accounts_Payable","Prior_Inventory","Prior_Equity","Prior_Payables","Prior_PPE","Prior_SGA","Prior_Total_Debt","Prior_Gross_Profit"]:
        if col not in d: d[col]=np.nan
        d[col]=pd.to_numeric(d[col],errors="coerce")
    def div(a,b): return np.where(pd.notna(b)&(b!=0),a/b,np.nan)
    d["FCF"]=d["CFO"]-d["Capex"]
    d["CCE"]=div(d["CFO"],d["EBITDA"])
    d["Working_Capital"]=d["Current_Assets"]-d["Current_Liabilities"]
    d["Working_Capital_Days"]=div(d["Working_Capital"],d["Revenue"])*365
    d["FFO_Proxy"]=d["PAT"]+d["Depreciation"]
    d["FFO_TL"]=div(d["FFO_Proxy"],d["Total_Liabilities"])
    d["ROIC"]=div(d["Operating_Income"]*(1-0.25),d["Equity"]+d["Total_Debt"]-d["Cash"])
    d["Prior_Invested_Capital"]=d["Prior_Equity"]+d["Prior_Total_Debt"]
    d["Invested_Capital"]=d["Equity"]+d["Total_Debt"]-d["Cash"]
    d["NOPAT"]=d["Operating_Income"]*(1-0.25)
    d["ROIIC"]=div(d["NOPAT"]-d["NOPAT"].shift(1),d["Invested_Capital"]-d["Invested_Capital"].shift(1))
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
    d["Modified_DuPont"]=d["Operating_Margin"]*div(d["PBT"],d["Operating_Income"])*div(d["PAT"],d["PBT"])*d["Asset_Turnover"]*d["Equity_Multiplier"]
    d["DSRI"]=div(div(d["Receivables"],d["Revenue"]),div(d["Prior_Receivables"],d["Revenue"].shift(1)))
    d["GMI"]=div(div(d["Prior_Gross_Profit"],d["Revenue"].shift(1)),div(d["Gross_Profit"],d["Revenue"]))
    d["AQI"]=div(1-div(d["Current_Assets"]+d["PPE"],d["Total_Assets"]),1-div(d["Current_Assets"].shift(1)+d["Prior_PPE"],d["Prior_Total_Assets"]))
    d["SGI"]=div(d["Revenue"],d["Revenue"].shift(1))
    d["DEPI"]=div(div(d["Depreciation"].shift(1),d["Depreciation"].shift(1)+d["Prior_PPE"]),div(d["Depreciation"],d["Depreciation"]+d["PPE"]))
    d["SGAI"]=div(div(d["SGA"],d["Revenue"]),div(d["Prior_SGA"],d["Revenue"].shift(1)))
    d["LVGI"]=div(div(d["Total_Debt"]+d["Total_Liabilities"]-d["Total_Debt"],d["Total_Assets"]),div(d["Prior_Total_Debt"]+(d["Total_Liabilities"].shift(1)-d["Prior_Total_Debt"]),d["Prior_Total_Assets"]))
    d["TATA"]=d["Sloan_TATA"]
    d["Beneish_M"]= -4.84+0.92*d["DSRI"]+0.528*d["GMI"]+0.404*d["AQI"]+0.892*d["SGI"]+0.115*d["DEPI"]-0.172*d["SGAI"]+4.679*d["TATA"]-0.327*d["LVGI"]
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
    tabs=st.tabs(["Executive overview","Earnings quality","Profitability & DuPont","Efficiency & cash cycle","Working capital","Liquidity & leverage","Market context","Peer Comparison","Liquidity Toolkit","Forensic score models","Project finance lab","Alerts & analyst brief","Data & methodology"])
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
        st.subheader("ROA, ROE, ROCE and ROIC")
        st.metric("ROIC (25% tax proxy)",fmt(r.ROIC,"pct"),help="NOPAT / (debt + equity − cash); uses a flat 25% tax proxy, not a company-specific effective tax rate.")
        st.line_chart(d.set_index("Year")[["ROA","ROE","ROCE"]],use_container_width=True)
        st.subheader("Three-step DuPont")
        st.write("ROE = net profit margin × total asset turnover × equity multiplier.")
        st.dataframe(d[["Year","Net_Margin","Asset_Turnover","Equity_Multiplier","ROE","DuPont_ROE","Modified_DuPont"]],use_container_width=True,hide_index=True)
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
                
    with tabs[7]:
        st.header("Peer Comparison")
        st.write(
            "Compare the selected company with competitors using "
            "financial statements, profitability, liquidity, leverage "
            "and efficiency ratios."
        )

        peer_input = st.text_input(
            "Enter competitor ticker symbols, separated by commas",
            placeholder="TATACONSUM.NS, VBL.NS, HINDUNILVR.NS",
            key="peer_comparison_tickers"
        )

        if st.button("Compare Companies", key="compare_peer_companies"):
            peer_symbols = list(dict.fromkeys(
                x.strip().upper()
                for x in peer_input.split(",")
                if x.strip()
            ))

            if not peer_symbols:
                st.warning("Please enter at least one competitor ticker.")
            else:
                peer_frames = []

                # Add the currently selected company
                selected_data = calculate(raw)
                selected_data = selected_data.copy()
                selected_data["Company"] = company
                peer_frames.append(selected_data)

                # Retrieve competitor financial data
                selected_symbol = (
                    getattr(ticker, "ticker", "").upper()
                    if ticker is not None else ""
                )

                for symbol in peer_symbols:
                    try:
                        if selected_symbol and symbol == selected_symbol:
                            continue
                        _, peer_raw = fetch_data(symbol)
                        peer_data = calculate(peer_raw).copy()
                        peer_data["Company"] = symbol
                        peer_frames.append(peer_data)
                    except Exception as e:
                        st.warning(
                            f"Could not retrieve data for {symbol}: {e}"
                        )

                if len(peer_frames) > 1:
                    common_years = set(
                        peer_frames[0]["Year"].dropna().astype(int)
                    )

                    for frame in peer_frames[1:]:
                        common_years &= set(
                            frame["Year"].dropna().astype(int)
                        )

                    if not common_years:
                        st.warning(
                            "No common financial year found. "
                            "The companies may have different reporting periods."
                        )
                    else:
                        comparison_year = max(common_years)
                        rows = []

                        for frame in peer_frames:
                            matching = frame[
                                frame["Year"] == comparison_year
                            ]

                            if not matching.empty:
                                rows.append(matching.iloc[-1])

                        comparison = pd.DataFrame(rows)

                        st.subheader(
                            f"Financial comparison — FY {comparison_year}"
                        )

                        metrics = {
                            "Revenue": "Revenue",
                            "Net Profit": "PAT",
                            "Operating Cash Flow": "CFO",
                            "Free Cash Flow": "FCF",
                            "Gross Margin": "Gross_Margin",
                            "Operating Margin": "Operating_Margin",
                            "Net Margin": "Net_Margin",
                            "ROE": "ROE",
                            "ROA": "ROA",
                            "Current Ratio": "Current_Ratio",
                            "Quick Ratio": "Quick_Ratio",
                            "Debt to Equity": "Debt_Equity",
                            "Interest Coverage": "Interest_Coverage",
                            "Inventory Turnover": "Inventory_Turnover",
                            "Receivables Turnover": "Receivables_Turnover",
                            "Cash Conversion Cycle": "Cash_Conversion_Cycle"
                        }

                        available = [
                            name for name, column in metrics.items()
                            if column in comparison.columns
                            and comparison[column].notna().any()
                        ]

                        if not available:
                            st.warning(
                                "No comparable financial metrics are available "
                                "for the selected companies."
                            )
                        else:
                            st.dataframe(
                                comparison[
                                    ["Company"] +
                                    [metrics[name] for name in available]
                                ].rename(
                                    columns={
                                        metrics[name]: name
                                        for name in available
                                    }
                                ),
                                use_container_width=True,
                                hide_index=True
                            )

                            st.subheader("Visual peer comparison")

                            selected_metric = st.selectbox(
                                "Select financial indicator",
                                available,
                                key="peer_comparison_metric"
                            )

                            selected_column = metrics[selected_metric]

                            chart_data = comparison.set_index("Company")[
                                [selected_column]
                            ].dropna()

                            if not chart_data.empty:
                                st.bar_chart(
                                    chart_data,
                                    use_container_width=True
                                )

                                st.metric(
                                    "Peer group average",
                                    round(
                                        chart_data[selected_column].mean(), 3
                                    )
                                )

                                st.metric(
                                    "Peer group median",
                                    round(
                                        chart_data[selected_column].median(), 3
                                    )
                                )

                            st.subheader("Peer ranking")

                            ranking = comparison[
                                ["Company", selected_column]
                            ].dropna().sort_values(
                                selected_column,
                                ascending=selected_metric in [
                                    "Debt to Equity",
                                    "Cash Conversion Cycle"
                                ]
                            )

                            ranking.insert(
                                0, "Rank", range(1, len(ranking) + 1)
                            )

                            st.dataframe(
                                ranking,
                                use_container_width=True,
                                hide_index=True
                            )

                            st.caption(
                                "Peer comparisons are screening tools. "
                                "Consider industry differences, reporting periods "
                                "and accounting policies before drawing conclusions."
                            )
                else:
                    st.warning("No competitor data could be loaded.")
        else:
            st.info(
                "Enter competitor tickers and click Compare Companies "
                "to generate the peer comparison."
            )

    with tabs[11]:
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
    with tabs[12]:
        st.write("Live ticker data and market prices are retrieved from Yahoo Finance through yfinance, an unofficial interface. Yahoo Finance is an aggregator, not the legal filing source. Verify figures against exchange disclosures and audited annual reports.")
        st.write("Net Income is used as a PAT proxy when available. FCF = CFO − positive capex spend. Prior-year assets and receivables are derived from the preceding annual period.")
        st.write("The 0–100 score equally weights five heuristic indicators. It is not statistically validated, sector-adjusted, or a fraud detector. Missing fields remain unavailable; they are not silently imputed.")
        st.write("If source labels, consolidated/standalone basis or fiscal year differ from the annual report, reconcile before using the analysis.")
    with tabs[8]:
        st.subheader("Liquidity Toolkit — lecture methods")
        st.caption("Weighted current ratio is a sensitivity analysis. Set recovery weights to reflect asset quality; it is not a universal standard.")
        cash_w=st.slider("Cash realisation weight",0.0,1.0,1.0,0.05)
        rec_w=st.slider("Receivables realisation weight",0.0,1.0,0.8,0.05)
        inv_w=st.slider("Inventory realisation weight",0.0,1.0,0.4,0.05)
        weighted=(r.Cash*cash_w+r.Receivables*rec_w+r.Inventory*inv_w)/r.Current_Liabilities if pd.notna(r.Current_Liabilities) and r.Current_Liabilities else np.nan
        q=st.columns(4)
        q[0].metric("Cash conversion efficiency",fmt(r.CCE,"pct"))
        q[1].metric("Working-capital days",fmt(r.Working_Capital_Days))
        q[2].metric("Weighted current ratio",fmt(weighted,"ratio"))
        q[3].metric("FFO / total liabilities (proxy)",fmt(r.FFO_TL,"pct"))
        st.write("CCE = CFO / EBITDA. Working-capital days = (Current assets − Current liabilities) / Revenue × 365.")
        st.write("FFO proxy = PAT + depreciation. A complete FFO calculation should also adjust for amortisation and non-operating gains/losses.")
        st.subheader("Defensive interval and cash runway inputs")
        st.caption("Annual statements do not reliably reveal monthly cash burn or cash expenses. Enter verified figures from management accounts or filings.")
        c1,c2=st.columns(2)
        with c1:
            annual_cash_exp=st.number_input("Annual cash operating expenses",min_value=0.0,value=0.0,step=1.0)
            available_liquid=st.number_input("Available defensive assets (cash + liquid securities + collectible receivables)",min_value=0.0,value=float(r.Cash) if pd.notna(r.Cash) else 0.0,step=1.0)
            dir_days=available_liquid/(annual_cash_exp/365) if annual_cash_exp>0 else np.nan
            st.metric("Defensive interval",fmt(dir_days)+" days" if pd.notna(dir_days) else "Enter expenses")
        with c2:
            monthly_in=st.number_input("Monthly cash collections",min_value=0.0,value=0.0,step=1.0)
            monthly_out=st.number_input("Monthly cash expenses",min_value=0.0,value=0.0,step=1.0)
            cash_balance=st.number_input("Available cash balance",min_value=0.0,value=float(r.Cash) if pd.notna(r.Cash) else 0.0,step=1.0)
            burn=monthly_out-monthly_in
            st.metric("Monthly net cash burn",fmt(max(burn,0)))
            st.metric("Cash runway",f"{cash_balance/burn:.1f} months" if burn>0 else "No net burn on entered assumptions")
        st.subheader("TACR — maturity matching")
        st.write("TACR requires the timing/maturity profile of cash inflows and current liabilities. It cannot be responsibly inferred from aggregate annual balance-sheet totals. Use the receivables ageing and liability maturity schedule before concluding.")
    with tabs[9]:
        st.subheader("Beneish M-Score — manipulation-risk screen")
        st.write("The lecture formula uses DSRI, GMI, AQI, SGI, DEPI, SGAI, TATA and LVGI. It is a screening model, not proof of manipulation, and the lecture notes caution against applying it to banks and insurers.")
        st.latex(r"M=-4.84+0.92DSRI+0.528GMI+0.404AQI+0.892SGI+0.115DEPI-0.172SGAI+4.679TATA-0.327LVGI")
        if pd.notna(r.Beneish_M):
            st.metric("Latest Beneish M-Score",f"{r.Beneish_M:.3f}")
            st.write("Lecture reference cutoff: above −2.22 indicates a higher manipulation-risk screen; below −2.22 indicates lower modelled risk. Interpret only if all inputs are present and comparable.")
        else:
            st.info("M-Score is unavailable because one or more required annual statement fields or prior-year comparatives are missing. Do not substitute zeros.")
        st.dataframe(d[["Year","DSRI","GMI","AQI","SGI","DEPI","SGAI","TATA","LVGI","Beneish_M"]],use_container_width=True,hide_index=True)
        st.subheader("Forensic evidence checklist")
        st.markdown("- Verify revenue with invoices, customer confirmations, GST records and bank collections.\n- Review subsidiary substance, related-party links and consolidation entries.\n- Trace funding source-to-use through bank statements; test for circular flows/round-tripping.\n- Review auditor opinion: unqualified, qualified, adverse or disclaimer.\n- Review one-time gains, expense classification shifts, capitalised costs and cash-flow classification.")
        st.warning("A statistical score cannot establish fraud. Confirm every alert against audited notes, exchange filings and independent evidence.")
    with tabs[10]:
        st.subheader("Project finance and debt-service calculator")
        st.caption("Enter project-level forecast figures. This is not calculated from historical company statements.")
        cfads=st.number_input("Annual CFADS",min_value=0.0,value=0.0,step=1.0)
        interest=st.number_input("Annual interest payment",min_value=0.0,value=0.0,step=1.0)
        principal=st.number_input("Annual principal repayment",min_value=0.0,value=0.0,step=1.0)
        required=st.number_input("Required DSCR",min_value=0.1,value=1.3,step=0.1)
        service=interest+principal
        dscr=cfads/service if service>0 else np.nan
        a,b,cx=st.columns(3)
        a.metric("DSCR",fmt(dscr,"ratio"))
        b.metric("Maximum debt service at target DSCR",fmt(cfads/required))
        b.caption("CFADS / required DSCR")
        cx.metric("Coverage status","Covered" if pd.notna(dscr) and dscr>=required else "Below target" if pd.notna(dscr) else "Enter debt service")
        st.write("DSCR = CFADS / (interest + principal). DSCR below 1.0 means CFADS does not cover scheduled debt service.")
        st.subheader("LLCR")
        npv_cfads=st.number_input("NPV of forecast CFADS over remaining loan life",min_value=0.0,value=0.0,step=1.0)
        outstanding=st.number_input("Outstanding project debt",min_value=0.0,value=0.0,step=1.0)
        llcr=npv_cfads/outstanding if outstanding>0 else np.nan
        st.metric("Loan Life Coverage Ratio",fmt(llcr,"ratio"))
        st.write("LLCR = NPV of forecast CFADS over loan life / outstanding debt. Above 1.0 indicates forecast cash coverage exceeds debt on this simplified basis.")
        st.subheader("Debt sizing illustration")
        tenor=st.number_input("Loan tenor (years)",min_value=1,value=5,step=1)
        rate=st.number_input("Annual interest rate",min_value=0.0,value=0.08,step=0.005,format="%.3f")
        max_service=cfads/required if required>0 else 0
        max_debt=max_service*tenor if rate==0 else max_service*(1-(1+rate)**(-tenor))/rate
        st.metric("Illustrative maximum level-payment debt",fmt(max_debt))
        st.caption("Simplified annuity illustration assuming constant annual CFADS, level annual debt service, fixed interest and no fees, reserves, balloon or sculpting. A bankable model requires period-by-period CFADS and a sculpted repayment schedule.")
    st.download_button("Download calculated dataset (CSV)",d.to_csv(index=False).encode(),"profittruth_analysis.csv","text/csv")

st.sidebar.header("Company research")
mode=st.sidebar.radio("Select workspace",["Live listed company","Upload verified CSV"])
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

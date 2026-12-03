import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="ProfitTruth AI", page_icon="🔎", layout="wide")
st.title("🔎 ProfitTruth AI")
st.caption("Earnings quality • Cash backing • Financial red flags")
st.info("Decision-support prototype. It identifies signals for investigation; it does not determine fraud or recommend buying/selling securities.")

REQUIRED = ["Year","Revenue","PAT","CFO","Capex","Total_Assets","Prior_Total_Assets","Receivables","Prior_Receivables","Current_Assets","Current_Liabilities","Inventory","COGS","Depreciation","Amortisation","Total_Debt","Total_Liabilities","Equity"]

demo = pd.DataFrame([
    [2023,1000,90,105,55,900,820,130,110,360,220,115,560,38,4,180,420,480],
    [2024,1180,112,92,78,1010,900,175,130,410,270,145,660,42,5,220,490,520],
    [2025,1390,145,78,95,1180,1010,245,175,455,330,185,770,48,6,280,590,590],
], columns=REQUIRED)

st.sidebar.header("Choose data")
mode=st.sidebar.radio("Data source",["Illustrative demo","Upload your own CSV"])
if mode=="Illustrative demo":
    df=demo.copy()
    st.warning("Illustrative synthetic data only. Replace it with verified figures from annual reports or other public filings before academic submission.")
else:
    f=st.sidebar.file_uploader("Upload annual financial data CSV",type=["csv"])
    if f is None:
        st.write("Upload a CSV using the template columns. A blank template is included with the project files.")
        st.stop()
    df=pd.read_csv(f)
    missing=[c for c in REQUIRED if c not in df.columns]
    if missing:
        st.error("Missing required columns: "+", ".join(missing))
        st.stop()

df=df.sort_values("Year").reset_index(drop=True)
for c in REQUIRED[1:]: df[c]=pd.to_numeric(df[c],errors="coerce")

def safe_div(a,b):
    return np.where((pd.notna(b)) & (b!=0),a/b,np.nan)

df["FCF"]=df["CFO"]-df["Capex"]
df["CFO_PAT"]=safe_div(df["CFO"],df["PAT"])
df["FCF_PAT"]=safe_div(df["FCF"],df["PAT"])
df["Sloan_TATA"]=safe_div(df["PAT"]-df["CFO"],(df["Total_Assets"]+df["Prior_Total_Assets"])/2)
df["Current_Ratio"]=safe_div(df["Current_Assets"],df["Current_Liabilities"])
df["OCF_CL"]=safe_div(df["CFO"],df["Current_Liabilities"])
df["Receivables_Growth"]=safe_div(df["Receivables"]-df["Prior_Receivables"],df["Prior_Receivables"])
df["Revenue_Growth"]=df["Revenue"].pct_change()
df["FFO"]=df["PAT"]+df["Depreciation"]+df["Amortisation"]
df["FFO_Debt"]=safe_div(df["FFO"],df["Total_Debt"])

def score_row(r):
    cash=0 if pd.isna(r["CFO_PAT"]) else float(np.clip(r["CFO_PAT"],0,1)*20)
    fcf=0 if pd.isna(r["FCF_PAT"]) else float(np.clip((r["FCF_PAT"]+0.25)/1.25,0,1)*20)
    accr=0 if pd.isna(r["Sloan_TATA"]) else float(np.clip((0.20-r["Sloan_TATA"])/0.25,0,1)*20)
    if pd.isna(r["Receivables_Growth"]) or pd.isna(r["Revenue_Growth"]): rec=10
    else: rec=float(np.clip((0.30-(r["Receivables_Growth"]-r["Revenue_Growth"]))/0.60,0,1)*20)
    liq=0 if pd.isna(r["OCF_CL"]) else float(np.clip(r["OCF_CL"]/0.5,0,1)*20)
    return round(cash+fcf+accr+rec+liq,1),[cash,fcf,accr,rec,liq]

latest=df.iloc[-1]
score,parts=score_row(latest)
c1,c2,c3,c4=st.columns(4)
c1.metric("ProfitTruth score",f"{score:.1f}/100")
c2.metric("CFO / PAT","N/A" if pd.isna(latest["CFO_PAT"]) else f"{latest['CFO_PAT']:.2f}x")
c3.metric("Sloan / TATA","N/A" if pd.isna(latest["Sloan_TATA"]) else f"{latest['Sloan_TATA']:.1%}")
c4.metric("Free cash flow","N/A" if pd.isna(latest["FCF"]) else f"{latest['FCF']:,.1f}")
if score>=75: st.success("Stronger cash-backing signals in this prototype score. Continue normal due diligence.")
elif score>=50: st.warning("Mixed signals. Review the component indicators and compare with peers.")
else: st.error("Several weak signals. Investigate the source data and underlying business before relying on reported earnings.")

st.subheader("Annual trend")
show=["Year","Revenue","PAT","CFO","FCF","CFO_PAT","FCF_PAT","Sloan_TATA","Receivables_Growth","Revenue_Growth","Current_Ratio","OCF_CL"]
st.dataframe(df[show].style.format({"CFO_PAT":"{:.2f}x","FCF_PAT":"{:.2f}x","Sloan_TATA":"{:.1%}","Receivables_Growth":"{:.1%}","Revenue_Growth":"{:.1%}","Current_Ratio":"{:.2f}x","OCF_CL":"{:.2f}x"}),use_container_width=True)
st.subheader("Cash conversion")
st.line_chart(df.set_index("Year")[["PAT","CFO","FCF"]])
st.subheader("Score components")
component_df=pd.DataFrame({"Component":["CFO/PAT","FCF/PAT","Accrual quality","Receivables vs sales","Operating cash liquidity"],"Points":parts}).set_index("Component")
st.bar_chart(component_df)

alerts=[]
if pd.notna(latest["CFO_PAT"]) and latest["CFO_PAT"]<0.8: alerts.append("Operating cash flow is below 80% of reported PAT in the latest year.")
if pd.notna(latest["Sloan_TATA"]) and latest["Sloan_TATA"]>0.10: alerts.append("Sloan/TATA ratio exceeds 10%; earnings may have a larger accrual component.")
if pd.notna(latest["Receivables_Growth"]) and pd.notna(latest["Revenue_Growth"]) and latest["Receivables_Growth"]>latest["Revenue_Growth"]+0.10: alerts.append("Receivables growth exceeds revenue growth by more than 10 percentage points.")
if pd.notna(latest["FCF"]) and latest["FCF"]<0: alerts.append("Free cash flow is negative; assess whether this reflects planned investment or cash strain.")
if pd.notna(latest["OCF_CL"]) and latest["OCF_CL"]<0.20: alerts.append("Operating cash flow covers less than 20% of current liabilities.")
st.subheader("Investigation alerts")
if alerts:
    for a in alerts: st.write("• "+a)
else: st.write("No alert threshold was triggered by the prototype rules. This is not proof of low risk.")

st.subheader("AI-assisted analyst note")
st.write("AI should receive the verified trend table and triggered alerts—not invent missing data. It should explain relationships, present alternative explanations, state uncertainty, and propose evidence to verify.")
prompt="""You are assisting a retail investor with preliminary earnings-quality research.\nUse only the financial data and alerts supplied below. Do not infer fraud or make a buy/sell recommendation.\n1) Explain whether PAT is supported by CFO and FCF.\n2) Connect accrual, receivables and liquidity signals.\n3) Give at least one benign explanation and one risk explanation for each major signal.\n4) List three specific checks to perform in annual reports or filings.\n5) State missing data and limitations.\nData:\n"""+df[show].to_string(index=False)+"\nAlerts:\n"+"\n".join(alerts)
with st.expander("Show reusable AI prompt"): st.code(prompt,language="text")
st.download_button("Download calculated analysis CSV",df.to_csv(index=False).encode("utf-8"),"profittruth_analysis.csv","text/csv")
st.caption("Score bands (prototype only): 75–100 stronger signals; 50–74 mixed; below 50 investigate. These bands are not statistically validated.")

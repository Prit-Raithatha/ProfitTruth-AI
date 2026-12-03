# ProfitTruth AI

AI-assisted earnings-quality and financial red-flag screening dashboard for retail investors.

## Run locally

Install dependencies from `requirements.txt`, then run `streamlit run app.py`.

## Deploy on Streamlit Community Cloud

1. Push these files to a GitHub repository.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Choose **New app**, select this repository, branch `main`, and file `app.py`.
4. Deploy. No secrets are required for the core prototype.

## Data

Use `annual_data_template.csv` for uploads. Keep monetary units consistent and record annual-report URLs/page references. The built-in demo is synthetic and illustrative, not real company data.

## Important limitations

ProfitTruth score thresholds are transparent classroom heuristics, not statistically validated. Signals are not proof of fraud and are not investment recommendations. The prototype is educational decision support, not an audit opinion or forensic finding.

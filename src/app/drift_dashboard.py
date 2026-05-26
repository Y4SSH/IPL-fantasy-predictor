import json
from pathlib import Path
import streamlit as st
import pandas as pd


def run():
    base = Path('.')
    rpt = base / 'eval_reports' / 'drift_report.json'
    if not rpt.exists():
        st.warning('No drift report found in eval_reports/drift_report.json')
        return
    data = json.loads(rpt.read_text())
    st.title('Drift Report')
    st.write('Baseline rows:', data.get('n_baseline'))
    st.write('Current rows:', data.get('n_current'))
    feats = data.get('features', {})
    df = pd.DataFrame([{'feature': k, **v} for k, v in feats.items()])
    st.dataframe(df)


if __name__ == '__main__':
    run()

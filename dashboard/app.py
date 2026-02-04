from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.api as sm
import streamlit as st


DATA_RAW = Path("data/raw/ethiopia_fi_unified_data.csv")
IMPACT_RAW = Path("data/raw/impact_links.csv")
ENRICHED = Path("data/processed/ethiopia_fi_unified_enriched.csv")


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(DATA_RAW, parse_dates=["observation_date", "period_start", "period_end", "collection_date"])
    imp = pd.read_csv(IMPACT_RAW, parse_dates=["observation_date", "period_start", "period_end", "collection_date"])
    return df, imp


@st.cache_data
def load_enriched() -> pd.DataFrame:
    if ENRICHED.exists():
        return pd.read_csv(ENRICHED, parse_dates=["observation_date", "period_start", "period_end", "collection_date"])
    df, _ = load_data()
    return df


def compute_access_forecast(enriched: pd.DataFrame, impact: pd.DataFrame, scenario_mult: float) -> pd.DataFrame:
    obs = enriched[enriched["record_type"] == "observation"].copy()
    acc = obs[(obs["indicator_code"] == "ACC_OWNERSHIP") & (obs["gender"] == "all")].dropna(
        subset=["value_numeric", "observation_date"]
    )
    acc = acc.sort_values("observation_date")
    acc["year"] = acc["observation_date"].dt.year
    acc["t"] = acc["year"] - acc["year"].min()

    X = sm.add_constant(acc[["t"]])
    y = acc["value_numeric"].astype(float)
    model = sm.OLS(y, X).fit()

    forecast_years = np.array([2025, 2026, 2027])
    base = pd.DataFrame({"year": forecast_years})
    base["t"] = base["year"] - int(acc["year"].min())
    pred = model.get_prediction(sm.add_constant(base[["t"]])).summary_frame(alpha=0.05)
    out = base.join(pred[["mean", "obs_ci_lower", "obs_ci_upper"]]).rename(
        columns={"mean": "baseline", "obs_ci_lower": "low", "obs_ci_upper": "high"}
    )

    events = enriched[enriched["record_type"] == "event"][["record_id", "indicator", "observation_date"]].rename(
        columns={"record_id": "event_id", "indicator": "event_name", "observation_date": "event_date"}
    )
    links = impact[(impact["pillar"] == "ACCESS") & (impact["related_indicator"] == "ACC_OWNERSHIP")].copy()
    links = links.rename(columns={"parent_id": "event_id"}).merge(events, on="event_id", how="left")

    def active(event_date: pd.Timestamp, lag_months: float | int | None, year: int) -> bool:
        if pd.isna(event_date):
            return False
        lag = int(lag_months) if pd.notna(lag_months) else 0
        eff = (pd.to_datetime(event_date) + pd.DateOffset(months=lag)).date()
        return year >= eff.year

    adj = []
    for y in out["year"].astype(int).tolist():
        s = 0.0
        for _, r in links.iterrows():
            if active(r.get("event_date"), r.get("lag_months"), y):
                est = float(r.get("impact_estimate")) if pd.notna(r.get("impact_estimate")) else 0.0
                s += scenario_mult * est
        adj.append(s)

    out["event_adj_pp"] = adj
    out["forecast"] = out["baseline"] + out["event_adj_pp"]
    out["low"] = out["low"] + 0.5 * out["event_adj_pp"]
    out["high"] = out["high"] + 1.5 * out["event_adj_pp"]
    return out


def compute_usage_forecast(enriched: pd.DataFrame, assumed_pp_per_year: float) -> pd.DataFrame:
    obs = enriched[enriched["record_type"] == "observation"].copy()
    pay = obs[(obs["indicator_code"] == "USG_DIGITAL_PAYMENT") & (obs["gender"] == "all")].dropna(
        subset=["value_numeric", "observation_date"]
    )
    if len(pay) == 0:
        anchor_year, anchor_value = 2024, 35.0
    else:
        pay = pay.sort_values("observation_date")
        anchor_year = int(pay["observation_date"].dt.year.iloc[-1])
        anchor_value = float(pay["value_numeric"].iloc[-1])

    forecast_years = [2025, 2026, 2027]
    rows = []
    for y in forecast_years:
        steps = y - anchor_year
        mean = float(np.clip(anchor_value + assumed_pp_per_year * steps, 0.0, 100.0))
        low = float(np.clip(mean - (8.0 + 1.5 * steps), 0.0, 100.0))
        high = float(np.clip(mean + (8.0 + 2.0 * steps), 0.0, 100.0))
        rows.append({"year": y, "forecast": mean, "low": low, "high": high})
    return pd.DataFrame(rows)


def main() -> None:
    st.set_page_config(page_title="Ethiopia FI Forecast", layout="wide")
    st.title("Forecasting Financial Inclusion in Ethiopia")

    if not DATA_RAW.exists() or not IMPACT_RAW.exists():
        st.warning("Raw CSVs not found. Run `python -m src.fi_forecast.export_raw` from the project root first.")
        st.stop()

    df, imp = load_data()
    enriched = load_enriched()

    st.sidebar.header("Navigation")
    page = st.sidebar.radio(
        "Page",
        ["Overview", "Trends", "Forecasts", "Inclusion Projections", "Data & Impact Links"],
        index=0,
    )

    if page == "Overview":
        st.subheader("Key metrics")
        obs = enriched[enriched["record_type"] == "observation"].copy()

        def latest_value(code: str) -> float | None:
            s = obs[(obs["indicator_code"] == code) & (obs["gender"] == "all")].dropna(
                subset=["observation_date", "value_numeric"]
            )
            if len(s) == 0:
                return None
            s = s.sort_values("observation_date")
            return float(s["value_numeric"].iloc[-1])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Account ownership (latest, %)", latest_value("ACC_OWNERSHIP"))
        m2.metric("Digital payment adoption (latest, %)", latest_value("USG_DIGITAL_PAYMENT"))
        m3.metric("P2P/ATM crossover ratio", latest_value("USG_CROSSOVER"))
        m4.metric("Telebirr users (latest)", latest_value("USG_TELEBIRR_USERS"))

        st.subheader("Quick view: Access vs Usage (latest points)")
        quick = obs[obs["indicator_code"].isin(["ACC_OWNERSHIP", "USG_DIGITAL_PAYMENT"])].dropna(
            subset=["observation_date", "value_numeric"]
        )
        fig = px.scatter(
            quick,
            x="observation_date",
            y="value_numeric",
            color="indicator_code",
            title="Survey-based key indicators (points)",
            hover_data=["source_name", "confidence"],
        )
        st.plotly_chart(fig, use_container_width=True)

    elif page == "Trends":
        obs = enriched[enriched["record_type"] == "observation"].copy()
        st.subheader("Interactive time series")
        min_d, max_d = obs["observation_date"].min(), obs["observation_date"].max()
        d1, d2 = st.slider("Date range", min_value=min_d, max_value=max_d, value=(min_d, max_d))
        obs = obs[(obs["observation_date"] >= d1) & (obs["observation_date"] <= d2)].copy()

        pillars = sorted(obs["pillar"].dropna().unique().tolist())
        pillar = st.selectbox("Pillar", pillars, index=0 if pillars else 0)
        obs = obs[obs["pillar"] == pillar] if pillar else obs

        indicators = sorted(obs["indicator_code"].dropna().unique().tolist())
        ind = st.selectbox("Indicator", indicators, index=0 if indicators else 0)
        sub = obs[obs["indicator_code"] == ind].sort_values("observation_date")

        fig = px.line(
            sub,
            x="observation_date",
            y="value_numeric",
            color="gender",
            markers=True,
            title=f"{ind} over time",
            hover_data=["indicator", "source_name", "confidence", "unit"],
        )
        st.plotly_chart(fig, use_container_width=True)

    elif page == "Forecasts":
        st.subheader("Forecast controls")
        model_choice = st.radio("ACCESS model", ["Baseline trend only", "Trend + event priors"], horizontal=True)
        scenario = st.selectbox("Scenario", ["pessimistic", "base", "optimistic"], index=1)
        mult = {"pessimistic": 0.25, "base": 0.5, "optimistic": 1.0}[scenario]
        if model_choice == "Baseline trend only":
            mult = 0.0

        usage_pp = st.slider("USAGE assumed increase (pp/year)", min_value=2.0, max_value=12.0, value=6.0, step=0.5)

        access_fc = compute_access_forecast(enriched, imp, scenario_mult=mult)
        usage_fc = compute_usage_forecast(enriched, assumed_pp_per_year=float(usage_pp))

        c1, c2 = st.columns(2)
        with c1:
            fig = px.line(access_fc, x="year", y="forecast", markers=True, title="ACCESS forecast")
            fig.add_traces(
                [
                    go.Scatter(x=access_fc["year"], y=access_fc["low"], mode="lines", line=dict(width=0), showlegend=False),
                    go.Scatter(
                        x=access_fc["year"],
                        y=access_fc["high"],
                        mode="lines",
                        fill="tonexty",
                        line=dict(width=0),
                        opacity=0.2,
                        name="uncertainty",
                    ),
                ]
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(access_fc, use_container_width=True)

        with c2:
            fig = px.line(usage_fc, x="year", y="forecast", markers=True, title="USAGE forecast")
            fig.add_traces(
                [
                    go.Scatter(x=usage_fc["year"], y=usage_fc["low"], mode="lines", line=dict(width=0), showlegend=False),
                    go.Scatter(
                        x=usage_fc["year"],
                        y=usage_fc["high"],
                        mode="lines",
                        fill="tonexty",
                        line=dict(width=0),
                        opacity=0.2,
                        name="uncertainty",
                    ),
                ]
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(usage_fc, use_container_width=True)

        st.download_button(
            "Download forecasts (CSV)",
            data=pd.concat(
                [
                    access_fc.assign(metric="ACCESS_ACC_OWNERSHIP"),
                    usage_fc.assign(metric="USAGE_DIGITAL_PAYMENT"),
                ],
                ignore_index=True,
            )
            .to_csv(index=False)
            .encode("utf-8"),
            file_name="ethiopia_fi_forecasts.csv",
            mime="text/csv",
        )

    elif page == "Inclusion Projections":
        st.subheader("Progress toward targets")
        obs = enriched[(enriched["record_type"] == "observation") & (enriched["indicator_code"] == "ACC_OWNERSHIP")].copy()
        obs = obs[obs["gender"] == "all"].dropna(subset=["observation_date", "value_numeric"]).sort_values("observation_date")

        target = enriched[(enriched["record_type"] == "target") & (enriched["pillar"] == "ACCESS")].copy()
        target = target.dropna(subset=["observation_date", "value_numeric"]).sort_values("observation_date")

        fig = px.line(obs, x="observation_date", y="value_numeric", markers=True, title="Account ownership vs targets")
        for _, r in target.iterrows():
            fig.add_hline(y=float(r["value_numeric"]), line_dash="dot", opacity=0.4)
        st.plotly_chart(fig, use_container_width=True)

    else:  # Data & Impact Links
        st.subheader("Event timeline")
        events = enriched[enriched["record_type"] == "event"].copy().sort_values("observation_date")
        fig2 = px.scatter(
            events,
            x="observation_date",
            y="category",
            hover_data=["record_id", "indicator"],
            title="Cataloged events",
        )
        st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Impact links (table)")
        st.dataframe(
            imp[
                ["parent_id", "pillar", "related_indicator", "impact_direction", "impact_estimate", "lag_months", "confidence"]
            ]
            .sort_values(["pillar", "parent_id"])
            .reset_index(drop=True),
            use_container_width=True,
        )

        st.subheader("Download data")
        record_types = st.multiselect(
            "record_type",
            sorted(enriched["record_type"].dropna().unique().tolist()),
            default=["observation", "event", "target"],
        )
        dff = enriched[enriched["record_type"].isin(record_types)].copy()
        st.download_button(
            "Download filtered data (CSV)",
            data=dff.to_csv(index=False).encode("utf-8"),
            file_name="ethiopia_fi_filtered.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.api as sm
import streamlit as st


DATA_RAW = Path("data/raw/ethiopia_fi_unified_data.csv")
IMPACT_RAW = Path("data/raw/impact_links.csv")
ENRICHED = Path("data/processed/ethiopia_fi_unified_enriched.csv")


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(DATA_RAW, parse_dates=["observation_date", "period_start", "period_end", "collection_date"])
    imp = pd.read_csv(IMPACT_RAW, parse_dates=["observation_date", "period_start", "period_end", "collection_date"])
    return df, imp


@st.cache_data
def load_enriched() -> pd.DataFrame:
    if ENRICHED.exists():
        return pd.read_csv(ENRICHED, parse_dates=["observation_date", "period_start", "period_end", "collection_date"])
    df, _ = load_data()
    return df


def compute_access_forecast(enriched: pd.DataFrame, impact: pd.DataFrame, scenario_mult: float) -> pd.DataFrame:
    obs = enriched[enriched["record_type"] == "observation"].copy()
    acc = obs[(obs["indicator_code"] == "ACC_OWNERSHIP") & (obs["gender"] == "all")].dropna(
        subset=["value_numeric", "observation_date"]
    )
    acc = acc.sort_values("observation_date")
    acc["year"] = acc["observation_date"].dt.year
    acc["t"] = acc["year"] - acc["year"].min()

    X = sm.add_constant(acc[["t"]])
    y = acc["value_numeric"].astype(float)
    model = sm.OLS(y, X).fit()

    forecast_years = np.array([2025, 2026, 2027])
    base = pd.DataFrame({"year": forecast_years})
    base["t"] = base["year"] - int(acc["year"].min())
    pred = model.get_prediction(sm.add_constant(base[["t"]])).summary_frame(alpha=0.05)
    out = base.join(pred[["mean", "obs_ci_lower", "obs_ci_upper"]]).rename(
        columns={"mean": "baseline", "obs_ci_lower": "low", "obs_ci_upper": "high"}
    )

    events = enriched[enriched["record_type"] == "event"][["record_id", "indicator", "observation_date"]].rename(
        columns={"record_id": "event_id", "indicator": "event_name", "observation_date": "event_date"}
    )
    links = impact[(impact["pillar"] == "ACCESS") & (impact["related_indicator"] == "ACC_OWNERSHIP")].copy()
    links = links.rename(columns={"parent_id": "event_id"}).merge(events, on="event_id", how="left")

    def active(event_date: pd.Timestamp, lag_months: float | int | None, year: int) -> bool:
        if pd.isna(event_date):
            return False
        lag = int(lag_months) if pd.notna(lag_months) else 0
        eff = (pd.to_datetime(event_date) + pd.DateOffset(months=lag)).date()
        return year >= eff.year

    adj = []
    for y in out["year"].astype(int).tolist():
        s = 0.0
        for _, r in links.iterrows():
            if active(r.get("event_date"), r.get("lag_months"), y):
                est = float(r.get("impact_estimate")) if pd.notna(r.get("impact_estimate")) else 0.0
                s += scenario_mult * est
        adj.append(s)

    out["event_adj_pp"] = adj
    out["forecast"] = out["baseline"] + out["event_adj_pp"]
    # widen uncertainty for event uncertainty
    out["low"] = out["low"] + 0.5 * out["event_adj_pp"]
    out["high"] = out["high"] + 1.5 * out["event_adj_pp"]
    return out


def compute_usage_forecast(enriched: pd.DataFrame, assumed_pp_per_year: float) -> pd.DataFrame:
    obs = enriched[enriched["record_type"] == "observation"].copy()
    pay = obs[(obs["indicator_code"] == "USG_DIGITAL_PAYMENT") & (obs["gender"] == "all")].dropna(
        subset=["value_numeric", "observation_date"]
    )
    if len(pay) == 0:
        anchor_year, anchor_value = 2024, 35.0
    else:
        pay = pay.sort_values("observation_date")
        anchor_year = int(pay["observation_date"].dt.year.iloc[-1])
        anchor_value = float(pay["value_numeric"].iloc[-1])

    forecast_years = [2025, 2026, 2027]
    rows = []
    for y in forecast_years:
        steps = y - anchor_year
        mean = float(np.clip(anchor_value + assumed_pp_per_year * steps, 0.0, 100.0))
        low = float(np.clip(mean - (8.0 + 1.5 * steps), 0.0, 100.0))
        high = float(np.clip(mean + (8.0 + 2.0 * steps), 0.0, 100.0))
        rows.append({"year": y, "forecast": mean, "low": low, "high": high})
    return pd.DataFrame(rows)


def main() -> None:
    st.set_page_config(page_title="Ethiopia FI Forecast", layout="wide")
    st.title("Forecasting Financial Inclusion in Ethiopia")

    if not DATA_RAW.exists() or not IMPACT_RAW.exists():
        st.warning(
            "Raw CSVs not found. Run `python -m src.fi_forecast.export_raw` from the project root first."
        )
        st.stop()

    df, imp = load_data()
    enriched = load_enriched()

    st.sidebar.header("Navigation")
    page = st.sidebar.radio(
        "Page",
        ["Overview", "Trends", "Forecasts", "Inclusion Projections", "Data & Impact Links"],
        index=0,
    )

    if page == "Overview":
        st.subheader("Key metrics")
        obs = enriched[enriched["record_type"] == "observation"].copy()

        def latest_value(code: str) -> float | None:
            s = obs[(obs["indicator_code"] == code) & (obs["gender"] == "all")].dropna(
                subset=["observation_date", "value_numeric"]
            )
            if len(s) == 0:
                return None
            s = s.sort_values("observation_date")
            return float(s["value_numeric"].iloc[-1])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Account ownership (latest, %)", latest_value("ACC_OWNERSHIP"))
        m2.metric("Digital payment adoption (latest, %)", latest_value("USG_DIGITAL_PAYMENT"))
        m3.metric("P2P/ATM crossover ratio", latest_value("USG_CROSSOVER"))
        m4.metric("Telebirr users (latest)", latest_value("USG_TELEBIRR_USERS"))

        st.subheader("Growth highlights")
        p2p = obs[obs["indicator_code"] == "USG_P2P_COUNT"].dropna(subset=["observation_date", "value_numeric"]).copy()
        p2p["year"] = p2p["observation_date"].dt.year
        p2p = p2p.sort_values("year")
        if set([2024, 2025]).issubset(set(p2p["year"].unique().tolist())):
            v24 = float(p2p[p2p["year"] == 2024]["value_numeric"].iloc[0])
            v25 = float(p2p[p2p["year"] == 2025]["value_numeric"].iloc[0])
            yoy = (v25 / v24) - 1.0
            st.write(f"- **P2P transaction count YoY (2024→2025)**: {yoy:.0%}")
        else:
            st.write("- **P2P transaction count YoY (2024→2025)**: not available")

        st.subheader("Quick view: Access vs Usage (latest points)")
        quick = obs[obs["indicator_code"].isin(["ACC_OWNERSHIP", "USG_DIGITAL_PAYMENT"])].dropna(
            subset=["observation_date", "value_numeric"]
        )
        fig = px.scatter(
            quick,
            x="observation_date",
            y="value_numeric",
            color="indicator_code",
            title="Survey-based key indicators (points)",
            hover_data=["source_name", "confidence"],
        )
        st.plotly_chart(fig, use_container_width=True)

    elif page == "Trends":
        obs = enriched[enriched["record_type"] == "observation"].copy()
        st.subheader("Interactive time series")
        min_d, max_d = obs["observation_date"].min(), obs["observation_date"].max()
        d1, d2 = st.slider("Date range", min_value=min_d, max_value=max_d, value=(min_d, max_d))
        obs = obs[(obs["observation_date"] >= d1) & (obs["observation_date"] <= d2)].copy()

        pillars = sorted(obs["pillar"].dropna().unique().tolist())
        pillar = st.selectbox("Pillar", pillars, index=0 if pillars else 0)
        obs = obs[obs["pillar"] == pillar] if pillar else obs

        indicators = sorted(obs["indicator_code"].dropna().unique().tolist())
        ind = st.selectbox("Indicator", indicators, index=0 if indicators else 0)
        sub = obs[obs["indicator_code"] == ind].sort_values("observation_date")

        fig = px.line(
            sub,
            x="observation_date",
            y="value_numeric",
            color="gender",
            markers=True,
            title=f"{ind} over time",
            hover_data=["indicator", "source_name", "confidence", "unit"],
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Coverage heatmap (presence by year)")
        obs2 = enriched[enriched["record_type"] == "observation"].copy()
        obs2["year"] = obs2["observation_date"].dt.year
        coverage = (
            obs2.dropna(subset=["indicator_code", "year"])
            .assign(present=1)
            .pivot_table(index="indicator_code", columns="year", values="present", aggfunc="max", fill_value=0)
            .sort_index()
        )
        fig2 = px.imshow(coverage, aspect="auto", color_continuous_scale="Blues", title="Indicator coverage by year")
        fig2.update_layout(height=550)
        st.plotly_chart(fig2, use_container_width=True)

    elif page == "Forecasts":
        st.subheader("Forecast controls")
        model_choice = st.radio("ACCESS model", ["Baseline trend only", "Trend + event priors"], horizontal=True)
        scenario = st.selectbox("Scenario", ["pessimistic", "base", "optimistic"], index=1)
        mult = {"pessimistic": 0.25, "base": 0.5, "optimistic": 1.0}[scenario]
        if model_choice == "Baseline trend only":
            mult = 0.0

        usage_pp = st.slider("USAGE assumed increase (pp/year)", min_value=2.0, max_value=12.0, value=6.0, step=0.5)

        access_fc = compute_access_forecast(enriched, imp, scenario_mult=mult)
        usage_fc = compute_usage_forecast(enriched, assumed_pp_per_year=float(usage_pp))

        c1, c2 = st.columns(2)
        with c1:
            fig = px.line(access_fc, x="year", y="forecast", markers=True, title="ACCESS: Account ownership forecast")
            fig.add_traces(
                [
                    go.Scatter(x=access_fc["year"], y=access_fc["low"], mode="lines", line=dict(width=0), showlegend=False),
                    go.Scatter(
                        x=access_fc["year"],
                        y=access_fc["high"],
                        mode="lines",
                        fill="tonexty",
                        line=dict(width=0),
                        opacity=0.2,
                        name="uncertainty",
                    ),
                ]
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(access_fc, use_container_width=True)

        with c2:
            fig = px.line(usage_fc, x="year", y="forecast", markers=True, title="USAGE: Digital payment adoption forecast")
            fig.add_traces(
                [
                    go.Scatter(x=usage_fc["year"], y=usage_fc["low"], mode="lines", line=dict(width=0), showlegend=False),
                    go.Scatter(
                        x=usage_fc["year"],
                        y=usage_fc["high"],
                        mode="lines",
                        fill="tonexty",
                        line=dict(width=0),
                        opacity=0.2,
                        name="uncertainty",
                    ),
                ]
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(usage_fc, use_container_width=True)

        st.download_button(
            "Download forecasts (CSV)",
            data=pd.concat(
                [
                    access_fc.assign(metric="ACCESS_ACC_OWNERSHIP"),
                    usage_fc.assign(metric="USAGE_DIGITAL_PAYMENT"),
                ],
                ignore_index=True,
            )
            .to_csv(index=False)
            .encode("utf-8"),
            file_name="ethiopia_fi_forecasts.csv",
            mime="text/csv",
        )

    elif page == "Inclusion Projections":
        st.subheader("Progress toward target")
        obs = enriched[(enriched["record_type"] == "observation") & (enriched["indicator_code"] == "ACC_OWNERSHIP")].copy()
        obs = obs[obs["gender"] == "all"].dropna(subset=["observation_date", "value_numeric"]).sort_values("observation_date")

        target = enriched[(enriched["record_type"] == "target") & (enriched["pillar"] == "ACCESS")].copy()
        target = target.dropna(subset=["observation_date", "value_numeric"]).sort_values("observation_date")

        fig = px.line(obs, x="observation_date", y="value_numeric", markers=True, title="Account ownership vs targets")
        for _, r in target.iterrows():
            fig.add_hline(y=float(r["value_numeric"]), line_dash="dot", opacity=0.4)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Consortium questions (quick answers)**")
        st.write(
            "- **What drives inclusion?** Events + infrastructure proxies (4G, mobile penetration) appear aligned with usage growth; ACCESS shows slower recent gains.\n"
            "- **How do events affect outcomes?** Use `impact_links` as structured priors; see Forecasts page.\n"
            "- **2025–2027 outlook?** See Forecasts page with scenario selector."
        )

    else:  # Data & Impact Links
        st.subheader("Event timeline")
        events = enriched[enriched["record_type"] == "event"].copy().sort_values("observation_date")
        fig2 = px.scatter(
            events,
            x="observation_date",
            y="category",
            hover_data=["record_id", "indicator"],
            title="Cataloged events",
        )
        st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Impact links (table)")
        st.dataframe(
            imp[
                ["parent_id", "pillar", "related_indicator", "impact_direction", "impact_estimate", "lag_months", "confidence"]
            ]
            .sort_values(["pillar", "parent_id"])
            .reset_index(drop=True),
            use_container_width=True,
        )

        st.subheader("Download data")
        record_types = st.multiselect(
            "record_type",
            sorted(enriched["record_type"].dropna().unique().tolist()),
            default=["observation", "event", "target"],
        )
        dff = enriched[enriched["record_type"].isin(record_types)].copy()
        st.download_button(
            "Download filtered data (CSV)",
            data=dff.to_csv(index=False).encode("utf-8"),
            file_name="ethiopia_fi_filtered.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()



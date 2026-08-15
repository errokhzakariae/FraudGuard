from __future__ import annotations

from datetime import datetime
from pathlib import Path
import time
import uuid

import numpy as np
import pandas as pd
import streamlit as st

from model_utils import (
    REQUIRED_TRANSACTION_COLUMNS,
    load_model_bundle,
    score_transactions,
    validate_transactions,
)


APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
LIVE_TRANSACTIONS_PATH = DATA_DIR / "live_transactions.csv"
SAMPLE_TRANSACTIONS_PATH = DATA_DIR / "sample_transactions.csv"
MODEL_DIR = APP_DIR / "models"


st.set_page_config(
    page_title="FraudGuard - Detection fraude bancaire",
    page_icon="!",
    layout="wide",
)


@st.cache_resource
def cached_model():
    return load_model_bundle(MODEL_DIR)


def ensure_live_file() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not LIVE_TRANSACTIONS_PATH.exists():
        sample = pd.read_csv(SAMPLE_TRANSACTIONS_PATH)
        sample.head(60).drop(columns=["is_fraud"], errors="ignore").to_csv(LIVE_TRANSACTIONS_PATH, index=False)


def load_live_transactions() -> pd.DataFrame:
    ensure_live_file()
    return pd.read_csv(LIVE_TRANSACTIONS_PATH)


def save_live_transactions(df: pd.DataFrame) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(LIVE_TRANSACTIONS_PATH, index=False)


def append_transactions(new_rows: pd.DataFrame) -> None:
    current = load_live_transactions()
    combined = pd.concat([current, new_rows], ignore_index=True)
    save_live_transactions(combined)


def metric_card(label: str, value: str, help_text: str | None = None) -> None:
    st.metric(label, value, help=help_text)


def generate_demo_transaction() -> pd.DataFrame:
    sample = pd.read_csv(SAMPLE_TRANSACTIONS_PATH)
    row = sample.sample(1, random_state=np.random.randint(0, 100000)).copy()
    row["transaction_id"] = "LIVE_" + uuid.uuid4().hex[:10].upper()
    row["transaction_datetime"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    row = row.drop(columns=["is_fraud"], errors="ignore")
    return row


def make_transaction_risky(row: pd.DataFrame) -> pd.DataFrame:
    """Create a fraud-like transaction while still letting the model decide."""
    risky_countries = ["TR", "RU", "NG", "CN", "BR"]
    risky_categories = ["digital_goods", "jewelry", "travel", "gambling", "electronics"]
    avg_amount = max(float(row["avg_transaction_amount_30d"].iloc[0]), 1.0)
    amount = max(float(row["amount"].iloc[0]) * np.random.uniform(4, 12), avg_amount * np.random.uniform(8, 22))

    row["amount"] = round(amount, 2)
    row["merchant_category"] = np.random.choice(risky_categories)
    row["merchant_country"] = np.random.choice(risky_countries)
    row["channel"] = np.random.choice(["ecommerce", "atm"])
    row["device_type"] = np.random.choice(["mobile", "desktop", "atm"])
    row["card_present"] = 0
    row["entry_mode"] = np.random.choice(["manual", "online_token", "wallet"])
    row["merchant_risk_score"] = round(float(np.random.uniform(0.62, 0.95)), 4)
    row["txn_count_1h"] = int(np.random.randint(3, 9))
    row["txn_count_24h"] = int(np.random.randint(16, 55))
    row["amount_to_avg_ratio"] = round(amount / avg_amount, 3)
    row["is_foreign_transaction"] = 1
    row["is_high_risk_country"] = 1
    row["distance_from_home_km"] = round(float(np.random.uniform(1800, 7200)), 1)
    row["previous_fraud_flag"] = int(np.random.random() < 0.65)
    row["failed_login_attempts_24h"] = int(np.random.randint(2, 10))
    row["chargeback_count_12m"] = int(np.random.randint(1, 5))
    row["velocity_amount_24h"] = round(amount * float(np.random.uniform(2.2, 5.5)), 2)
    row["ip_risk_score"] = round(float(np.random.uniform(0.68, 1.0)), 4)
    row["email_domain_age_days"] = int(np.random.randint(1, 180))
    row["billing_shipping_mismatch"] = 1
    return row


def generate_stream_transactions(
    count: int,
    suspicious_share: float,
    model: dict,
    threshold: float,
) -> pd.DataFrame:
    sample = pd.read_csv(SAMPLE_TRANSACTIONS_PATH).drop(columns=["is_fraud"], errors="ignore")
    generated = []
    suspicious_target = int(round(count * suspicious_share))

    for i in range(count):
        row = sample.sample(1, random_state=np.random.randint(0, 100000)).copy()
        if i < suspicious_target:
            row = make_transaction_risky(row)
        now = datetime.now()
        row["transaction_id"] = "LIVE_" + uuid.uuid4().hex[:10].upper()
        row["transaction_datetime"] = now.strftime("%Y-%m-%d %H:%M:%S")
        row["hour_of_day"] = now.hour
        row["day_of_week"] = now.weekday()
        row["is_weekend"] = int(now.weekday() >= 5)
        generated.append(row)

    batch = pd.concat(generated, ignore_index=True)

    # For the demo stream, keep the batch useful for the dashboard: if the
    # suspicious rows are still below threshold, strengthen them once and rescore.
    scored = score_transactions(batch, model, threshold=threshold)
    risky_mask = batch.index < suspicious_target
    if suspicious_target and not scored.loc[risky_mask, "fraud_alert"].any():
        strengthened = []
        for _, row in batch.loc[risky_mask].iterrows():
            strengthened.append(make_transaction_risky(pd.DataFrame([row])))
        batch.loc[risky_mask, :] = pd.concat(strengthened, ignore_index=True).values
    return batch


def maybe_ingest_stream(model: dict, threshold: float, enabled: bool, interval_seconds: int, batch_size: int, suspicious_share: float) -> pd.DataFrame:
    if "stream_last_tick" not in st.session_state:
        st.session_state.stream_last_tick = 0.0
    if "stream_total_generated" not in st.session_state:
        st.session_state.stream_total_generated = 0
    if "stream_last_batch_alerts" not in st.session_state:
        st.session_state.stream_last_batch_alerts = 0

    if not enabled:
        return pd.DataFrame()

    now = time.time()
    elapsed = now - float(st.session_state.stream_last_tick)
    if elapsed < interval_seconds:
        return pd.DataFrame()

    batch = generate_stream_transactions(batch_size, suspicious_share, model, threshold)
    scored_batch = score_transactions(batch, model, threshold=threshold)
    append_transactions(batch)
    st.session_state.stream_last_tick = now
    st.session_state.stream_total_generated += len(batch)
    st.session_state.stream_last_batch_alerts = int(scored_batch["fraud_alert"].sum())
    return scored_batch


def build_manual_transaction() -> pd.DataFrame:
    with st.form("manual_transaction_form", clear_on_submit=False):
        cols = st.columns(4)
        transaction_id = cols[0].text_input("Transaction ID", value="LIVE_" + uuid.uuid4().hex[:8].upper())
        customer_id = cols[1].text_input("Customer ID", value="CUST_DEMO")
        card_id = cols[2].text_input("Card ID", value="CARD_DEMO_1")
        transaction_datetime = cols[3].text_input("Date/heure", value=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

        cols = st.columns(4)
        amount = cols[0].number_input("Montant", min_value=0.0, value=120.0, step=5.0)
        currency = cols[1].selectbox("Devise", ["EUR"])
        merchant_category = cols[2].selectbox(
            "Categorie marchand",
            ["grocery", "restaurant", "fashion", "travel", "digital_goods", "electronics", "pharmacy", "fuel", "hotel", "jewelry", "gambling", "other"],
        )
        merchant_country = cols[3].selectbox("Pays marchand", ["FR", "GB", "US", "DE", "ES", "IT", "TR", "CN", "BR", "RU", "NG", "MA", "NL", "BE"])

        cols = st.columns(4)
        customer_country = cols[0].selectbox("Pays client", ["FR", "GB", "DE", "ES", "IT", "BE", "NL"])
        channel = cols[1].selectbox("Canal", ["pos", "ecommerce", "contactless", "atm"])
        device_type = cols[2].selectbox("Device", ["pos_terminal", "mobile", "desktop", "atm", "tablet"])
        entry_mode = cols[3].selectbox("Mode entree", ["chip", "contactless", "manual", "magstripe", "online_token", "wallet"])

        cols = st.columns(4)
        card_present = cols[0].checkbox("Carte presente", value=True)
        merchant_risk_score = cols[1].slider("Risque marchand", 0.0, 1.0, 0.25, 0.01)
        customer_age = cols[2].number_input("Age client", min_value=18, max_value=100, value=42)
        account_age_days = cols[3].number_input("Anciennete compte", min_value=0, value=700)

        cols = st.columns(4)
        avg_amount_30d = cols[0].number_input("Moyenne 30j", min_value=0.01, value=45.0)
        txn_count_1h = cols[1].number_input("Tx 1h", min_value=0, value=1)
        txn_count_24h = cols[2].number_input("Tx 24h", min_value=0, value=6)
        failed_logins = cols[3].number_input("Logins echoues 24h", min_value=0, value=0)

        cols = st.columns(4)
        is_foreign = cols[0].checkbox("Transaction etrangere", value=False)
        is_high_risk_country = cols[1].checkbox("Pays a risque", value=False)
        distance = cols[2].number_input("Distance domicile km", min_value=0.0, value=15.0)
        previous_fraud = cols[3].checkbox("Fraude precedente", value=False)

        cols = st.columns(4)
        chargebacks = cols[0].number_input("Chargebacks 12m", min_value=0, value=0)
        velocity = cols[1].number_input("Montant 24h", min_value=0.0, value=220.0)
        ip_risk = cols[2].slider("Risque IP", 0.0, 1.0, 0.20, 0.01)
        email_age = cols[3].number_input("Age domaine email", min_value=0, value=600)

        billing_mismatch = st.checkbox("Mismatch facturation/livraison", value=False)
        submitted = st.form_submit_button("Ajouter la transaction")

    if not submitted:
        return pd.DataFrame()

    dt = pd.to_datetime(transaction_datetime, errors="coerce")
    hour = int(dt.hour) if pd.notna(dt) else datetime.now().hour
    day_of_week = int(dt.dayofweek) if pd.notna(dt) else datetime.now().weekday()
    amount_to_avg_ratio = amount / max(avg_amount_30d, 0.01)
    row = {
        "transaction_id": transaction_id,
        "customer_id": customer_id,
        "card_id": card_id,
        "transaction_datetime": transaction_datetime,
        "amount": amount,
        "currency": currency,
        "merchant_category": merchant_category,
        "merchant_country": merchant_country,
        "customer_country": customer_country,
        "channel": channel,
        "device_type": device_type,
        "card_present": int(card_present),
        "entry_mode": entry_mode,
        "merchant_risk_score": merchant_risk_score,
        "customer_age": int(customer_age),
        "account_age_days": int(account_age_days),
        "avg_transaction_amount_30d": avg_amount_30d,
        "txn_count_1h": int(txn_count_1h),
        "txn_count_24h": int(txn_count_24h),
        "amount_to_avg_ratio": amount_to_avg_ratio,
        "is_foreign_transaction": int(is_foreign),
        "is_high_risk_country": int(is_high_risk_country),
        "distance_from_home_km": distance,
        "previous_fraud_flag": int(previous_fraud),
        "hour_of_day": hour,
        "day_of_week": day_of_week,
        "is_weekend": int(day_of_week >= 5),
        "failed_login_attempts_24h": int(failed_logins),
        "chargeback_count_12m": int(chargebacks),
        "velocity_amount_24h": velocity,
        "ip_risk_score": ip_risk,
        "email_domain_age_days": int(email_age),
        "billing_shipping_mismatch": int(billing_mismatch),
    }
    return pd.DataFrame([row])


def render_dashboard(scored: pd.DataFrame, threshold: float) -> None:
    total = len(scored)
    alerts = scored[scored["fraud_alert"]].copy()
    avg_score = scored["fraud_probability"].mean() if total else 0
    last_dt = scored["transaction_datetime"].max() if total and "transaction_datetime" in scored.columns else "-"

    kpis = st.columns(5)
    with kpis[0]:
        metric_card("Transactions", f"{total:,}")
    with kpis[1]:
        metric_card("Alertes fraude", f"{len(alerts):,}")
    with kpis[2]:
        metric_card("Taux alerte", f"{(len(alerts) / max(total, 1)):.1%}")
    with kpis[3]:
        metric_card("Score moyen", f"{avg_score:.3f}")
    with kpis[4]:
        metric_card("Seuil", f"{threshold:.3f}", "Seuil issu du meilleur modele du notebook, ajustable dans la barre laterale.")

    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Alertes recentes")
        alert_cols = [
            "transaction_datetime",
            "transaction_id",
            "amount",
            "merchant_category",
            "merchant_country",
            "channel",
            "fraud_probability",
        ]
        if alerts.empty:
            st.info("Aucune alerte fraude pour le moment.")
        else:
            view = alerts.sort_values(["transaction_datetime", "fraud_probability"], ascending=False).head(25)
            st.dataframe(view[alert_cols], use_container_width=True, hide_index=True)

    with right:
        st.subheader("Distribution des scores")
        bins = pd.cut(scored["fraud_probability"], bins=np.linspace(0, 1, 11), include_lowest=True)
        hist = scored.groupby(bins, observed=False).size().reset_index(name="transactions")
        hist["score_bucket"] = hist["fraud_probability"].astype(str)
        st.bar_chart(hist, x="score_bucket", y="transactions", use_container_width=True)

    st.subheader("Flux de transactions scorees")
    st.caption(f"Derniere transaction observee: {last_dt}")
    display_cols = [
        "transaction_datetime",
        "transaction_id",
        "amount",
        "merchant_country",
        "channel",
        "device_type",
        "fraud_probability",
        "risk_level",
        "fraud_alert",
    ]
    st.dataframe(scored.sort_values("transaction_datetime", ascending=False)[display_cols].head(200), use_container_width=True, hide_index=True)


def main() -> None:
    model = cached_model()
    st.title("FraudGuard - Dashboard temps reel")
    st.caption("Detection supervisee des fraudes bancaires avec le meilleur modele du notebook.")

    with st.sidebar:
        st.header("Controle du flux")
        threshold = st.slider("Seuil d'alerte", 0.05, 0.95, float(model["threshold"]), 0.005)
        refresh_seconds = st.number_input("Rafraichissement dashboard (secondes)", min_value=0, max_value=120, value=0, step=5)
        if refresh_seconds:
            st.info(f"Auto-refresh actif toutes les {refresh_seconds} secondes.")
        if st.button("Rafraichir maintenant"):
            st.rerun()
        st.divider()
        st.subheader("Flux entrant simule")
        stream_enabled = st.toggle("Recevoir des transactions dans le temps", value=False)
        stream_interval = st.number_input("Intervalle reception (secondes)", min_value=2, max_value=120, value=5, step=1)
        stream_batch_size = st.number_input("Transactions par cycle", min_value=1, max_value=25, value=3, step=1)
        suspicious_share = st.slider("Part de transactions suspectes simulees", 0.0, 1.0, 0.35, 0.05)
        if stream_enabled:
            st.success("Flux actif: les nouvelles transactions sont scorees a chaque cycle.")
        st.caption(f"Transactions generees depuis activation: {st.session_state.get('stream_total_generated', 0)}")
        st.caption(f"Alertes dernier cycle: {st.session_state.get('stream_last_batch_alerts', 0)}")
        st.divider()
        st.write(f"Modele: **{model['model_name']}**")
        st.write(f"F1 test: **{model['metrics'].get('f1', 'N/A')}**")
        st.write(f"ROC AUC test: **{model['metrics'].get('roc_auc', 'N/A')}**")

    new_batch = maybe_ingest_stream(
        model,
        threshold=threshold,
        enabled=stream_enabled,
        interval_seconds=int(stream_interval),
        batch_size=int(stream_batch_size),
        suspicious_share=float(suspicious_share),
    )
    if not new_batch.empty:
        alerts_count = int(new_batch["fraud_alert"].sum())
        st.toast(f"{len(new_batch)} nouvelles transactions recues, {alerts_count} alerte(s).")

    tabs = st.tabs(["Dashboard", "Ajouter une transaction", "Importer un CSV", "Contrat de donnees"])

    with tabs[0]:
        df = load_live_transactions()
        errors = validate_transactions(df)
        if errors:
            st.error("Le flux contient des colonnes manquantes: " + ", ".join(errors))
        else:
            scored = score_transactions(df, model, threshold=threshold)
            render_dashboard(scored, threshold)

    with tabs[1]:
        st.subheader("Ajouter une transaction au flux")
        cols = st.columns(2)
        with cols[0]:
            if st.button("Generer une transaction demo"):
                append_transactions(generate_demo_transaction())
                st.success("Transaction demo ajoutee au flux.")
        with cols[1]:
            if st.button("Reinitialiser avec l'echantillon"):
                sample = pd.read_csv(SAMPLE_TRANSACTIONS_PATH).head(60)
                save_live_transactions(sample.drop(columns=["is_fraud"], errors="ignore"))
                st.success("Flux reinitialise.")

        manual = build_manual_transaction()
        if not manual.empty:
            append_transactions(manual)
            st.success("Transaction manuelle ajoutee et prete a scorer.")

    with tabs[2]:
        st.subheader("Importer des transactions")
        st.write("Le CSV importe doit respecter le meme schema que le dataset d'origine, sans obligation d'avoir la colonne `is_fraud`.")
        uploaded = st.file_uploader("CSV de transactions", type=["csv"])
        if uploaded is not None:
            incoming = pd.read_csv(uploaded)
            missing = validate_transactions(incoming)
            if missing:
                st.error("Colonnes manquantes: " + ", ".join(missing))
            else:
                st.dataframe(score_transactions(incoming, model, threshold=threshold).head(50), use_container_width=True, hide_index=True)
                if st.button("Ajouter ce CSV au flux"):
                    append_transactions(incoming.drop(columns=["is_fraud"], errors="ignore"))
                    st.success(f"{len(incoming)} transactions ajoutees.")

    with tabs[3]:
        st.subheader("Schema attendu")
        st.write("Colonnes minimales attendues par l'application:")
        st.code("\n".join(REQUIRED_TRANSACTION_COLUMNS), language="text")
        st.write("Fichiers de flux:")
        st.code(str(LIVE_TRANSACTIONS_PATH), language="text")

    if stream_enabled:
        time.sleep(int(stream_interval))
        st.rerun()
    if refresh_seconds:
        time.sleep(int(refresh_seconds))
        st.rerun()


if __name__ == "__main__":
    main()

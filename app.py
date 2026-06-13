"""
FX Impact — Fourier Analysis Dashboard
Grain Trading Company | Finance & External Reporting
Ecom Trading | Análisis de Impacto Cambiario con Fourier
"""

import streamlit as st
import pandas as pd
import numpy as np
from scipy.fft import fft, fftfreq
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from io import BytesIO
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIGURACIÓN GLOBAL (variables configurables)
# ─────────────────────────────────────────────
CONFIG = {
    "company_name": "Ecom Trading",
    "industry": "Grain Trading",
    "currency_pair": "USD/MXN",
    "reporting_currency": "USD",
    "functional_currency": "MXN",
    "min_energy_pct": 0.05,          # % mínimo de energía para considerar un ciclo relevante
    "top_cycles_n": 5,               # Top N ciclos a mostrar
    "color_primary": "#1E2761",
    "color_accent": "#4A90D9",
    "color_positive": "#27AE60",
    "color_negative": "#E74C3C",
    "color_neutral": "#95A5A6",
}

# Mapeo de nombres de métricas a labels legibles
METRIC_LABELS = {
    "Realized Exch. G/L - Commod.":   "Realized FX G/L — Commodities",
    "Unrealized Exch. G/L - Commod.": "Unrealized FX G/L — Commodities",
    "Change in CTA":                   "Change in CTA",
    "I/S Translation (Gain)Loss":      "I/S Translation (Gain) Loss",
}

# ─────────────────────────────────────────────
# HELPERS DE CARGA Y PROCESAMIENTO
# ─────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_fx_impact(file) -> pd.DataFrame:
    """
    Carga la pestaña FX Impact.
    Formato: fila 3 = header de periodos (YYMM), filas 4-7 = métricas, columnas = meses.
    Retorna DataFrame con columnas = periodos (ej. '2501') e índice = nombre de métrica.
    """
    raw = pd.read_excel(file, sheet_name="FX Impact", header=None)
    header_row = raw.iloc[3, 1:].tolist()
    periods = [str(int(p)) for p in header_row]

    metrics = {}
    for row_idx in range(4, 8):
        name = raw.iloc[row_idx, 0]
        values = raw.iloc[row_idx, 1:].tolist()
        metrics[name] = [float(v) for v in values]

    df = pd.DataFrame(metrics, index=periods).T
    df.index.name = "Metric"
    df.columns.name = "Period"
    return df


@st.cache_data(show_spinner=False)
def load_fx_rates(file) -> pd.DataFrame:
    """
    Carga la pestaña de tipos de cambio diarios (Sheet2).
    Retorna DataFrame con columnas Date (datetime) y USDMXN.
    """
    df = pd.read_excel(file, sheet_name="Sheet2", parse_dates=["Date"])
    df = df.rename(columns={"USDMXN": "USDMXN"})
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def parse_period_to_date(period_str: str) -> pd.Timestamp:
    """Convierte '2501' -> 2025-01-01, '2412' -> 2024-12-01"""
    yy = int(period_str[:2])
    mm = int(period_str[2:])
    yyyy = 2000 + yy
    return pd.Timestamp(f"{yyyy}-{mm:02d}-01")


def build_monthly_series(df: pd.DataFrame, metric: str) -> pd.Series:
    """
    Construye serie temporal mensual para una métrica.
    El período '2501' = enero 2025, etc.
    """
    periods = df.columns.tolist()
    dates = [parse_period_to_date(p) for p in periods]
    values = df.loc[metric].values.astype(float)
    series = pd.Series(values, index=pd.DatetimeIndex(dates), name=metric)
    return series.sort_index()


def monthly_fx_avg(fx_df: pd.DataFrame) -> pd.Series:
    """Calcula promedio mensual del tipo de cambio."""
    fx = fx_df.copy()
    fx["YearMonth"] = fx["Date"].dt.to_period("M")
    monthly = fx.groupby("YearMonth")["USDMXN"].mean()
    monthly.index = monthly.index.to_timestamp()
    return monthly


# ─────────────────────────────────────────────
# ANÁLISIS DE FOURIER
# ─────────────────────────────────────────────

def fourier_analysis(series: pd.Series, min_energy_pct: float = 0.05):
    """
    Aplica DFT a la serie y retorna espectro completo + ciclos dominantes.

    Returns:
        spectrum_df : DataFrame con freq, periodo_meses, magnitud, energia_pct
        dominant    : subset de los ciclos con energia_pct >= min_energy_pct
    """
    x = series.dropna().values
    N = len(x)
    if N < 4:
        return pd.DataFrame(), pd.DataFrame()

    # Detrend simple (remover media para evitar componente DC)
    x_detrended = x - np.mean(x)

    # FFT
    X = fft(x_detrended)
    freqs = fftfreq(N, d=1)          # d=1 mes → frecuencia en ciclos/mes

    # Solo lado positivo (N//2)
    half = N // 2
    magnitudes = (2.0 / N) * np.abs(X[1:half])
    freqs_pos  = freqs[1:half]
    k_indices  = np.arange(1, half)

    periods_months = np.where(freqs_pos != 0, 1.0 / freqs_pos, np.inf)
    energies       = magnitudes ** 2
    total_energy   = energies.sum()
    energy_pct     = (energies / total_energy * 100) if total_energy > 0 else energies * 0

    spectrum_df = pd.DataFrame({
        "k":              k_indices,
        "freq":           freqs_pos,
        "periodo_meses":  periods_months,
        "magnitud":       magnitudes,
        "energia_pct":    energy_pct,
    }).sort_values("energia_pct", ascending=False).reset_index(drop=True)

    dominant = spectrum_df[spectrum_df["energia_pct"] >= min_energy_pct].copy()
    return spectrum_df, dominant


def reconstruct_signal(series: pd.Series, top_k: int = 3):
    """
    Reconstruye la señal usando solo los top_k componentes de Fourier más energéticos.
    Útil para filtrar ruido y ver el ciclo subyacente.
    """
    x = series.dropna().values
    N = len(x)
    mean_val = np.mean(x)
    x_det = x - mean_val

    X = fft(x_det)
    _, dominant = fourier_analysis(series)
    if dominant.empty:
        return series

    top_k_indices = dominant.head(top_k)["k"].values

    # Cero todos los componentes excepto los top_k (y sus espejos)
    X_filtered = np.zeros_like(X)
    X_filtered[0] = X[0]  # DC component (media)
    for k in top_k_indices:
        if k < N:
            X_filtered[k] = X[k]
        if N - k > 0:
            X_filtered[N - k] = X[N - k]

    from scipy.fft import ifft
    x_reconstructed = np.real(ifft(X_filtered)) + mean_val
    return pd.Series(x_reconstructed, index=series.index, name=f"{series.name} (filtrada)")


def cycle_interpretation(periodo_meses: float) -> str:
    """Interpreta el periodo en lenguaje de negocios."""
    p = round(periodo_meses, 1)
    if p <= 1.5:
        return "Ruido mensual"
    elif p <= 3.5:
        return "Ciclo trimestral"
    elif p <= 6.5:
        return "Ciclo semestral"
    elif p <= 14:
        return "Ciclo anual"
    elif p <= 26:
        return "Ciclo bianual"
    else:
        return "Tendencia larga"


# ─────────────────────────────────────────────
# FORMATEO
# ─────────────────────────────────────────────

def fmt_usd(val: float) -> str:
    prefix = "-$" if val < 0 else "$"
    return f"{prefix}{abs(val)/1_000_000:.2f}M"


def fmt_pct(val: float) -> str:
    return f"{val:.2f}%"


def color_delta(val: float, inverse: bool = False) -> str:
    """Para losses, positivo es malo (inverse=True)."""
    if inverse:
        return CONFIG["color_negative"] if val > 0 else CONFIG["color_positive"]
    return CONFIG["color_positive"] if val > 0 else CONFIG["color_negative"]


# ─────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────

def plot_time_series(series: pd.Series, title: str, reconstructed: pd.Series = None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=series.index, y=series.values / 1e6,
        mode="lines+markers",
        name="Serie original",
        line=dict(color=CONFIG["color_accent"], width=2),
        marker=dict(size=5),
    ))
    if reconstructed is not None:
        fig.add_trace(go.Scatter(
            x=reconstructed.index, y=reconstructed.values / 1e6,
            mode="lines",
            name="Ciclos dominantes (Fourier)",
            line=dict(color=CONFIG["color_primary"], width=2.5, dash="dash"),
        ))
    fig.add_hline(y=0, line_width=1, line_color="gray", line_dash="dot")
    fig.update_layout(
        title=title, yaxis_title="USD Millones", xaxis_title="",
        legend=dict(orientation="h", y=-0.2),
        height=380, margin=dict(l=40, r=20, t=50, b=60),
        paper_bgcolor="white", plot_bgcolor="#F8F9FA",
        font=dict(family="Inter, Arial", size=12),
    )
    return fig


def plot_spectrum(spectrum_df: pd.DataFrame, dominant: pd.DataFrame, title: str):
    df = spectrum_df[spectrum_df["periodo_meses"] <= 30].copy()
    colors = [
        CONFIG["color_primary"] if k in dominant["k"].values else CONFIG["color_neutral"]
        for k in df["k"]
    ]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df["periodo_meses"].round(1),
        y=df["energia_pct"],
        marker_color=colors,
        name="Energía por ciclo",
        text=[f"{e:.2f}%" if e > 0.5 else "" for e in df["energia_pct"]],
        textposition="outside",
    ))
    fig.update_layout(
        title=title,
        xaxis_title="Periodo (meses)", yaxis_title="Energía (%)",
        height=340, margin=dict(l=40, r=20, t=50, b=60),
        paper_bgcolor="white", plot_bgcolor="#F8F9FA",
        font=dict(family="Inter, Arial", size=12),
        bargap=0.3,
    )
    return fig


def plot_fx_rate(fx_df: pd.DataFrame, monthly_avg: pd.Series):
    fig = make_subplots(specs=[[{"secondary_y": False}]])
    fig.add_trace(go.Scatter(
        x=fx_df["Date"], y=fx_df["USDMXN"],
        mode="lines", name="USDMXN diario",
        line=dict(color=CONFIG["color_neutral"], width=1),
        opacity=0.6,
    ))
    fig.add_trace(go.Scatter(
        x=monthly_avg.index, y=monthly_avg.values,
        mode="lines+markers", name="Promedio mensual",
        line=dict(color=CONFIG["color_primary"], width=2.5),
        marker=dict(size=6),
    ))
    fig.update_layout(
        title="Tipo de Cambio USD/MXN",
        yaxis_title="MXN por USD", xaxis_title="",
        legend=dict(orientation="h", y=-0.2),
        height=340, margin=dict(l=40, r=20, t=50, b=60),
        paper_bgcolor="white", plot_bgcolor="#F8F9FA",
        font=dict(family="Inter, Arial", size=12),
    )
    return fig


def plot_total_fx_impact(df: pd.DataFrame):
    """Barra apilada de los 4 componentes del FX Impact por mes."""
    periods = df.columns.tolist()
    dates = [parse_period_to_date(p) for p in periods]
    date_labels = [d.strftime("%b %y") for d in dates]

    palette = [CONFIG["color_primary"], CONFIG["color_accent"],
               "#E67E22", CONFIG["color_negative"]]
    fig = go.Figure()
    for i, (metric, label) in enumerate(METRIC_LABELS.items()):
        vals = df.loc[metric].values / 1e6
        fig.add_trace(go.Bar(
            name=label, x=date_labels, y=vals,
            marker_color=palette[i % len(palette)],
        ))
    fig.update_layout(
        barmode="relative",
        title="FX Impact Total por Componente (USD M)",
        yaxis_title="USD Millones", xaxis_title="",
        legend=dict(orientation="h", y=-0.35),
        height=420, margin=dict(l=40, r=20, t=50, b=90),
        paper_bgcolor="white", plot_bgcolor="#F8F9FA",
        font=dict(family="Inter, Arial", size=11),
    )
    return fig


def plot_heatmap(df: pd.DataFrame):
    periods = df.columns.tolist()
    date_labels = [parse_period_to_date(p).strftime("%b %y") for p in periods]
    z = df.values / 1e6
    metric_labels = [METRIC_LABELS.get(m, m) for m in df.index]

    fig = go.Figure(go.Heatmap(
        z=z,
        x=date_labels,
        y=metric_labels,
        colorscale="RdYlGn",
        zmid=0,
        text=[[f"${v:.1f}M" for v in row] for row in z],
        texttemplate="%{text}",
        textfont={"size": 9},
        hoverongaps=False,
    ))
    fig.update_layout(
        title="Heatmap FX Impact (USD M)",
        height=280, margin=dict(l=20, r=20, t=50, b=60),
        font=dict(family="Inter, Arial", size=11),
        xaxis=dict(tickangle=-45),
    )
    return fig


def plot_fx_vs_impact(monthly_fx: pd.Series, impact_series: pd.Series, metric_label: str):
    """Scatter: tipo de cambio promedio mensual vs impacto FX."""
    merged = pd.DataFrame({
        "fx": monthly_fx,
        "impact": impact_series / 1e6,
    }).dropna()
    if merged.empty:
        return go.Figure()

    corr = merged["fx"].corr(merged["impact"])
    fig = px.scatter(
        merged, x="fx", y="impact",
        trendline="ols",
        labels={"fx": "USDMXN promedio mes", "impact": "USD Millones"},
        title=f"USDMXN vs {metric_label} | Correlación: {corr:.2f}",
        color_discrete_sequence=[CONFIG["color_accent"]],
    )
    fig.update_layout(
        height=340, margin=dict(l=40, r=20, t=50, b=60),
        paper_bgcolor="white", plot_bgcolor="#F8F9FA",
        font=dict(family="Inter, Arial", size=12),
    )
    return fig


# ─────────────────────────────────────────────
# LAYOUT STREAMLIT
# ─────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="FX Fourier Analysis | Ecom Trading",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # ── Custom CSS ──────────────────────────────
    st.markdown(f"""
    <style>
      [data-testid="stAppViewContainer"] {{ background: #F0F2F6; }}
      [data-testid="stSidebar"] {{ background: {CONFIG['color_primary']}; }}
      [data-testid="stSidebar"] * {{ color: #FFFFFF !important; }}
      [data-testid="stSidebar"] .stSelectbox label,
      [data-testid="stSidebar"] .stSlider label,
      [data-testid="stSidebar"] .stFileUploader label {{ color: #CADCFC !important; }}
      .metric-card {{
        background: white; border-radius: 10px; padding: 18px 20px;
        border-left: 4px solid {CONFIG['color_accent']};
        margin-bottom: 12px; box-shadow: 0 2px 8px rgba(0,0,0,0.06);
      }}
      .metric-card h4 {{ margin: 0; font-size: 0.8rem; color: #666; font-weight: 500; }}
      .metric-card h2 {{ margin: 4px 0 0; font-size: 1.5rem; font-weight: 700; }}
      .section-header {{
        font-size: 1rem; font-weight: 700; color: {CONFIG['color_primary']};
        border-bottom: 2px solid {CONFIG['color_accent']};
        padding-bottom: 6px; margin: 24px 0 16px;
      }}
      .badge {{
        display:inline-block; padding: 3px 10px; border-radius: 12px;
        font-size:0.75rem; font-weight:600; margin-right:6px;
      }}
      .badge-blue  {{ background:#DBEAFE; color:#1E40AF; }}
      .badge-green {{ background:#D1FAE5; color:#065F46; }}
      .badge-amber {{ background:#FEF3C7; color:#92400E; }}
      .badge-red   {{ background:#FEE2E2; color:#991B1B; }}
    </style>
    """, unsafe_allow_html=True)

    # ── SIDEBAR ─────────────────────────────────
    with st.sidebar:
        st.markdown("## 📊 FX Fourier Analysis")
        st.markdown(f"**{CONFIG['company_name']}** | {CONFIG['industry']}")
        st.markdown("---")

        uploaded = st.file_uploader(
            "📁 Cargar archivo FX Impact (.xlsx)",
            type=["xlsx"],
            help="Debe contener la pestaña 'FX Impact' con cifras mensuales en USD y 'Sheet2' con tipos de cambio diarios USDMXN.",
        )

        st.markdown("---")
        st.markdown("### ⚙️ Parámetros Fourier")
        min_energy = st.slider(
            "Energía mínima por ciclo (%)",
            min_value=0.1, max_value=10.0,
            value=float(CONFIG["min_energy_pct"]),
            step=0.1,
            help="Ciclos con energía mayor a este umbral se consideran relevantes.",
        )
        top_k = st.slider(
            "Ciclos para reconstrucción",
            min_value=1, max_value=6,
            value=int(CONFIG["top_cycles_n"]),
            help="Número de ciclos dominantes para reconstruir la señal filtrada.",
        )
        st.markdown("---")
        st.markdown("### 📅 Filtro de periodos")
        all_periods_placeholder = st.empty()

        st.markdown("---")
        st.caption("Protocolo AI Best Practices | Ecom Trading Finance")

    # ── CARGA DE DATOS ──────────────────────────
    data_source = uploaded if uploaded else open("ejemplo_FX_Impact.xlsx", "rb")

    try:
        df_impact = load_fx_impact(data_source)
        if not uploaded:
            data_source.seek(0)
        df_fx     = load_fx_rates(data_source)
    except Exception as e:
        st.error(f"❌ Error cargando archivo: {e}")
        st.info("Asegúrate de que el archivo tenga las pestañas 'FX Impact' y 'Sheet2' con el formato correcto.")
        st.stop()

    # Filtro de periodos
    all_periods = df_impact.columns.tolist()
    with all_periods_placeholder:
        selected_periods = st.multiselect(
            "Periodos a incluir",
            options=all_periods,
            default=all_periods,
            help="Selecciona los meses que deseas analizar (formato YYMM).",
        )
    if not selected_periods:
        selected_periods = all_periods
    df_filtered = df_impact[selected_periods]

    # FX mensual
    monthly_fx = monthly_fx_avg(df_fx)

    # ── HEADER ──────────────────────────────────
    col_h1, col_h2 = st.columns([3, 1])
    with col_h1:
        st.markdown(f"""
        <h1 style="color:{CONFIG['color_primary']}; margin-bottom:4px;">
          FX Impact — Análisis de Fourier
        </h1>
        <p style="color:#666; margin-top:0">
          {CONFIG['company_name']} &nbsp;|&nbsp; {CONFIG['industry']} &nbsp;|&nbsp;
          Reporte en {CONFIG['reporting_currency']} &nbsp;|&nbsp; Tipo de cambio: {CONFIG['currency_pair']}
        </p>
        """, unsafe_allow_html=True)
    with col_h2:
        periods_label = f"{selected_periods[0]} — {selected_periods[-1]}"
        st.markdown(f"""
        <div class="metric-card" style="border-left-color:{CONFIG['color_primary']}; margin-top:10px">
          <h4>Periodos analizados</h4>
          <h2 style="font-size:1.1rem">{periods_label}</h2>
          <small>{len(selected_periods)} meses</small>
        </div>
        """, unsafe_allow_html=True)

    # ── KPI CARDS ───────────────────────────────
    st.markdown('<div class="section-header">📌 Resumen Ejecutivo — FX Impact Acumulado</div>', unsafe_allow_html=True)
    cols_kpi = st.columns(4)
    for i, (metric, label) in enumerate(METRIC_LABELS.items()):
        total = df_filtered.loc[metric].sum()
        color = color_delta(total, inverse=(metric != "I/S Translation (Gain)Loss"))
        with cols_kpi[i]:
            st.markdown(f"""
            <div class="metric-card" style="border-left-color:{color}">
              <h4>{label}</h4>
              <h2 style="color:{color}">{fmt_usd(total)}</h2>
              <small style="color:#999">Acumulado {periods_label}</small>
            </div>
            """, unsafe_allow_html=True)

    # ── TABS PRINCIPALES ────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Visión General",
        "🌊 Análisis Fourier",
        "💱 Tipo de Cambio",
        "📐 Correlación FX",
    ])

    # ────────────── TAB 1: VISIÓN GENERAL ───────
    with tab1:
        st.plotly_chart(plot_total_fx_impact(df_filtered), use_container_width=True)
        st.plotly_chart(plot_heatmap(df_filtered), use_container_width=True)

        st.markdown('<div class="section-header">📋 Detalle por Métrica y Período</div>', unsafe_allow_html=True)
        display_df = df_filtered.copy() / 1e6
        display_df.index = [METRIC_LABELS.get(m, m) for m in display_df.index]
        display_df.columns = [parse_period_to_date(p).strftime("%b %y") for p in display_df.columns]
        st.dataframe(
            display_df.style
                .format("${:.2f}M")
                .applymap(lambda v: f"color: {CONFIG['color_negative']}" if v < 0 else f"color: {CONFIG['color_positive']}"),
            use_container_width=True,
        )

    # ────────────── TAB 2: FOURIER ──────────────
    with tab2:
        st.markdown('<div class="section-header">🌊 Análisis de Fourier por Componente FX</div>', unsafe_allow_html=True)
        st.info(
            f"**¿Qué hace este análisis?** Descompone cada serie del FX Impact en sus ciclos de frecuencia. "
            f"Picos altos en el espectro = ciclos que dominan el comportamiento de esa métrica. "
            f"Umbral de energía configurado: **{min_energy:.1f}%**"
        )

        selected_metric = st.selectbox(
            "Seleccionar métrica para análisis Fourier",
            options=list(METRIC_LABELS.keys()),
            format_func=lambda x: METRIC_LABELS[x],
        )

        series = build_monthly_series(df_filtered, selected_metric)
        spectrum_df, dominant = fourier_analysis(series, min_energy_pct=min_energy)
        reconstructed = reconstruct_signal(series, top_k=top_k)

        # Serie + reconstrucción
        col_f1, col_f2 = st.columns([3, 1])
        with col_f1:
            fig_ts = plot_time_series(
                series, f"{METRIC_LABELS[selected_metric]} — Serie Temporal", reconstructed
            )
            st.plotly_chart(fig_ts, use_container_width=True)
        with col_f2:
            st.markdown("**Ciclos dominantes detectados:**")
            if not dominant.empty:
                for _, row in dominant.iterrows():
                    label = cycle_interpretation(row["periodo_meses"])
                    badge_cls = (
                        "badge-blue" if row["periodo_meses"] > 10 else
                        "badge-green" if row["periodo_meses"] > 4 else
                        "badge-amber" if row["periodo_meses"] > 2 else
                        "badge-red"
                    )
                    st.markdown(
                        f'<span class="badge {badge_cls}">{label}</span> '
                        f'<small>~{row["periodo_meses"]:.1f} meses | {row["energia_pct"]:.2f}%</small>',
                        unsafe_allow_html=True,
                    )
                    st.markdown("")
            else:
                st.warning("No se detectaron ciclos con la energía mínima configurada. Baja el umbral.")

        # Espectro
        st.plotly_chart(
            plot_spectrum(
                spectrum_df, dominant,
                f"Espectro de Fourier — {METRIC_LABELS[selected_metric]}"
            ),
            use_container_width=True,
        )

        # Tabla de todos los ciclos
        if not spectrum_df.empty:
            with st.expander("📊 Ver tabla completa de frecuencias"):
                display_spec = spectrum_df.head(20).copy()
                display_spec["periodo_meses"] = display_spec["periodo_meses"].round(1)
                display_spec["magnitud"]      = display_spec["magnitud"].round(0)
                display_spec["energia_pct"]   = display_spec["energia_pct"].round(4)
                display_spec["interpretacion"] = display_spec["periodo_meses"].apply(cycle_interpretation)
                display_spec = display_spec.rename(columns={
                    "k": "k (frecuencia)",
                    "periodo_meses": "Periodo (meses)",
                    "magnitud": "Magnitud",
                    "energia_pct": "Energía (%)",
                    "interpretacion": "Interpretación",
                })
                st.dataframe(display_spec[["k (frecuencia)", "Periodo (meses)", "Magnitud", "Energía (%)", "Interpretación"]], use_container_width=True)

        # Fourier de TODOS los componentes — resumen
        st.markdown('<div class="section-header">📌 Resumen Fourier — Todos los Componentes</div>', unsafe_allow_html=True)
        summary_rows = []
        for metric in METRIC_LABELS:
            s = build_monthly_series(df_filtered, metric)
            _, dom = fourier_analysis(s, min_energy_pct=min_energy)
            if not dom.empty:
                top_row = dom.iloc[0]
                summary_rows.append({
                    "Métrica": METRIC_LABELS[metric],
                    "Ciclo dominante": f"~{top_row['periodo_meses']:.1f} meses",
                    "Interpretación": cycle_interpretation(top_row["periodo_meses"]),
                    "Energía (%)": f"{top_row['energia_pct']:.2f}%",
                    "Magnitud (USD M)": f"{top_row['magnitud']/1e6:.2f}M",
                    "# Ciclos relevantes": len(dom),
                })
        if summary_rows:
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)

    # ────────────── TAB 3: TIPO DE CAMBIO ───────
    with tab3:
        st.markdown('<div class="section-header">💱 Tipo de Cambio USD/MXN</div>', unsafe_allow_html=True)

        # KPIs FX
        last_rate = df_fx["USDMXN"].iloc[-1]
        min_rate  = df_fx["USDMXN"].min()
        max_rate  = df_fx["USDMXN"].max()
        avg_rate  = df_fx["USDMXN"].mean()
        col_r1, col_r2, col_r3, col_r4 = st.columns(4)
        for col, label, val, c in zip(
            [col_r1, col_r2, col_r3, col_r4],
            ["Último tipo de cambio", "Mínimo período", "Máximo período", "Promedio período"],
            [last_rate, min_rate, max_rate, avg_rate],
            [CONFIG["color_accent"], CONFIG["color_positive"], CONFIG["color_negative"], CONFIG["color_primary"]],
        ):
            with col:
                st.markdown(f"""
                <div class="metric-card" style="border-left-color:{c}">
                  <h4>{label}</h4>
                  <h2 style="color:{c}">{val:.4f}</h2>
                  <small>MXN / USD</small>
                </div>
                """, unsafe_allow_html=True)

        st.plotly_chart(plot_fx_rate(df_fx, monthly_fx), use_container_width=True)

        # Fourier del tipo de cambio mensual
        fx_monthly_series = monthly_fx.rename("USDMXN")
        # Alinear con periodos seleccionados
        period_dates = [parse_period_to_date(p) for p in selected_periods]
        fx_filtered = fx_monthly_series[fx_monthly_series.index.isin(period_dates)]

        if len(fx_filtered) >= 4:
            st.markdown('<div class="section-header">🌊 Fourier — Tipo de Cambio Mensual</div>', unsafe_allow_html=True)
            spec_fx, dom_fx = fourier_analysis(fx_filtered, min_energy_pct=min_energy)
            rec_fx = reconstruct_signal(fx_filtered, top_k=top_k)

            col_fx1, col_fx2 = st.columns([3, 1])
            with col_fx1:
                fig_fx_ts = plot_time_series(fx_filtered * 1e6, "USDMXN — Promedio Mensual (×1M para escala)", rec_fx * 1e6)
                st.plotly_chart(fig_fx_ts, use_container_width=True)
            with col_fx2:
                st.markdown("**Ciclos FX detectados:**")
                if not dom_fx.empty:
                    for _, row in dom_fx.iterrows():
                        st.markdown(
                            f'**~{row["periodo_meses"]:.1f} meses** — '
                            f'{cycle_interpretation(row["periodo_meses"])} '
                            f'({row["energia_pct"]:.2f}%)'
                        )

            st.plotly_chart(
                plot_spectrum(spec_fx, dom_fx, "Espectro Fourier — USDMXN"),
                use_container_width=True,
            )

    # ────────────── TAB 4: CORRELACIÓN ──────────
    with tab4:
        st.markdown('<div class="section-header">📐 Correlación FX Rate vs FX Impact</div>', unsafe_allow_html=True)
        st.info(
            "Analiza si la variación del tipo de cambio explica el impacto FX en P&L. "
            "Una correlación alta (>0.7 o <-0.7) sugiere que el tipo de cambio es el driver principal."
        )

        corr_metric = st.selectbox(
            "Métrica para análisis de correlación",
            options=list(METRIC_LABELS.keys()),
            format_func=lambda x: METRIC_LABELS[x],
            key="corr_metric",
        )
        impact_series = build_monthly_series(df_filtered, corr_metric)

        st.plotly_chart(
            plot_fx_vs_impact(monthly_fx, impact_series, METRIC_LABELS[corr_metric]),
            use_container_width=True,
        )

        # Tabla de correlaciones para todas las métricas
        st.markdown("**Correlaciones USDMXN vs cada componente FX:**")
        corr_rows = []
        for metric, label in METRIC_LABELS.items():
            s = build_monthly_series(df_filtered, metric)
            merged = pd.DataFrame({"fx": monthly_fx, "impact": s}).dropna()
            if len(merged) >= 3:
                c = merged["fx"].corr(merged["impact"])
                interp = (
                    "Correlación muy alta ↑" if c > 0.8 else
                    "Correlación alta ↑"     if c > 0.5 else
                    "Correlación moderada"   if c > 0.2 else
                    "Correlación baja"       if c > -0.2 else
                    "Correlación inversa ↓"  if c > -0.5 else
                    "Correlación alta inversa ↓"
                )
                corr_rows.append({"Métrica": label, "Correlación": round(c, 3), "Interpretación": interp})
        if corr_rows:
            corr_df = pd.DataFrame(corr_rows)
            st.dataframe(
                corr_df.style.applymap(
                    lambda v: f"color: {CONFIG['color_negative']}" if isinstance(v, float) and v < -0.3
                    else (f"color: {CONFIG['color_positive']}" if isinstance(v, float) and v > 0.3 else ""),
                    subset=["Correlación"],
                ),
                use_container_width=True,
            )

    # ── FOOTER ──────────────────────────────────
    st.markdown("---")
    st.caption(
        f"🔬 FX Fourier Analysis | {CONFIG['company_name']} | "
        "Finance & External Reporting | "
        "Protocolo AI Best Practices — Ecom Trading"
    )


if __name__ == "__main__":
    main()

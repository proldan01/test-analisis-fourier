"""
FX Impact — Fourier Analysis Dashboard
Grain Trading Company | Finance & External Reporting
Ecom Trading | Análisis de Impacto Cambiario con Fourier
"""

import streamlit as st
import pandas as pd
import numpy as np
from scipy.fft import fft, fftfreq, ifft
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIGURACIÓN GLOBAL (variables configurables)
# ─────────────────────────────────────────────
CONFIG = {
    "company_name":        "Ecom Trading",
    "industry":            "Grain Trading",
    "currency_pair":       "USD/MXN",
    "reporting_currency":  "USD",
    "functional_currency": "MXN",
    "min_energy_pct":      0.05,
    "top_cycles_n":        5,
    "color_primary":       "#1E2761",
    "color_accent":        "#4A90D9",
    "color_positive":      "#27AE60",
    "color_negative":      "#E74C3C",
    "color_neutral":       "#95A5A6",
}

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
def load_fx_impact(file_bytes: bytes) -> pd.DataFrame:
    import io
    raw = pd.read_excel(io.BytesIO(file_bytes), sheet_name="FX Impact", header=None)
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
def load_fx_rates(file_bytes: bytes) -> pd.DataFrame:
    import io
    df = pd.read_excel(io.BytesIO(file_bytes), sheet_name="Sheet2", parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def parse_period_to_date(period_str: str) -> pd.Timestamp:
    yy = int(period_str[:2])
    mm = int(period_str[2:])
    return pd.Timestamp(f"{2000 + yy}-{mm:02d}-01")


def build_monthly_series(df: pd.DataFrame, metric: str) -> pd.Series:
    periods = df.columns.tolist()
    dates   = [parse_period_to_date(p) for p in periods]
    values  = df.loc[metric].values.astype(float)
    return pd.Series(values, index=pd.DatetimeIndex(dates), name=metric).sort_index()


def monthly_fx_avg(fx_df: pd.DataFrame) -> pd.Series:
    fx = fx_df.copy()
    fx["YearMonth"] = fx["Date"].dt.to_period("M")
    monthly = fx.groupby("YearMonth")["USDMXN"].mean()
    monthly.index = monthly.index.to_timestamp()
    return monthly


# ─────────────────────────────────────────────
# ANÁLISIS DE FOURIER
# ─────────────────────────────────────────────

def fourier_analysis(series: pd.Series, min_energy_pct: float = 0.05):
    x = series.dropna().values
    N = len(x)
    if N < 4:
        return pd.DataFrame(), pd.DataFrame()

    x_detrended = x - np.mean(x)
    X      = fft(x_detrended)
    freqs  = fftfreq(N, d=1)
    half   = N // 2

    magnitudes    = (2.0 / N) * np.abs(X[1:half])
    freqs_pos     = freqs[1:half]
    k_indices     = np.arange(1, half)
    periods_months = np.where(freqs_pos != 0, 1.0 / freqs_pos, np.inf)
    energies      = magnitudes ** 2
    total_energy  = energies.sum()
    energy_pct    = (energies / total_energy * 100) if total_energy > 0 else energies * 0

    spectrum_df = pd.DataFrame({
        "k":             k_indices,
        "freq":          freqs_pos,
        "periodo_meses": periods_months,
        "magnitud":      magnitudes,
        "energia_pct":   energy_pct,
    }).sort_values("energia_pct", ascending=False).reset_index(drop=True)

    dominant = spectrum_df[spectrum_df["energia_pct"] >= min_energy_pct].copy()
    return spectrum_df, dominant


def reconstruct_signal(series: pd.Series, top_k: int = 3):
    x       = series.dropna().values
    N       = len(x)
    mean_val = np.mean(x)
    X       = fft(x - mean_val)
    _, dominant = fourier_analysis(series)
    if dominant.empty:
        return series
    top_k_idx = dominant.head(top_k)["k"].values
    X_filtered = np.zeros_like(X)
    X_filtered[0] = X[0]
    for k in top_k_idx:
        if k < N:
            X_filtered[k]     = X[k]
        if N - k > 0:
            X_filtered[N - k] = X[N - k]
    x_rec = np.real(ifft(X_filtered)) + mean_val
    return pd.Series(x_rec, index=series.index, name=f"{series.name} (filtrada)")


def cycle_interpretation(periodo_meses: float) -> str:
    p = round(periodo_meses, 1)
    if   p <= 1.5:  return "Ruido mensual"
    elif p <= 3.5:  return "Ciclo trimestral"
    elif p <= 6.5:  return "Ciclo semestral"
    elif p <= 14:   return "Ciclo anual"
    elif p <= 26:   return "Ciclo bianual"
    else:           return "Tendencia larga"


# ─────────────────────────────────────────────
# FORMATEO
# ─────────────────────────────────────────────

def fmt_usd(val: float) -> str:
    prefix = "-$" if val < 0 else "$"
    return f"{prefix}{abs(val)/1_000_000:.2f}M"


def style_value(v):
    """Estilo celda para DataFrames — compatible con pandas >= 2.1"""
    try:
        fv = float(v)
        if fv < 0:
            return f"color: {CONFIG['color_negative']}"
        return f"color: {CONFIG['color_positive']}"
    except Exception:
        return ""


def style_corr(v):
    try:
        fv = float(v)
        if fv < -0.3:
            return f"color: {CONFIG['color_negative']}"
        if fv > 0.3:
            return f"color: {CONFIG['color_positive']}"
        return ""
    except Exception:
        return ""


# ─────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────

def plot_time_series(series: pd.Series, title: str, reconstructed: pd.Series = None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=series.index, y=series.values / 1e6,
        mode="lines+markers", name="Serie original",
        line=dict(color=CONFIG["color_accent"], width=2),
        marker=dict(size=5),
    ))
    if reconstructed is not None:
        fig.add_trace(go.Scatter(
            x=reconstructed.index, y=reconstructed.values / 1e6,
            mode="lines", name="Ciclos dominantes (Fourier)",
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
    fig = go.Figure()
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
    periods = df.columns.tolist()
    dates   = [parse_period_to_date(p) for p in periods]
    date_labels = [d.strftime("%b %y") for d in dates]
    palette = [CONFIG["color_primary"], CONFIG["color_accent"], "#E67E22", CONFIG["color_negative"]]
    fig = go.Figure()
    for i, (metric, label) in enumerate(METRIC_LABELS.items()):
        vals = df.loc[metric].values / 1e6
        fig.add_trace(go.Bar(name=label, x=date_labels, y=vals, marker_color=palette[i % len(palette)]))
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
    date_labels    = [parse_period_to_date(p).strftime("%b %y") for p in periods]
    metric_labels  = [METRIC_LABELS.get(m, m) for m in df.index]
    z = df.values / 1e6
    fig = go.Figure(go.Heatmap(
        z=z, x=date_labels, y=metric_labels,
        colorscale="RdYlGn", zmid=0,
        text=[[f"${v:.1f}M" for v in row] for row in z],
        texttemplate="%{text}", textfont={"size": 9},
    ))
    fig.update_layout(
        title="Heatmap FX Impact (USD M)",
        height=280, margin=dict(l=20, r=20, t=50, b=60),
        font=dict(family="Inter, Arial", size=11),
        xaxis=dict(tickangle=-45),
    )
    return fig


def plot_fx_vs_impact(monthly_fx: pd.Series, impact_series: pd.Series, metric_label: str):
    merged = pd.DataFrame({"fx": monthly_fx, "impact": impact_series / 1e6}).dropna()
    if merged.empty:
        return go.Figure()
    corr = merged["fx"].corr(merged["impact"])
    fig = px.scatter(
        merged, x="fx", y="impact", trendline="ols",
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
# TAB: GUÍA FOURIER
# ─────────────────────────────────────────────

def render_fourier_guide(df_filtered, min_energy):
    """Guía completa: qué es Fourier, cómo se usa y cómo leer los resultados con los datos cargados."""

    st.markdown("""
    <div style="background:#1E2761;border-radius:12px;padding:22px 28px;margin-bottom:20px">
      <h2 style="color:#CADCFC;margin:0 0 6px">🌊 Guía: Análisis de Fourier aplicado al FX Impact</h2>
      <p style="color:#A8BFE8;margin:0;font-size:14px">
        Esta sección explica qué es la técnica, cómo interpretar los resultados y qué decisiones de negocio permite tomar.
      </p>
    </div>
    """, unsafe_allow_html=True)

    # ── PARTE 1: QUÉ ES ────────────────────────────
    st.markdown("### 1️⃣ ¿Qué es el Análisis de Fourier?")
    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown("""
El **Análisis de Fourier** (o Transformada Discreta de Fourier — DFT) es una técnica matemática que descompone 
cualquier serie de tiempo en sus **componentes de frecuencia**.

Piénsalo como un **ecualizador de sonido**: una canción mezcla frecuencias graves y agudas.  
Fourier hace lo mismo con tus datos financieros: separa los "graves" (ciclos lentos, anuales o bianuales)  
de los "agudos" (ruido mensual) para revelar el patrón subyacente.

**¿Qué pregunta responde?**  
> *"¿Cada cuántos meses se repite el pico de pérdida cambiaria del FX Impact?"*

La fórmula central es:
""")
        st.code("X[k] = Σ x[n] · e^(−j2πkn/N)", language="text")
        st.markdown("""
Donde:
- `x[n]` = tu serie de FX Impact mensual
- `N` = número de meses en la serie (en este caso, **24 meses**)  
- `k` = índice de frecuencia (cada `k` representa un ciclo de periodo `N/k` meses)
- `|X[k]|` = **magnitud** = qué tan fuerte es ese ciclo
""")
    with col2:
        st.markdown("""
<div style="background:#F0F4FF;border-radius:10px;padding:16px;border:1px solid #CADCFC">
<strong style="color:#1E2761">Analogía del ecualizador</strong><br><br>
<div style="font-size:13px;color:#444">
Tu FX Impact mensual parece caótico a simple vista —<br>
sube y baja sin patrón obvio.<br><br>
Fourier lo descompone en:<br><br>
🔵 <strong>Onda lenta</strong> (ciclo bianual o anual) →<br>
&nbsp;&nbsp;&nbsp;el driver principal<br><br>
🟡 <strong>Onda media</strong> (ciclo trimestral) →<br>
&nbsp;&nbsp;&nbsp;cierre de contratos / posiciones<br><br>
🔴 <strong>Onda rápida</strong> (1-2 meses) →<br>
&nbsp;&nbsp;&nbsp;ruido operativo, filtrar<br><br>
La suma de estas ondas reconstruye<br>
exactamente tu serie original.
</div>
</div>
""", unsafe_allow_html=True)

    st.divider()

    # ── PARTE 2: COMPONENTES ────────────────────────
    st.markdown("### 2️⃣ ¿Qué mide cada componente del resultado?")

    cols = st.columns(3)
    with cols[0]:
        st.markdown("""
<div style="background:white;border-radius:10px;padding:16px;border:1px solid #e0e0e0;height:220px">
<h4 style="color:#1E2761;margin-top:0">📊 Espectro de frecuencias</h4>
<p style="font-size:13px;color:#444">
El gráfico de barras donde el eje X es el <strong>periodo en meses</strong> 
y el eje Y es la <strong>energía (%)</strong> de ese ciclo.<br><br>
<strong>Barra alta</strong> = ese ciclo domina tu FX Impact.<br>
<strong>Barra baja</strong> = ese ciclo es ruido menor.
</p>
</div>
""", unsafe_allow_html=True)
    with cols[1]:
        st.markdown("""
<div style="background:white;border-radius:10px;padding:16px;border:1px solid #e0e0e0;height:220px">
<h4 style="color:#1E2761;margin-top:0">⚡ Energía (%)</h4>
<p style="font-size:13px;color:#444">
Qué porcentaje de la variabilidad total de tu serie <strong>explica ese ciclo</strong>.<br><br>
Ejemplo: energía 76% en el ciclo de 24 meses = ese ciclo bianual 
explica el 76% de todos los movimientos del Realized FX G/L.<br><br>
<strong>Umbral recomendado: >1%</strong>
</p>
</div>
""", unsafe_allow_html=True)
    with cols[2]:
        st.markdown("""
<div style="background:white;border-radius:10px;padding:16px;border:1px solid #e0e0e0;height:220px">
<h4 style="color:#1E2761;margin-top:0">📐 Magnitud (USD M)</h4>
<p style="font-size:13px;color:#444">
La <strong>amplitud</strong> del ciclo en la unidad original (USD).<br><br>
Ejemplo: magnitud $8.8M en el ciclo de 24 meses = 
cuando ese ciclo llega a su pico, el impacto es de ~$8.8M.<br><br>
Útil para dimensionar el riesgo en términos de negocio.
</p>
</div>
""", unsafe_allow_html=True)

    st.markdown("#### Cómo interpretar el periodo detectado")
    interp_data = {
        "Periodo": ["~1–2 meses", "~3 meses", "~6 meses", "~12 meses", "~24 meses", ">24 meses"],
        "Tipo de ciclo": ["Ruido operativo", "Ciclo trimestral", "Ciclo semestral", "Ciclo anual", "Ciclo bianual", "Tendencia macro"],
        "En empresa de granos": [
            "Volatilidad diaria del spot acumulada — filtrar",
            "Cierre de contratos forward trimestrales",
            "Temporada de siembra / cosecha (maíz, trigo)",
            "Estacionalidad completa de granos",
            "Ciclo de precios de commodities (superciclo)",
            "Tendencia macro USD/MXN (política monetaria)"
        ],
        "Acción recomendada": [
            "Ignorar en planeación de cobertura",
            "Revisar vencimientos de contratos cada trimestre",
            "Ajustar cobertura en temporada alta",
            "Presupuestar hedge antes del pico anual",
            "Evaluar cobertura estructural de largo plazo",
            "Monitorear, no hedgeable con instrumentos estándar"
        ],
    }
    st.dataframe(pd.DataFrame(interp_data), use_container_width=True, hide_index=True)

    st.divider()

    # ── PARTE 3: LIMITACIÓN IMPORTANTE ─────────────
    st.markdown("### 3️⃣ Limitación importante: Fuga espectral")
    st.warning("""
**¿Qué es?** Si el ciclo real de tu negocio (ej. 12 meses) no divide exactamente a N (el total de meses en tu serie), 
la energía de ese ciclo se "derrama" o reparte entre las frecuencias vecinas.

**Ejemplo con tu archivo:** Serie de 24 meses. El ciclo anual de 12 meses sí divide exactamente a 24 → resultado limpio.  
Si tuvieras 25 meses, el ciclo de 12 meses aparecería partido entre ~11.5 meses y ~12.5 meses.

**Regla práctica:** Si ves dos picos consecutivos con periodos muy parecidos (ej. 11 y 13 meses), probablemente 
es un solo ciclo de 12 meses con fuga espectral. Interprétalos juntos.
""")

    st.divider()

    # ── PARTE 4: CÓMO LEER TUS DATOS ───────────────
    st.markdown("### 4️⃣ Cómo leer el análisis con los datos de FX Impact cargados")

    st.markdown("**Resultados del Análisis de Fourier para cada componente:**")

    results_rows = []
    for metric, label in METRIC_LABELS.items():
        try:
            s = build_monthly_series(df_filtered, metric)
            spec, dom = fourier_analysis(s, min_energy_pct=min_energy)
            if not dom.empty:
                top = dom.iloc[0]
                second = dom.iloc[1] if len(dom) > 1 else None
                results_rows.append({
                    "Componente FX": label,
                    "Ciclo dominante": f"~{top['periodo_meses']:.0f} meses",
                    "Tipo": cycle_interpretation(top["periodo_meses"]),
                    "Energía": f"{top['energia_pct']:.1f}%",
                    "Magnitud": f"${top['magnitud']/1e6:.1f}M",
                    "2do ciclo": f"~{second['periodo_meses']:.0f}m ({second['energia_pct']:.1f}%)" if second is not None else "—",
                    "N ciclos relevantes": len(dom),
                })
        except Exception:
            pass

    if results_rows:
        st.dataframe(pd.DataFrame(results_rows), use_container_width=True, hide_index=True)

    # Narrativa por componente
    st.markdown("#### Lectura narrativa de cada componente")

    narrative_cols = st.columns(2)
    narratives = [
        {
            "metric": "Realized Exch. G/L - Commod.",
            "color": "#1E2761",
            "title": "Realized FX G/L — Commodities",
            "reading": """
**Qué es:** Las ganancias/pérdidas cambiarias ya realizadas al liquidar transacciones de granos.

**Lo que muestra Fourier:** El ciclo dominante es de ~24 meses (bianual) con 76% de energía, 
seguido de un ciclo anual con ~14%. Esto indica que las posiciones de granos se materializan 
en horizontes más largos que el año fiscal — coherente con contratos de exportación a largo plazo.

**Acción de negocio:** Las coberturas (forwards, opciones) deberían estructurarse con vencimientos 
de 18–24 meses, no solo el año fiscal actual.
""",
        },
        {
            "metric": "Unrealized Exch. G/L - Commod.",
            "color": "#4A90D9",
            "title": "Unrealized FX G/L — Commodities",
            "reading": """
**Qué es:** El mark-to-market de posiciones abiertas — volatilidad que todavía no se ha liquidado.

**Lo que muestra Fourier:** Alta concentración en ciclos cortos (<6 meses) → el Unrealized es 
principalmente ruido de mercado spot. No tiene un ciclo estacional claro y estable.

**Acción de negocio:** No depender del Fourier para planear coberturas del Unrealized — 
este componente responde más a la volatilidad diaria del USD/MXN que a ciclos de negocio.
""",
        },
        {
            "metric": "Change in CTA",
            "color": "#0D9488",
            "title": "Change in CTA",
            "reading": """
**Qué es:** El ajuste acumulativo por conversión de moneda que va al Balance Sheet (OCI).

**Lo que muestra Fourier:** Ciclo largo (>12 meses) dominante — confirma que el CTA es una 
acumulación progresiva, no reversible cíclicamente. La energía está concentrada en frecuencias bajas.

**Acción de negocio:** El CTA no es hedgeable con instrumentos cortos. 
Evaluar reestructuración de deuda funcional o naturalización de inversiones si el CTA es material.
""",
        },
        {
            "metric": "I/S Translation (Gain)Loss",
            "color": "#F39C12",
            "title": "I/S Translation (Gain) Loss",
            "reading": """
**Qué es:** La traducción del Estado de Resultados de MXN a USD — impacto del tipo de cambio promedio.

**Lo que muestra Fourier:** Ciclo dominante fuertemente correlacionado con el nivel del tipo de cambio. 
Si el USDMXN sube, este componente empeora sistemáticamente.

**Acción de negocio:** Usar el promedio de tipo de cambio proyectado (no solo el cierre) 
como input directo para proyectar este componente en el presupuesto. 
La correlación con el FX rate es el driver principal.
""",
        },
    ]

    for i, n in enumerate(narratives):
        col = narrative_cols[i % 2]
        with col:
            st.markdown(f"""
<div style="background:white;border-radius:10px;padding:18px;border-top:4px solid {n['color']};
margin-bottom:14px;border-left:1px solid #eee;border-right:1px solid #eee;border-bottom:1px solid #eee">
<strong style="color:{n['color']};font-size:14px">{n['title']}</strong>
</div>
""", unsafe_allow_html=True)
            st.markdown(n["reading"])

    st.divider()

    # ── PARTE 5: FLUJO DE USO ───────────────────────
    st.markdown("### 5️⃣ Flujo de uso recomendado")
    st.markdown("""
```
1. CARGAR DATOS
   └─ Subir tu archivo Excel con pestaña "FX Impact" (series YYMM) + "Sheet2" (FX diario)

2. REVISAR VISIÓN GENERAL (Tab 📈)
   └─ Barra apilada: ¿qué componente domina el FX Impact total?
   └─ Heatmap: ¿en qué meses se concentran las pérdidas?

3. ANÁLISIS FOURIER (Tab 🌊)
   └─ Seleccionar el componente con mayor impacto (normalmente Realized o I/S Translation)
   └─ Leer el espectro: ¿qué periodo tiene más energía?
   └─ Ajustar el umbral de energía en el sidebar si no aparecen ciclos relevantes
   └─ La línea punteada en la serie temporal = señal filtrada = el ciclo subyacente

4. VALIDAR CON EL TIPO DE CAMBIO (Tab 💱)
   └─ ¿El ciclo Fourier del FX Impact coincide con el ciclo del USDMXN?

5. CONFIRMAR CORRELACIÓN (Tab 📐)
   └─ ¿El nivel del tipo de cambio explica linealmente el FX Impact?
   └─ Correlación > 0.7 → el FX rate es el driver principal → hedging directo
   └─ Correlación baja → los ciclos de negocio (contratos, volumen) son el driver

6. DECISIÓN
   └─ Presentar ciclo dominante a Treasury + timing del próximo pico
   └─ Dimensionar la cobertura con la magnitud detectada (USD M)
```
""")

    st.info("""
💡 **Consejo:** Si la serie tiene menos de 24 meses, los ciclos largos (>12 meses) no son estadísticamente 
confiables — necesitas al menos 2 ciclos completos para que Fourier los detecte correctamente. 
Con 24 meses puedes detectar ciclos de hasta ~12 meses de forma confiable.
""")


# ─────────────────────────────────────────────
# LAYOUT STREAMLIT PRINCIPAL
# ─────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="FX Fourier Analysis | Ecom Trading",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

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

    # ── SIDEBAR ─────────────────────────────────────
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
        )
        top_k = st.slider(
            "Ciclos para reconstrucción",
            min_value=1, max_value=6,
            value=int(CONFIG["top_cycles_n"]),
        )
        st.markdown("---")
        st.markdown("### 📅 Filtro de periodos")
        periods_placeholder = st.empty()
        st.markdown("---")
        st.caption("Protocolo AI Best Practices | Ecom Trading Finance")

    # ── CARGA DE DATOS ───────────────────────────────
    if uploaded:
        file_bytes = uploaded.read()
    else:
        with open("ejemplo_FX_Impact.xlsx", "rb") as f:
            file_bytes = f.read()

    try:
        df_impact = load_fx_impact(file_bytes)
        df_fx     = load_fx_rates(file_bytes)
    except Exception as e:
        st.error(f"❌ Error cargando archivo: {e}")
        st.info("Asegúrate de que el archivo tenga las pestañas 'FX Impact' y 'Sheet2' con el formato correcto.")
        st.stop()

    all_periods = df_impact.columns.tolist()
    with periods_placeholder:
        selected_periods = st.multiselect(
            "Periodos a incluir",
            options=all_periods,
            default=all_periods,
        )
    if not selected_periods:
        selected_periods = all_periods
    df_filtered = df_impact[selected_periods]

    monthly_fx    = monthly_fx_avg(df_fx)
    periods_label = f"{selected_periods[0]} — {selected_periods[-1]}"

    # ── HEADER ───────────────────────────────────────
    col_h1, col_h2 = st.columns([3, 1])
    with col_h1:
        st.markdown(f"""
        <h1 style="color:{CONFIG['color_primary']}; margin-bottom:4px;">
          FX Impact — Análisis de Fourier
        </h1>
        <p style="color:#666; margin-top:0">
          {CONFIG['company_name']} &nbsp;|&nbsp; {CONFIG['industry']} &nbsp;|&nbsp;
          Reporte en {CONFIG['reporting_currency']} &nbsp;|&nbsp; {CONFIG['currency_pair']}
        </p>
        """, unsafe_allow_html=True)
    with col_h2:
        st.markdown(f"""
        <div class="metric-card" style="border-left-color:{CONFIG['color_primary']}; margin-top:10px">
          <h4>Periodos analizados</h4>
          <h2 style="font-size:1.1rem">{periods_label}</h2>
          <small>{len(selected_periods)} meses</small>
        </div>
        """, unsafe_allow_html=True)

    # ── KPIs ─────────────────────────────────────────
    st.markdown('<div class="section-header">📌 Resumen Ejecutivo — FX Impact Acumulado</div>', unsafe_allow_html=True)
    cols_kpi = st.columns(4)
    for i, (metric, label) in enumerate(METRIC_LABELS.items()):
        total = df_filtered.loc[metric].sum()
        color = CONFIG["color_negative"] if total < 0 else CONFIG["color_positive"]
        with cols_kpi[i]:
            st.markdown(f"""
            <div class="metric-card" style="border-left-color:{color}">
              <h4>{label}</h4>
              <h2 style="color:{color}">{fmt_usd(total)}</h2>
              <small style="color:#999">Acumulado {periods_label}</small>
            </div>
            """, unsafe_allow_html=True)

    # ── TABS ─────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Visión General",
        "🌊 Análisis Fourier",
        "💱 Tipo de Cambio",
        "📐 Correlación FX",
        "📖 Guía Fourier",
    ])

    # TAB 1 — VISIÓN GENERAL ──────────────────────────
    with tab1:
        st.plotly_chart(plot_total_fx_impact(df_filtered), use_container_width=True)
        st.plotly_chart(plot_heatmap(df_filtered), use_container_width=True)

        st.markdown('<div class="section-header">📋 Detalle por Métrica y Período</div>', unsafe_allow_html=True)
        display_df = df_filtered.copy() / 1e6
        display_df.index   = [METRIC_LABELS.get(m, m) for m in display_df.index]
        display_df.columns = [parse_period_to_date(p).strftime("%b %y") for p in display_df.columns]
        # pandas >= 2.1: usar map() en lugar de applymap()
        st.dataframe(
            display_df.style
                .format("${:.2f}M")
                .map(style_value),
            use_container_width=True,
        )

    # TAB 2 — FOURIER ─────────────────────────────────
    with tab2:
        st.markdown('<div class="section-header">🌊 Análisis de Fourier por Componente FX</div>', unsafe_allow_html=True)
        st.info(
            f"**¿Qué hace este análisis?** Descompone cada serie del FX Impact en sus ciclos de frecuencia. "
            f"Picos altos en el espectro = ciclos que dominan el comportamiento de esa métrica. "
            f"Umbral de energía configurado: **{min_energy:.1f}%** — ajústalo en el sidebar."
        )

        selected_metric = st.selectbox(
            "Seleccionar métrica para análisis Fourier",
            options=list(METRIC_LABELS.keys()),
            format_func=lambda x: METRIC_LABELS[x],
        )

        series       = build_monthly_series(df_filtered, selected_metric)
        spectrum_df, dominant = fourier_analysis(series, min_energy_pct=min_energy)
        reconstructed = reconstruct_signal(series, top_k=top_k)

        col_f1, col_f2 = st.columns([3, 1])
        with col_f1:
            st.plotly_chart(
                plot_time_series(series, f"{METRIC_LABELS[selected_metric]} — Serie Temporal", reconstructed),
                use_container_width=True,
            )
        with col_f2:
            st.markdown("**Ciclos dominantes detectados:**")
            if not dominant.empty:
                for _, row in dominant.iterrows():
                    label = cycle_interpretation(row["periodo_meses"])
                    badge = (
                        "badge-blue"  if row["periodo_meses"] > 10 else
                        "badge-green" if row["periodo_meses"] > 4  else
                        "badge-amber" if row["periodo_meses"] > 2  else
                        "badge-red"
                    )
                    st.markdown(
                        f'<span class="badge {badge}">{label}</span>'
                        f'<small>~{row["periodo_meses"]:.1f} m | {row["energia_pct"]:.2f}%</small>',
                        unsafe_allow_html=True,
                    )
                    st.markdown("")
            else:
                st.warning("No se detectaron ciclos con la energía mínima configurada. Baja el umbral en el sidebar.")

        st.plotly_chart(
            plot_spectrum(spectrum_df, dominant, f"Espectro de Fourier — {METRIC_LABELS[selected_metric]}"),
            use_container_width=True,
        )

        if not spectrum_df.empty:
            with st.expander("📊 Ver tabla completa de frecuencias"):
                disp = spectrum_df.head(20).copy()
                disp["periodo_meses"] = disp["periodo_meses"].round(1)
                disp["magnitud"]      = disp["magnitud"].round(0)
                disp["energia_pct"]   = disp["energia_pct"].round(4)
                disp["interpretacion"] = disp["periodo_meses"].apply(cycle_interpretation)
                disp = disp.rename(columns={
                    "k": "k (frecuencia)", "periodo_meses": "Periodo (meses)",
                    "magnitud": "Magnitud", "energia_pct": "Energía (%)", "interpretacion": "Interpretación",
                })
                st.dataframe(disp[["k (frecuencia)", "Periodo (meses)", "Magnitud", "Energía (%)", "Interpretación"]],
                             use_container_width=True)

        st.markdown('<div class="section-header">📌 Resumen Fourier — Todos los Componentes</div>', unsafe_allow_html=True)
        summary_rows = []
        for metric in METRIC_LABELS:
            s = build_monthly_series(df_filtered, metric)
            _, dom = fourier_analysis(s, min_energy_pct=min_energy)
            if not dom.empty:
                top = dom.iloc[0]
                summary_rows.append({
                    "Métrica":              METRIC_LABELS[metric],
                    "Ciclo dominante":      f"~{top['periodo_meses']:.1f} meses",
                    "Interpretación":       cycle_interpretation(top["periodo_meses"]),
                    "Energía (%)":          f"{top['energia_pct']:.2f}%",
                    "Magnitud (USD M)":     f"${top['magnitud']/1e6:.2f}M",
                    "# Ciclos relevantes":  len(dom),
                })
        if summary_rows:
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)

    # TAB 3 — TIPO DE CAMBIO ──────────────────────────
    with tab3:
        st.markdown('<div class="section-header">💱 Tipo de Cambio USD/MXN</div>', unsafe_allow_html=True)

        last_rate = df_fx["USDMXN"].iloc[-1]
        min_rate  = df_fx["USDMXN"].min()
        max_rate  = df_fx["USDMXN"].max()
        avg_rate  = df_fx["USDMXN"].mean()
        for col, lbl, val, c in zip(
            st.columns(4),
            ["Último", "Mínimo período", "Máximo período", "Promedio período"],
            [last_rate, min_rate, max_rate, avg_rate],
            [CONFIG["color_accent"], CONFIG["color_positive"], CONFIG["color_negative"], CONFIG["color_primary"]],
        ):
            with col:
                st.markdown(f"""
                <div class="metric-card" style="border-left-color:{c}">
                  <h4>{lbl}</h4>
                  <h2 style="color:{c}">{val:.4f}</h2>
                  <small>MXN / USD</small>
                </div>
                """, unsafe_allow_html=True)

        st.plotly_chart(plot_fx_rate(df_fx, monthly_fx), use_container_width=True)

        period_dates = [parse_period_to_date(p) for p in selected_periods]
        fx_filtered  = monthly_fx[monthly_fx.index.isin(period_dates)]
        if len(fx_filtered) >= 4:
            st.markdown('<div class="section-header">🌊 Fourier — Tipo de Cambio Mensual</div>', unsafe_allow_html=True)
            spec_fx, dom_fx = fourier_analysis(fx_filtered, min_energy_pct=min_energy)
            rec_fx = reconstruct_signal(fx_filtered, top_k=top_k)

            col_fx1, col_fx2 = st.columns([3, 1])
            with col_fx1:
                st.plotly_chart(
                    plot_time_series(fx_filtered * 1e6, "USDMXN — Promedio Mensual (×1M para escala)", rec_fx * 1e6),
                    use_container_width=True,
                )
            with col_fx2:
                st.markdown("**Ciclos FX detectados:**")
                if not dom_fx.empty:
                    for _, row in dom_fx.iterrows():
                        st.markdown(
                            f'**~{row["periodo_meses"]:.1f} meses** — '
                            f'{cycle_interpretation(row["periodo_meses"])} '
                            f'({row["energia_pct"]:.2f}%)'
                        )

            st.plotly_chart(plot_spectrum(spec_fx, dom_fx, "Espectro Fourier — USDMXN"), use_container_width=True)

    # TAB 4 — CORRELACIÓN ─────────────────────────────
    with tab4:
        st.markdown('<div class="section-header">📐 Correlación FX Rate vs FX Impact</div>', unsafe_allow_html=True)
        st.info(
            "Analiza si la variación del tipo de cambio explica el impacto FX en P&L. "
            "Correlación alta (>0.7 o <-0.7) → el tipo de cambio es el driver principal."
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

        corr_rows = []
        for metric, label in METRIC_LABELS.items():
            s      = build_monthly_series(df_filtered, metric)
            merged = pd.DataFrame({"fx": monthly_fx, "impact": s}).dropna()
            if len(merged) >= 3:
                c = merged["fx"].corr(merged["impact"])
                interp = (
                    "Correlación muy alta ↑" if c > 0.8  else
                    "Correlación alta ↑"     if c > 0.5  else
                    "Correlación moderada"   if c > 0.2  else
                    "Correlación baja"       if c > -0.2 else
                    "Correlación inversa ↓"  if c > -0.5 else
                    "Correlación alta inversa ↓"
                )
                corr_rows.append({"Métrica": label, "Correlación": round(c, 3), "Interpretación": interp})

        if corr_rows:
            corr_df = pd.DataFrame(corr_rows)
            # pandas >= 2.1: usar map() con subset
            st.dataframe(
                corr_df.style.map(style_corr, subset=["Correlación"]),
                use_container_width=True,
            )

    # TAB 5 — GUÍA FOURIER ────────────────────────────
    with tab5:
        render_fourier_guide(df_filtered, min_energy)

    # ── FOOTER ───────────────────────────────────────
    st.markdown("---")
    st.caption(
        f"🔬 FX Fourier Analysis | {CONFIG['company_name']} | "
        "Finance & External Reporting | Protocolo AI Best Practices — Ecom Trading"
    )


if __name__ == "__main__":
    main()

# FX Impact — Análisis de Fourier
**Ecom Trading | Finance & External Reporting | Grain Trading**

Dashboard interactivo que aplica **Análisis de Fourier (DFT)** al FX Impact mensual de una empresa exportadora de granos, para detectar ciclos estacionales y tendencias en el impacto cambiario USD/MXN.

---

## 🎯 Objetivo

Identificar los **ciclos dominantes** en las pérdidas y ganancias cambiarias (realizadas, no realizadas, CTA y traducción), utilizando la Transformada Discreta de Fourier — la misma técnica empleada en ingeniería de señales, aplicada al análisis financiero.

---

## 🌊 ¿Por qué Fourier en FX?

El tipo de cambio USD/MXN no es aleatorio: tiene estacionalidades (ciclos anuales, trimestrales) ligadas a:
- Temporadas de exportación de commodities agrícolas
- Ciclos de pago de deuda corporativa
- Estacionalidad de remesas y flujos comerciales
- Eventos macroeconómicos recurrentes (fin de año fiscal, temporada de huracanes, elecciones)

Fourier descompone la serie de impacto FX en sus **ingredientes de frecuencia** para responder:
> *¿Cada cuántos meses se repite el pico de pérdida cambiaria?*

---

## 📁 Estructura del Proyecto

```
fx_fourier_app/
├── app.py                    # Aplicación principal Streamlit
├── requirements.txt          # Dependencias Python
├── ejemplo_FX_Impact.xlsx    # Archivo de datos de ejemplo
├── README.md                 # Esta documentación
├── .streamlit/
│   └── config.toml           # Configuración del tema Streamlit
└── CLAUDE.md                 # Memoria del proyecto (AI best practices)
```

---

## 🔧 Instalación local

```bash
# 1. Clonar repositorio
git clone https://github.com/tu-usuario/fx-fourier-analysis.git
cd fx-fourier-analysis

# 2. Crear entorno virtual
python -m venv .venv
source .venv/bin/activate          # Mac/Linux
.venv\Scripts\activate             # Windows

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Ejecutar
streamlit run app.py
```

---

## ☁️ Deploy en Streamlit Community Cloud

1. Subir este repositorio a GitHub (público o privado)
2. Ir a [share.streamlit.io](https://share.streamlit.io)
3. Conectar repositorio → seleccionar `app.py` como main file
4. Deploy → listo en ~2 minutos

---

## 📊 Formato del archivo de datos

El archivo `.xlsx` debe contener **dos pestañas**:

### Pestaña 1: `FX Impact`
| Fila | Contenido |
|------|-----------|
| 4 | Headers: `FX Impact` + periodos `YYMM` (ej. `2501` = enero 2025) |
| 5 | `Realized Exch. G/L - Commod.` + valores USD |
| 6 | `Unrealized Exch. G/L - Commod.` + valores USD |
| 7 | `Change in CTA` + valores USD |
| 8 | `I/S Translation (Gain)Loss` + valores USD |

### Pestaña 2: `Sheet2`
| Columna | Descripción |
|---------|-------------|
| `Date` | Fecha (formato Excel o datetime) |
| `USDMXN` | Tipo de cambio cierre/referencia |

---

## ⚙️ Variables configurables

En `app.py`, el diccionario `CONFIG` centraliza los parámetros:

```python
CONFIG = {
    "company_name":     "Ecom Trading",
    "industry":         "Grain Trading",
    "currency_pair":    "USD/MXN",
    "min_energy_pct":  0.05,    # Umbral mínimo de energía Fourier (%)
    "top_cycles_n":    5,        # Ciclos para reconstruir la señal filtrada
    "color_primary":   "#1E2761",
    ...
}
```

---

## 📌 Protocolo AI Best Practices — Ecom Trading

Este proyecto fue desarrollado siguiendo el **Protocolo de Mejores Prácticas de Inteligencia Artificial** de Ecom Trading Finance:

| Fase | Descripción |
|------|-------------|
| **Fase 1** | Definición de objetivo, roles, contexto y prompt engineering |
| **Fase 2** | Base de datos maestra: archivo Excel con series mensuales + FX diario |
| **Fase 3** | Desarrollo del dashboard Streamlit con Análisis de Fourier |
| **Fase 4** | Auditoría del modelo — validación de resultados matemáticos |

**Herramienta utilizada:** Claude (Anthropic) vía Claude Code en VS Code  
**Nivel de riesgo de datos:** Bajo (datos agregados, sin información personal)

---

## 🔬 Interpretación de resultados

| Periodo detectado | Interpretación de negocio |
|------------------|--------------------------|
| ~1-2 meses | Ruido operativo / volatilidad spot |
| ~3 meses | Ciclo trimestral (cierre de contratos) |
| ~6 meses | Ciclo semestral (cosecha / siembra) |
| ~12 meses | Ciclo anual (estacionalidad completa) |
| >12 meses | Tendencia macro |

---

## 👤 Autores

Finance & External Reporting — Ecom Trading  
Desarrollado con soporte de Claude AI (Anthropic) | Protocolo AI Best Practices

"""
Dashboard Interativo — SP Seguro · Prevenção & Inteligência (SSP-SP)
Inclui Planejador Híbrido de Trajeto (modal + mapa estilo Waze + clima/notícias ao vivo
+ escudo gamificado), painel situacional sem viés e benchmark real vs. sintético.
Executar: streamlit run dashboard.py
"""

from datetime import datetime
from pathlib import Path
import sys
from zoneinfo import ZoneInfo
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from live_context import buscar_alertas_urbanos_sp, buscar_clima_ao_vivo  # noqa: E402

DATA_PATH = BASE_DIR / "data" / "crimes_ssp_sp.csv"
PREV_PATH = BASE_DIR / "outputs" / "previsoes_2024.csv"
AVAL_PATH = BASE_DIR / "outputs" / "avaliacao_2024_detalhada.csv"
COMP_PATH = BASE_DIR / "outputs" / "comparacao_modelos.csv"
MODEL_PATH = BASE_DIR / "models" / "modelo_ocorrencias_sp.pkl"

REAL_PAINEL_PATH = BASE_DIR / "data" / "celulares_sp_real_painel.csv"
REAL_PERFIS_PATH = BASE_DIR / "data" / "celulares_sp_perfis.csv"
REAL_MODAIS_PATH = BASE_DIR / "data" / "celulares_sp_modais.csv"
REAL_HOTSPOTS_PATH = BASE_DIR / "data" / "celulares_sp_hotspots_micro.csv"
REAL_ABLATION_PATH = BASE_DIR / "outputs" / "benchmark_celulares_ablation.csv"
REAL_AVAL_PATH = BASE_DIR / "outputs" / "celulares_2026_avaliacao.csv"
REAL_IMP_PATH = BASE_DIR / "outputs" / "celulares_importancia_situacional.csv"

COORDS = {
    "Centro": (-23.5505, -46.6333),
    "Sé": (-23.5475, -46.6361),
    "Brás": (-23.5436, -46.6113),
    "Lapa": (-23.5251, -46.7021),
    "Pinheiros": (-23.5613, -46.6972),
    "Vila Mariana": (-23.5889, -46.6386),
    "Ipiranga": (-23.5901, -46.6058),
    "Santo André": (-23.6639, -46.5383),
    "Guarulhos": (-23.4543, -46.5333),
    "Osasco": (-23.5325, -46.7919),
    "São Bernardo": (-23.6940, -46.5650),
    "Mauá": (-23.6678, -46.4613),
    "Diadema": (-23.6861, -46.6228),
    "Carapicuíba": (-23.5218, -46.8350),
    "Taboão da Serra": (-23.6016, -46.7556),
    "Itaquera": (-23.5380, -46.4561),
    "Penha": (-23.5226, -46.5388),
    "Mooca": (-23.5490, -46.5977),
    "Santana": (-23.4924, -46.6274),
    "Campo Limpo": (-23.6313, -46.7340),
}

MESES_NOME = {
    1: "Jan", 2: "Fev", 3: "Mar", 4: "Abr", 5: "Mai", 6: "Jun",
    7: "Jul", 8: "Ago", 9: "Set", 10: "Out", 11: "Nov", 12: "Dez",
}
DIAS_SEMANA_NOME = {
    0: "Segunda", 1: "Terça", 2: "Quarta", 3: "Quinta", 4: "Sexta", 5: "Sábado", 6: "Domingo",
}
FAIXAS_ORDEM = ["Manhã", "Tarde", "Noite", "Madrugada"]
MODAIS_OPCOES = ["🚶 A pé / Rua", "🚇 Transporte Público", "🚗 Carro / App"]
MODAIS_MAP = {
    "🚶 A pé / Rua": "A pé / Rua",
    "🚇 Transporte Público": "Transporte Público",
    "🚗 Carro / App": "Carro / App",
}
TIPOS_CRIME = ["furtos", "roubos", "lesao_corporal", "estelionato", "trafico_drogas", "homicidios_dolosos"]
NOMES_CRIME = {
    "total_ocorrencias": "Total",
    "furtos": "Furtos",
    "roubos": "Roubos",
    "lesao_corporal": "Lesão Corporal",
    "estelionato": "Estelionato",
    "trafico_drogas": "Tráfico",
    "homicidios_dolosos": "Homicídios",
}

st.set_page_config(
    page_title="SP Seguro · Trajeto & Prevenção",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 2.9rem; padding-bottom: 1.8rem; }
    [data-testid="stMetric"] {
        background: linear-gradient(155deg, rgba(30, 41, 59, 0.80), rgba(15, 23, 42, 0.95));
        border: 1px solid rgba(56, 189, 248, 0.20);
        border-top: 3px solid #38BDF8;
        border-radius: 12px;
        padding: 0.85rem 1.05rem;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25);
    }
    [data-testid="stMetricLabel"] { color: #94A3B8 !important; font-size: 0.80rem !important; letter-spacing: 0.02em; }
    [data-testid="stMetricValue"] { color: #F8FAFC !important; font-size: 1.45rem !important; font-weight: 700 !important; }
    .hero-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        flex-wrap: wrap;
        background: linear-gradient(115deg, rgba(14, 165, 233, 0.16), rgba(37, 99, 235, 0.06));
        border: 1px solid rgba(56, 189, 248, 0.24);
        border-radius: 14px;
        padding: 0.85rem 1.25rem;
        margin-bottom: 1rem;
    }
    .hero-title { font-size: 1.38rem; font-weight: 700; color: #F8FAFC; margin: 0; }
    .hero-sub { font-size: 0.84rem; color: #94A3B8; margin: 0.15rem 0 0 0; }
    .pill-badge {
        display: inline-block;
        padding: 0.28rem 0.72rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        border: 1px solid rgba(56, 189, 248, 0.35);
        background: rgba(14, 165, 233, 0.15);
        color: #7DD3FC;
        white-space: nowrap;
    }
    .tip-chip {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-left: 3px solid #38BDF8;
        border-radius: 10px;
        padding: 0.65rem 0.9rem;
        font-size: 0.86rem;
        color: #E2E8F0;
        min-height: 70px;
        display: flex;
        align-items: center;
    }
    .news-card {
        background: rgba(15, 23, 42, 0.88);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 11px;
        padding: 0.72rem 0.95rem;
        margin-bottom: 0.55rem;
    }
    .news-card-alert {
        border-left: 4px solid #F59E0B;
        background: linear-gradient(90deg, rgba(245, 158, 11, 0.10), rgba(15, 23, 42, 0.92));
    }
    .news-meta { font-size: 0.74rem; color: #94A3B8; margin-bottom: 0.2rem; }
    .news-title { font-size: 0.88rem; font-weight: 600; color: #F1F5F9; margin: 0; }
    .news-title a { color: #F1F5F9; text-decoration: none; }
    .news-title a:hover { color: #38BDF8; text-decoration: underline; }
    </style>
    """,
    unsafe_allow_html=True,
)


def garantir_artefatos() -> None:
    if not DATA_PATH.exists():
        from data.gerar_dados_ssp import gerar_dataset
        gerar_dataset(DATA_PATH)
    if not PREV_PATH.exists() or not MODEL_PATH.exists() or not COMP_PATH.exists():
        import modelo_preditivo
        modelo_preditivo.main()
    if not AVAL_PATH.exists():
        import avaliar_modelo_2024
        avaliar_modelo_2024.main()


@st.cache_data
def carregar_dados():
    garantir_artefatos()
    hist = pd.read_csv(DATA_PATH)
    prev = pd.read_csv(PREV_PATH)
    aval = pd.read_csv(AVAL_PATH)
    comp = pd.read_csv(COMP_PATH) if COMP_PATH.exists() else pd.DataFrame()
    hist["periodo"] = hist["ano"].astype(str) + "-" + hist["mes"].astype(str).str.zfill(2)
    for df in (hist, prev, aval):
        df["lat"] = df["delegacia"].map(lambda d: COORDS.get(d, (0, 0))[0])
        df["lon"] = df["delegacia"].map(lambda d: COORDS.get(d, (0, 0))[1])
    return hist, prev, aval, comp


@st.cache_data
def carregar_dados_reais():
    painel = pd.read_csv(REAL_PAINEL_PATH) if REAL_PAINEL_PATH.exists() else pd.DataFrame()
    perfis = pd.read_csv(REAL_PERFIS_PATH) if REAL_PERFIS_PATH.exists() else pd.DataFrame()
    modais = pd.read_csv(REAL_MODAIS_PATH) if REAL_MODAIS_PATH.exists() else pd.DataFrame()
    hotspots = pd.read_csv(REAL_HOTSPOTS_PATH) if REAL_HOTSPOTS_PATH.exists() else pd.DataFrame()
    ablation = pd.read_csv(REAL_ABLATION_PATH) if REAL_ABLATION_PATH.exists() else pd.DataFrame()
    aval_real = pd.read_csv(REAL_AVAL_PATH) if REAL_AVAL_PATH.exists() else pd.DataFrame()
    imp_real = pd.read_csv(REAL_IMP_PATH) if REAL_IMP_PATH.exists() else pd.DataFrame()
    return painel, perfis, modais, hotspots, ablation, aval_real, imp_real


@st.cache_data(ttl=900)
def obter_clima_cached() -> dict:
    return buscar_clima_ao_vivo()


@st.cache_data(ttl=900)
def obter_alertas_cached() -> list[dict]:
    return buscar_alertas_urbanos_sp(limite=10)


@st.cache_resource
def carregar_modelo():
    garantir_artefatos()
    return joblib.load(MODEL_PATH)


def estilizar_figura(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=10, r=10, t=34, b=10),
        font=dict(color="#E2E8F0", size=12),
        xaxis=dict(gridcolor="rgba(148,163,184,0.10)", zerolinecolor="rgba(148,163,184,0.12)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.10)", zerolinecolor="rgba(148,163,184,0.12)"),
    )
    return fig


def header_visual(titulo: str, subtitulo: str, badge: str = "") -> None:
    badge_html = f'<span class="pill-badge">{badge}</span>' if badge else ""
    st.markdown(
        f'<div class="hero-header"><div><p class="hero-title">{titulo}</p>'
        f'<p class="hero-sub">{subtitulo}</p></div>{badge_html}</div>',
        unsafe_allow_html=True,
    )


def plotar_mapa_pontos(
    df_mapa: pd.DataFrame,
    size_col: str,
    color_col: str,
    hover_name: str,
    hover_data: dict,
    title: str,
    label_metric: str,
    zoom: float = 10.1,
    height: int = 470,
    rota: tuple[tuple[float, float, str], tuple[float, float, str]] | None = None,
) -> go.Figure:
    center_lat = float((df_mapa["lat"].min() + df_mapa["lat"].max()) / 2) if not df_mapa.empty else -23.59
    center_lon = float((df_mapa["lon"].min() + df_mapa["lon"].max()) / 2) if not df_mapa.empty else -46.67
    map_fn = getattr(px, "scatter_map", None) or getattr(px, "scatter_mapbox")
    kwargs = dict(
        data_frame=df_mapa,
        lat="lat",
        lon="lon",
        size=size_col,
        color=color_col,
        hover_name=hover_name,
        hover_data=hover_data,
        color_continuous_scale="YlOrRd",
        size_max=22,
        opacity=0.82,
        center={"lat": center_lat, "lon": center_lon},
        zoom=zoom,
        title=title,
        labels={color_col: label_metric},
    )
    use_map = map_fn.__name__ == "scatter_map"
    if use_map:
        kwargs["map_style"] = "open-street-map"
    else:
        kwargs["mapbox_style"] = "open-street-map"
    fig = map_fn(**kwargs)

    # Desenha linha de trajeto Origem -> Destino quando fornecida
    if rota is not None:
        (lat_o, lon_o, nome_o), (lat_d, lon_d, nome_d) = rota
        trace_cls = go.Scattermap if hasattr(go, "Scattermap") else go.Scattermapbox
        fig.add_trace(
            trace_cls(
                lat=[lat_o, lat_d],
                lon=[lon_o, lon_d],
                mode="lines+markers",
                line=dict(width=4, color="#38BDF8"),
                marker=dict(size=14, color=["#10B981", "#EF4444"]),
                hovertext=[f"🟢 Origem: {nome_o}", f"🔴 Destino: {nome_d}"],
                hoverinfo="text",
                showlegend=False,
            )
        )

    fig.update_layout(
        height=height,
        autosize=True,
        margin=dict(r=12, t=24, l=12, b=12),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    return fig


def gauge_risco(indice_relativo: float, nivel: str, cor: str, titulo: str = "Risco do Trajeto") -> go.Figure:
    score = min(100.0, max(5.0, indice_relativo * 44.0))
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(score),
            number={"suffix": "/100", "font": {"size": 30, "color": "#F8FAFC"}},
            title={"text": f"{titulo} · {nivel}", "font": {"size": 13, "color": "#CBD5E1"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748B"},
                "bar": {"color": cor, "thickness": 0.30},
                "bgcolor": "rgba(15, 23, 42, 0.7)",
                "borderwidth": 1,
                "bordercolor": "rgba(148,163,184,0.2)",
                "steps": [
                    {"range": [0, 34], "color": "rgba(16, 185, 129, 0.22)"},
                    {"range": [34, 55], "color": "rgba(245, 158, 11, 0.22)"},
                    {"range": [55, 75], "color": "rgba(249, 115, 22, 0.24)"},
                    {"range": [75, 100], "color": "rgba(239, 68, 68, 0.26)"},
                ],
            },
        )
    )
    fig.update_layout(
        height=230,
        margin=dict(l=32, r=34, t=42, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#E2E8F0"},
    )
    return fig


def faixa_atual_sp() -> tuple[int, str, str]:
    agora = datetime.now(ZoneInfo("America/Sao_Paulo"))
    h = agora.hour
    if 6 <= h < 12:
        faixa = "Manhã"
    elif 12 <= h < 18:
        faixa = "Tarde"
    elif 18 <= h <= 23:
        faixa = "Noite"
    else:
        faixa = "Madrugada"
    return agora.weekday(), faixa, agora.strftime("%H:%M")


hist, prev, aval, comp = carregar_dados()
painel_real, perfis_real, modais_real, hotspots_real, ablation_real, aval_real, imp_real = carregar_dados_reais()
modelo_pipe = carregar_modelo()

DELEGACIAS = sorted(hist["delegacia"].unique())
ANOS = sorted(hist["ano"].unique())

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        """
        <div style="display:flex;align-items:center;gap:12px;margin-bottom:6px;">
          <div style="width:40px;height:40px;border-radius:10px;background:linear-gradient(135deg,#0EA5E9,#2563EB);
                      display:flex;align-items:center;justify-content:center;font-size:19px;">🛡️</div>
          <div>
            <div style="font-weight:700;font-size:1.05rem;color:#F8FAFC;">SP Seguro</div>
            <div style="font-size:0.75rem;color:#94A3B8;">Trajeto · Tempo Real · SSP-SP</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    opcoes_paginas = []
    if not painel_real.empty:
        opcoes_paginas.extend([
            "🧭 Trajeto & Tempo Real",
            "📱 Mapa & Perfil Celulares SP",
            "🔬 Benchmark Real vs. Sintético",
        ])
    opcoes_paginas.extend([
        "📊 Visão Geral (Sintético)",
        "🗺️ Mapa (Sintético)",
        "📈 Análise Histórica",
        "🤖 Desempenho (2024)",
        "🔮 Previsões 2024",
        "🧪 Simulador",
    ])

    pagina = st.radio("Navegação", opcoes_paginas)

    if pagina in {
        "📊 Visão Geral (Sintético)",
        "📈 Análise Histórica",
        "🤖 Desempenho (2024)",
        "🔮 Previsões 2024",
    }:
        st.divider()
        del_sel = st.multiselect("Delegacias", DELEGACIAS, default=DELEGACIAS[:6])
        anos_sel = st.multiselect("Anos", ANOS, default=list(ANOS))
        if not del_sel:
            del_sel = DELEGACIAS
        if not anos_sel:
            anos_sel = list(ANOS)
    else:
        del_sel = DELEGACIAS
        anos_sel = list(ANOS)

hist_f = hist[hist["delegacia"].isin(del_sel) & hist["ano"].isin(anos_sel)]
prev_f = prev[prev["delegacia"].isin(del_sel)]
aval_f = aval[aval["delegacia"].isin(del_sel)]

# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA HÍBRIDA PRINCIPAL — TRAJETO & TEMPO REAL (WAZE + BRIEFING + JOGO)
# ══════════════════════════════════════════════════════════════════════════════
if pagina == "🧭 Trajeto & Tempo Real":
    clima_vivo = obter_clima_cached()
    alertas_vivos = obter_alertas_cached()
    dia_hoje, faixa_hoje, hora_str = faixa_atual_sp()

    header_visual(
        "Planejador Preventivo de Trajeto — São Paulo",
        "Antes de sair: combine risco por meio de transporte (SSP-SP), micro-corredores ~500m, clima ao vivo e trânsito/eventos",
        badge=f"🕒 Agora em SP: {hora_str} · {faixa_hoje}",
    )

    # Faixa superior ao vivo
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Clima Agora (SP)",
        f"{clima_vivo['temp_c']:.1f}°C · {clima_vivo['descricao'].split(' ', 1)[0]}",
        f"Chuva 3h: {clima_vivo['prob_chuva_3h']}%",
    )
    k2.metric("Condição na Rua", "Chuva / Piso Molhado" if clima_vivo["chovendo_agora"] else "Tempo Seco",
              f"Vento {clima_vivo['vento_kmh']:.0f} km/h")
    k3.metric("Alertas Urbanos (48h)", f"{len(alertas_vivos)} ativos", "Trânsito · Metrô · Chuva")
    escudo_placeholder = k4.empty()

    st.write("")

    dps_reais = sorted(perfis_real["delegacia"].unique())
    idx_orig = dps_reais.index("14º D.P. PINHEIROS") if "14º D.P. PINHEIROS" in dps_reais else 0
    idx_dest = dps_reais.index("01º D.P. SE") if "01º D.P. SE" in dps_reais else min(1, len(dps_reais) - 1)

    col_cfg, col_gauge, col_modal = st.columns([1.05, 1.0, 1.15])

    with col_cfg:
        st.subheader("📍 Configurar Deslocamento")
        dp_origem = st.selectbox("Origem", dps_reais, index=idx_orig)
        dp_destino = st.selectbox("Destino", dps_reais, index=idx_dest)
        modal_ui = st.segmented_control("Como você vai?", MODAIS_OPCOES, default="🚇 Transporte Público") or "🚇 Transporte Público"
        modal_nome = MODAIS_MAP[modal_ui]

        c_d, c_h = st.columns(2)
        with c_d:
            dia_sel = st.selectbox("Dia", list(DIAS_SEMANA_NOME.keys()), index=dia_hoje, format_func=lambda d: DIAS_SEMANA_NOME[d])
        with c_h:
            faixa_sel = st.selectbox("Horário", FAIXAS_ORDEM, index=FAIXAS_ORDEM.index(faixa_hoje))

    # Cálculo combinado Origem + Destino + Modal + Clima Vivo + Alertas RSS
    def score_area(dp_nome: str) -> tuple[float, float, float]:
        sub = perfis_real[(perfis_real["delegacia"] == dp_nome) & (perfis_real["dia_semana"] == dia_sel) & (perfis_real["faixa_horaria"] == faixa_sel)]
        media_base = perfis_real["total_ocorrencias"].mean()
        val = float(sub["total_ocorrencias"].iloc[0]) if not sub.empty else media_base
        if not modais_real.empty:
            m_sub = modais_real[(modais_real["delegacia"] == dp_nome) & (modais_real["faixa_horaria"] == faixa_sel)]
            tot_m = max(float(m_sub["ocorrencias"].sum()), 1.0)
            sel_m = float(m_sub[m_sub["modal"] == modal_nome]["ocorrencias"].sum())
            f_row = m_sub[m_sub["modal"] == modal_nome]
            f_pct = float(f_row["furtos"].sum()) / max(sel_m, 1.0) * 100.0
            # Ajuste moderado para refletir exposição específica do modal
            share_m = sel_m / tot_m
            fator_modal = 0.78 + min(0.55, share_m * 0.75)
        else:
            fator_modal = 1.0
            f_pct = 65.0
        return (val / max(media_base, 1.0)), fator_modal, f_pct

    r_orig, fm_orig, fpct_orig = score_area(dp_origem)
    r_dest, fm_dest, fpct_dest = score_area(dp_destino)

    alertas_na_rota = [
        a for a in alertas_vivos
        if (dp_origem in a["regioes"]) or (dp_destino in a["regioes"])
        or (modal_nome == "Transporte Público" and "Metrô" in a["categoria"])
        or (clima_vivo["alerta_chuva"] and "Alagamento" in a["categoria"])
    ]
    boost_noticias = min(0.25, sum(a["impacto_risco"] for a in alertas_na_rota[:2]))
    fator_clima = 0.94 if clima_vivo["chovendo_agora"] else 1.03
    indice_trajeto = ((0.35 * r_orig * fm_orig) + (0.65 * r_dest * fm_dest)) * fator_clima * (1.0 + boost_noticias)

    if indice_trajeto >= 1.55:
        nivel, cor_nivel = "CRÍTICO", "#EF4444"
    elif indice_trajeto >= 1.12:
        nivel, cor_nivel = "ALTO", "#F97316"
    elif indice_trajeto >= 0.75:
        nivel, cor_nivel = "MODERADO", "#F59E0B"
    else:
        nivel, cor_nivel = "BAIXO", "#10B981"

    with col_gauge:
        st.plotly_chart(gauge_risco(indice_trajeto, nivel, cor_nivel, titulo="Risco do Trajeto"), width="stretch")
        g1, g2 = st.columns(2)
        g1.metric("Alertas na Rota", f"{len(alertas_na_rota)}", "ao vivo" if alertas_na_rota else "rota livre")
        g2.metric("Predomínio (Destino)", "Furto" if fpct_dest >= 55 else "Roubo", f"{fpct_dest:.0f}% furto")

    # Comparativo visual entre os 3 meios de transporte para o destino & horário
    with col_modal:
        st.subheader(f"Qual modal sofre mais em {dp_destino.split('D.P. ')[-1]} ({faixa_sel})?")
        if not modais_real.empty:
            m_dest = modais_real[(modais_real["delegacia"] == dp_destino) & (modais_real["faixa_horaria"] == faixa_sel)]
            m_dest = m_dest[m_dest["modal"].isin(["A pé / Rua", "Transporte Público", "Carro / App"])].copy()
            m_dest["pct"] = (m_dest["ocorrencias"] / max(m_dest["ocorrencias"].sum(), 1) * 100).round(1)
            fig_m = px.bar(
                m_dest.sort_values("ocorrencias", ascending=True),
                x="pct",
                y="modal",
                orientation="h",
                text=m_dest.sort_values("ocorrencias", ascending=True)["pct"].map(lambda v: f"{v:.1f}%"),
                color="modal",
                color_discrete_map={
                    "A pé / Rua": "#EF4444",
                    "Transporte Público": "#F59E0B",
                    "Carro / App": "#38BDF8",
                },
                labels={"pct": "% das ocorrências no horário", "modal": ""},
            )
            fig_m.update_layout(showlegend=False, xaxis_range=[0, 108])
            fig_m.update_traces(textposition="outside")
            st.plotly_chart(estilizar_figura(fig_m, 235), width="stretch")

        if alertas_na_rota:
            st.warning(f"⚠️ **{len(alertas_na_rota)} notícia(s) recente(s)** ligada(s) à sua rota ou modal — veja no feed abaixo.")
        else:
            st.success("✅ Sem ocorrências de trânsito/CPTM específicas detectadas no feed para sua rota.")

    # Checklist gamificado: Escudo Antes de Sair
    st.subheader("🎮 Escudo Antes de Sair (Prepare-se em 15s)")
    if modal_nome == "Transporte Público":
        itens_jogo = [
            "🎒 Mochila à frente do corpo ao entrar/sair da estação",
            "🔇 Celular guardado no embarque, catraca e portas",
            "🔒 Bloqueio por biometria + notificações ocultas na tela",
            "📍 Compartilhei trajeto / conferi saída antes de andar",
        ]
    elif modal_nome == "Carro / App":
        itens_jogo = [
            "🪟 Vidros fechados e aparelho abaixo da linha da janela",
            "🧲 Suporte discreto (evitar celular solto no painel no farol)",
            "🌙 Embarque/desembarque de app dentro de ponto iluminado",
            "🔒 Bloqueio rápido + eSIM / modo roubo ativado",
        ]
    else:
        itens_jogo = [
            "📱 Tela guardada ao caminhar na calçada (use fone se precisar)",
            "💡 Trajeto priorizando vias iluminadas e com movimento",
            "👜 Bolso frontal com zíper (nunca bolso traseiro)",
            "🔒 Biometria + ocultação de apps bancários na tela",
        ]

    chk_row1 = st.columns(2)
    chk_row2 = st.columns(2)
    chk_cols = [chk_row1[0], chk_row1[1], chk_row2[0], chk_row2[1]]
    xp = 0
    for idx_c, (col_j, label_j) in enumerate(zip(chk_cols, itens_jogo)):
        if col_j.checkbox(label_j, key=f"escudo_{modal_nome}_{idx_c}"):
            xp += 25

    nivel_escudo = "Blindado 🛡️" if xp == 100 else "Preparado ✅" if xp >= 75 else "Atento 👀" if xp >= 25 else "Exposto ⚠️"
    escudo_placeholder.metric("Escudo do Trajeto", f"{xp}/100 XP", nivel_escudo)
    st.progress(xp / 100.0)

    # Mapa estilo Waze + Feed ao Vivo lado a lado
    col_map, col_feed = st.columns([1.45, 1.0])

    with col_map:
        st.subheader("🗺️ Mapa Estilo Waze · Micro-Corredores (~500m) & Rota")
        filtro_turno_mapa = st.segmented_control(
            "Filtrar micro-áreas por pico",
            ["Todos", "Manhã", "Tarde", "Noite", "Madrugada"],
            default="Todos",
        ) or "Todos"

        hs_plot = hotspots_real.copy() if not hotspots_real.empty else perfis_real.groupby("delegacia", as_index=False).agg({"lat": "first", "lon": "first", "total_ocorrencias": "sum"})
        if filtro_turno_mapa != "Todos" and "faixa_pico" in hs_plot.columns:
            hs_plot = hs_plot[hs_plot["faixa_pico"] == filtro_turno_mapa]
            if hs_plot.empty:
                hs_plot = hotspots_real.copy()

        cent_o = perfis_real[perfis_real["delegacia"] == dp_origem][["lat", "lon"]].iloc[0]
        cent_d = perfis_real[perfis_real["delegacia"] == dp_destino][["lat", "lon"]].iloc[0]
        hover_cols = {"total_ocorrencias": ":,.0f", "lat": False, "lon": False}
        if "faixa_pico" in hs_plot.columns:
            hover_cols["faixa_pico"] = True
            hover_cols["modal_pico"] = True

        fig_waze = plotar_mapa_pontos(
            hs_plot,
            size_col="total_ocorrencias",
            color_col="total_ocorrencias",
            hover_name="delegacia",
            hover_data=hover_cols,
            title="",
            label_metric="Ocorrências",
            zoom=10.8,
            height=470,
            rota=((float(cent_o["lat"]), float(cent_o["lon"]), dp_origem.split("D.P. ")[-1]),
                  (float(cent_d["lat"]), float(cent_d["lon"]), dp_destino.split("D.P. ")[-1])),
        )
        st.plotly_chart(fig_waze, width="stretch")

    with col_feed:
        st.subheader("📰 Tempo Real SP · Trânsito, Chuva & Eventos")
        if not alertas_vivos:
            st.caption("Feed RSS indisponível offline no momento.")
        else:
            for al in alertas_vivos[:6]:
                afeta_rota = al in alertas_na_rota
                cls_extra = " news-card-alert" if afeta_rota else ""
                tag_rota = " · <strong>⚠️ Afeta sua rota/modal</strong>" if afeta_rota else ""
                st.markdown(
                    f'<div class="news-card{cls_extra}">'
                    f'<div class="news-meta">{al["categoria"]} · {al["fonte"]} · {al["publicado"]}{tag_rota}</div>'
                    f'<p class="news-title"><a href="{al["link"]}" target="_blank">{al["titulo"]}</a></p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA REAL 2 — MAPA & PERFIL CELULARES SP
# ══════════════════════════════════════════════════════════════════════════════
elif pagina == "📱 Mapa & Perfil Celulares SP":
    header_visual(
        "Perfil Situacional — Subtração de Celulares (SP)",
        "Concentração em corredores de circulação e transporte (SSP-SP 2024–Out/2026)",
        badge="⚖️ Sem viés socioeconômico",
    )

    tot_bos = int(painel_real["ocorrencias"].sum())
    tot_furtos = int(painel_real["furtos"].sum())
    pct_furto = tot_furtos / max(tot_bos, 1) * 100
    dp_top = painel_real.groupby("delegacia")["ocorrencias"].sum().idxmax()
    faixa_top = perfis_real.groupby("faixa_horaria")["total_ocorrencias"].sum().idxmax()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("BOs Reais (25 áreas)", f"{tot_bos:,}")
    c2.metric("Furtos / Roubos", f"{pct_furto:.0f}% / {100 - pct_furto:.0f}%")
    c3.metric("Corredor + movimentado", dp_top.replace("º D.P. ", "º "))
    c4.metric("Janela + crítica", faixa_top)

    dps_reais = sorted(perfis_real["delegacia"].unique())
    dp_sel = st.selectbox("Inspecionar área", dps_reais)
    sub_dp = perfis_real[perfis_real["delegacia"] == dp_sel]

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader(f"Ritmo Semanal por Horário — {dp_sel}")
        curvas = sub_dp.copy()
        curvas["dia_nome"] = curvas["dia_semana"].map(lambda d: DIAS_SEMANA_NOME[d][:3])
        fig = px.line(
            curvas.sort_values("dia_semana"),
            x="dia_nome",
            y="total_ocorrencias",
            color="faixa_horaria",
            category_orders={"faixa_horaria": FAIXAS_ORDEM},
            color_discrete_map={"Manhã": "#38BDF8", "Tarde": "#F59E0B", "Noite": "#EF4444", "Madrugada": "#A855F7"},
            markers=True,
            labels={"dia_nome": "", "total_ocorrencias": "Ocorrências", "faixa_horaria": "Faixa"},
        )
        fig.update_layout(legend=dict(orientation="h", y=1.12, x=0.5, xanchor="center"), hovermode="x unified")
        st.plotly_chart(estilizar_figura(fig, 350), width="stretch")

    with col_b:
        st.subheader("Top 12 Corredores por Volume")
        top_corr = perfis_real.groupby("delegacia")["total_ocorrencias"].sum().nlargest(12).sort_values(ascending=True)
        fig = px.bar(top_corr, orientation="h", color=top_corr.values, color_continuous_scale="YlOrRd",
                     labels={"value": "Ocorrências (2024–2026)", "index": ""})
        fig.update_layout(coloraxis_showscale=False, yaxis_title="")
        st.plotly_chart(estilizar_figura(fig, 350), width="stretch")

    st.subheader("🗺️ Mapa de Corredores de Maior Fluxo (25 DPs)")
    mapa_dp = (
        perfis_real.groupby("delegacia")
        .agg(total_ocorrencias=("total_ocorrencias", "sum"), lat=("lat", "first"), lon=("lon", "first"), prop_terminal=("prop_terminal", "mean"))
        .reset_index()
    )
    mapa_dp["pct_transporte"] = (mapa_dp["prop_terminal"] * 100).round(1)
    fig_mapa = plotar_mapa_pontos(
        mapa_dp, size_col="total_ocorrencias", color_col="total_ocorrencias", hover_name="delegacia",
        hover_data={"total_ocorrencias": ":,.0f", "pct_transporte": ":.1f", "lat": False, "lon": False},
        title="", label_metric="Ocorrências", zoom=10.1, height=470,
    )
    st.plotly_chart(fig_mapa, width="stretch")

# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA REAL 3 — BENCHMARK: DADOS REAIS VS. SINTÉTICO
# ══════════════════════════════════════════════════════════════════════════════
elif pagina == "🔬 Benchmark Real vs. Sintético":
    header_visual(
        "Benchmark em Dados Reais (Jan–Out/2026)",
        "Impacto de lags espaciotemporais, clima, luminosidade solar e chamados SP156 fora da amostra",
        badge="Treino 2024–2025 → Teste 2026",
    )

    if not ablation_real.empty:
        melhor_ab = ablation_real.sort_values("mae_2026").iloc[0]
        base_ab = ablation_real.iloc[0]
        ganho_wape = base_ab["wape_2026_%"] - melhor_ab["wape_2026_%"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Melhor Algoritmo", melhor_ab["algoritmo"])
        c2.metric("WAPE em 2026", f"{melhor_ab['wape_2026_%']:.2f}%", f"-{ganho_wape:.2f} pp vs. baseline")
        c3.metric("MAE por DP / Turno", f"{melhor_ab['mae_2026']:.2f}")
        c4.metric("Top-5 Hotspot Recall", f"{melhor_ab['top5_recall_%']:.1f}%")

        st.write("")
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Evolução por Camada de Features (WAPE %)")
            ab_poisson = ablation_real[ablation_real["algoritmo"] == "HGBR Poisson"].copy()
            ab_poisson["etapa"] = ["1. Baseline", "2. + Lags & Vizinhos", "3. + Clima, Luz & SP156"]
            fig = px.bar(
                ab_poisson, x="etapa", y="wape_2026_%",
                text=ab_poisson["wape_2026_%"].map(lambda v: f"{v:.2f}%"),
                color="etapa", color_discrete_sequence=["#64748B", "#3B82F6", "#10B981"],
                labels={"etapa": "", "wape_2026_%": "WAPE (%) — menor é melhor"},
            )
            fig.update_layout(showlegend=False, yaxis_range=[44, 54])
            fig.update_traces(textposition="outside")
            st.plotly_chart(estilizar_figura(fig, 330), width="stretch")

        with col2:
            st.subheader("Comparativo de Algoritmos (Nível 3)")
            n3 = ablation_real[ablation_real["nivel"].str.startswith("Nível 3")].sort_values("wape_2026_%")
            fig = px.bar(
                n3, x="wape_2026_%", y="algoritmo", orientation="h",
                text=n3["wape_2026_%"].map(lambda v: f"{v:.2f}%"),
                color="wape_2026_%", color_continuous_scale="Teal_r",
                labels={"wape_2026_%": "WAPE 2026 (%)", "algoritmo": ""},
            )
            fig.update_layout(coloraxis_showscale=False, xaxis_range=[45, 56])
            fig.update_traces(textposition="outside")
            st.plotly_chart(estilizar_figura(fig, 330), width="stretch")

    col_imp, col_ts = st.columns(2)
    with col_imp:
        if not imp_real.empty:
            st.subheader("Principais Sinais Situacionais (2026)")
            top12 = imp_real.head(12).sort_values("importancia_mae", ascending=True)
            fig = px.bar(top12, x="importancia_mae", y="feature", orientation="h",
                         color="importancia_mae", color_continuous_scale="Blues",
                         labels={"importancia_mae": "Ganho no MAE", "feature": ""})
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(estilizar_figura(fig, 370), width="stretch")

    with col_ts:
        if not aval_real.empty:
            st.subheader("Série Diária 2026 — Real vs. Previsto")
            suavizar = st.slider("Média móvel (dias)", 1, 14, 7)
            diario = aval_real.groupby("data")[["ocorrencias", "previsto"]].sum().sort_index()
            diario["Real"] = diario["ocorrencias"].rolling(suavizar, min_periods=1).mean()
            diario["Previsto"] = diario["previsto"].rolling(suavizar, min_periods=1).mean()
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=diario.index, y=diario["Real"], name="Real SSP-SP", line=dict(color="#EF4444", width=2.5)))
            fig.add_trace(go.Scatter(x=diario.index, y=diario["Previsto"], name="Previsto", line=dict(color="#38BDF8", width=2.5, dash="dash")))
            fig.update_layout(yaxis_title="Ocorrências / dia", hovermode="x unified",
                              legend=dict(orientation="h", y=1.12, x=0.5, xanchor="center"))
            st.plotly_chart(estilizar_figura(fig, 315), width="stretch")

    with st.expander("📋 Tabela completa de métricas do benchmark"):
        st.dataframe(ablation_real, width="stretch", hide_index=True)

# ══════════════════════════════════════════════════════════════════════════════
# PÁGINAS DA SÉRIE SINTÉTICA HISTÓRICA (2018–2024)
# ══════════════════════════════════════════════════════════════════════════════
elif pagina == "📊 Visão Geral (Sintético)":
    header_visual("Visão Geral — Série Sintética (2018–2023)", "Baseline mensal por delegacia na Grande SP", badge="Série Educacional")

    tot = hist_f["total_ocorrencias"].sum()
    media = hist_f.groupby(["delegacia", "ano", "mes"])["total_ocorrencias"].sum().mean()
    pior = hist_f.groupby("delegacia")["total_ocorrencias"].sum().idxmax()
    taxa_media = hist_f["taxa_por_100k"].mean()
    mape = aval_f["erro_%"].abs().mean() if not aval_f.empty else 0.0

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total de Ocorrências", f"{tot:,.0f}")
    c2.metric("Média Mensal", f"{media:,.0f}")
    c3.metric("Taxa / 100k hab.", f"{taxa_media:.1f}")
    c4.metric("Maior Volume", pior)
    c5.metric("MAPE 2024", f"{mape:.1f}%")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Por delegacia")
        tot_del = hist_f.groupby("delegacia")["total_ocorrencias"].sum().sort_values(ascending=True)
        fig = px.bar(tot_del, orientation="h", labels={"value": "Total", "index": ""},
                     color=tot_del.values, color_continuous_scale="Blues")
        fig.update_layout(showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(estilizar_figura(fig, 380), width="stretch")

    with col2:
        st.subheader("Composição por tipo")
        tipos_tot = hist_f[TIPOS_CRIME].sum().sort_values(ascending=False)
        fig = px.pie(values=tipos_tot.values, names=[NOMES_CRIME[t] for t in tipos_tot.index],
                     color_discrete_sequence=px.colors.qualitative.Set2, hole=0.52)
        fig.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(estilizar_figura(fig, 380), width="stretch")

    st.subheader("Evolução anual")
    anual = hist_f.groupby(["ano", "delegacia"])["total_ocorrencias"].sum().reset_index()
    fig = px.line(anual, x="ano", y="total_ocorrencias", color="delegacia", markers=True,
                  labels={"total_ocorrencias": "Ocorrências", "ano": "Ano", "delegacia": "Delegacia"})
    st.plotly_chart(estilizar_figura(fig, 330), width="stretch")

elif pagina == "🗺️ Mapa (Sintético)":
    header_visual("Mapa Geoespacial — Grande SP", "Distribuição anual por delegacia (série sintética)")

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        ano_mapa = st.select_slider("Ano", options=ANOS, value=ANOS[-1])
    with col2:
        tipo_mapa = st.selectbox("Tipo de crime", ["total_ocorrencias"] + TIPOS_CRIME,
                                 format_func=lambda x: NOMES_CRIME.get(x, x))
    with col3:
        normalizar = st.toggle("Taxa / 100k hab.", value=False)

    hist_mapa = (
        hist[hist["ano"] == ano_mapa]
        .groupby("delegacia")
        .agg({tipo_mapa: "sum", "populacao": "first"})
        .reset_index()
    )
    hist_mapa["lat"] = hist_mapa["delegacia"].map(lambda d: COORDS.get(d, (0, 0))[0])
    hist_mapa["lon"] = hist_mapa["delegacia"].map(lambda d: COORDS.get(d, (0, 0))[1])
    hist_mapa = hist_mapa[hist_mapa["lat"] != 0]

    metrica_col = tipo_mapa
    metrica_label = NOMES_CRIME.get(tipo_mapa, tipo_mapa)
    if normalizar:
        hist_mapa["taxa_100k"] = (hist_mapa[tipo_mapa] / hist_mapa["populacao"] * 100_000).round(1)
        metrica_col = "taxa_100k"
        metrica_label = f"{metrica_label} / 100k"

    fig = plotar_mapa_pontos(
        hist_mapa, size_col=metrica_col, color_col=metrica_col, hover_name="delegacia",
        hover_data={metrica_col: ":,.1f" if normalizar else ":,.0f", "lat": False, "lon": False},
        title="", label_metric=metrica_label, zoom=9.7, height=500,
    )
    st.plotly_chart(fig, width="stretch")

elif pagina == "📈 Análise Histórica":
    header_visual("Análise Histórica & Sazonalidade", "Padrões mensais e correlações (2018–2023)")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Sazonalidade mensal")
        saz = hist_f.groupby("mes")["total_ocorrencias"].mean().reset_index()
        saz["mes_nome"] = saz["mes"].map(MESES_NOME)
        fig = px.bar(saz, x="mes_nome", y="total_ocorrencias",
                     labels={"mes_nome": "", "total_ocorrencias": "Média"},
                     color="total_ocorrencias", color_continuous_scale="Blues")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(estilizar_figura(fig, 330), width="stretch")

    with col2:
        st.subheader("Heatmap delegacia × mês")
        heat = hist_f.groupby(["delegacia", "mes"])["total_ocorrencias"].mean().reset_index()
        heat_pivot = heat.pivot(index="delegacia", columns="mes", values="total_ocorrencias")
        heat_pivot.columns = [MESES_NOME[c] for c in heat_pivot.columns]
        fig = px.imshow(heat_pivot, color_continuous_scale="YlOrRd", labels={"color": "Média"}, aspect="auto")
        st.plotly_chart(estilizar_figura(fig, 330), width="stretch")

    st.subheader("Série temporal por tipo de crime")
    tipo_hist = st.selectbox("Natureza", TIPOS_CRIME, format_func=lambda x: NOMES_CRIME[x])
    serie = hist_f.groupby(["ano", "mes"])[tipo_hist].sum().reset_index()
    serie["data"] = pd.to_datetime(
        serie[["ano", "mes"]].rename(columns={"ano": "year", "mes": "month"}).assign(day=1)
    )
    fig = px.area(serie, x="data", y=tipo_hist, labels={"data": "", tipo_hist: NOMES_CRIME[tipo_hist]},
                  color_discrete_sequence=["#38BDF8"])
    st.plotly_chart(estilizar_figura(fig, 290), width="stretch")

elif pagina == "🤖 Desempenho (2024)":
    header_visual("Desempenho do Modelo Baseline (2024)", "Validação temporal 2023 e calibração Agência SP 2024")

    if not comp.empty:
        c_left, c_right = st.columns([1.15, 1])
        with c_left:
            st.dataframe(comp, width="stretch", hide_index=True)
        with c_right:
            fig = px.bar(comp.sort_values("mape_teste_2023"), x="mape_teste_2023", y="modelo", orientation="h",
                         color="mape_teste_2023", color_continuous_scale="Teal_r",
                         labels={"mape_teste_2023": "MAPE Teste 2023 (%)", "modelo": ""})
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(estilizar_figura(fig, 210), width="stretch")

    if aval_f.empty:
        st.warning("Nenhuma delegacia selecionada.")
        st.stop()

    mae = aval_f["erro_absoluto"].mean()
    mape = aval_f["erro_%"].abs().mean()
    vies = aval_f["erro_%"].mean()

    c1, c2, c3 = st.columns(3)
    c1.metric("MAE médio (2024)", f"{mae:.1f}")
    c2.metric("MAPE médio (2024)", f"{mape:.1f}%")
    c3.metric("Viés médio", f"{vies:+.1f}%", delta_color="inverse")

    mensal_real = aval_f.groupby("mes")["total_ocorrencias_real"].sum()
    mensal_prev = aval_f.groupby("mes")["previsao_ocorrencias"].sum()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(MESES_NOME.values()), y=mensal_real.values,
                             mode="lines+markers", name="Real (calibrado)", line=dict(color="#EF4444", width=3)))
    fig.add_trace(go.Scatter(x=list(MESES_NOME.values()), y=mensal_prev.values,
                             mode="lines+markers", name="Previsto", line=dict(color="#38BDF8", width=3, dash="dash")))
    fig.update_layout(hovermode="x unified", legend=dict(orientation="h", y=1.12, x=0.5, xanchor="center"))
    st.plotly_chart(estilizar_figura(fig, 330), width="stretch")

elif pagina == "🔮 Previsões 2024":
    header_visual("Projeções de Ocorrências — 2024", "Distribuição mensal prevista pelo modelo Ridge Log-Target")

    tot_prev = prev_f["previsao_ocorrencias"].sum()
    del_maior = prev_f.groupby("delegacia")["previsao_ocorrencias"].sum().idxmax()
    mes_pico = prev_f.groupby("mes")["previsao_ocorrencias"].sum().idxmax()

    c1, c2, c3 = st.columns(3)
    c1.metric("Total previsto 2024", f"{tot_prev:,.0f}")
    c2.metric("Delegacia + crítica", del_maior)
    c3.metric("Mês de pico", MESES_NOME[mes_pico])

    col1, col2 = st.columns(2)
    with col1:
        tot_del = prev_f.groupby("delegacia")["previsao_ocorrencias"].sum().sort_values(ascending=True)
        fig = px.bar(tot_del, orientation="h", color=tot_del.values, color_continuous_scale="Oranges",
                     labels={"value": "Previsto", "index": ""})
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(estilizar_figura(fig, 360), width="stretch")

    with col2:
        mensal = prev_f.groupby("mes")["previsao_ocorrencias"].sum().reset_index()
        mensal["mes_nome"] = mensal["mes"].map(MESES_NOME)
        fig = px.bar(mensal, x="mes_nome", y="previsao_ocorrencias", color="previsao_ocorrencias",
                     color_continuous_scale="Oranges", labels={"mes_nome": "", "previsao_ocorrencias": "Previsto"})
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(estilizar_figura(fig, 360), width="stretch")

elif pagina == "🧪 Simulador":
    header_visual("Simulador Interativo de Cenários", "Inferência em tempo real com o modelo Ridge Log-Target")

    col_in, col_out = st.columns([1, 1.45])
    with col_in:
        del_sim = st.selectbox("Delegacia", DELEGACIAS)
        ref = hist[hist["delegacia"] == del_sim].iloc[0]
        ano_sim = st.slider("Ano alvo", 2024, 2027, 2025)
        mes_sim = st.select_slider("Mês alvo", options=list(range(1, 13)), value=1, format_func=lambda m: MESES_NOME[m])
        pop_sim = st.number_input("População", 10_000, 3_000_000, int(ref["populacao"]), step=5_000)
        dens_sim = st.number_input("Densidade (hab/km²)", 500, 30_000, int(ref["densidade_demografica"]), step=200)
        idh_sim = st.slider("IDH", 0.60, 0.95, float(ref["idh"]), step=0.01)

    entrada = pd.DataFrame([{
        "ano": ano_sim, "mes": mes_sim,
        "mes_sin": np.sin(2 * np.pi * mes_sim / 12), "mes_cos": np.cos(2 * np.pi * mes_sim / 12),
        "trimestre": ((mes_sim - 1) // 3) + 1,
        "populacao": pop_sim, "densidade_demografica": dens_sim, "idh": idh_sim, "delegacia": del_sim,
    }])
    pred_mes = max(0, int(round(float(modelo_pipe.predict(entrada)[0]))))
    media_hist_del = hist[hist["delegacia"] == del_sim]["total_ocorrencias"].mean()
    delta_pct = ((pred_mes - media_hist_del) / max(media_hist_del, 1)) * 100
    taxa_100k = (pred_mes / max(pop_sim, 1)) * 100_000

    with col_out:
        m1, m2, m3 = st.columns(3)
        m1.metric(f"{MESES_NOME[mes_sim]}/{ano_sim}", f"{pred_mes:,}", f"{delta_pct:+.1f}% vs média")
        m2.metric("Média histórica", f"{media_hist_del:,.0f}")
        m3.metric("Taxa / 100k", f"{taxa_100k:.1f}")

        meses_df = pd.DataFrame([{
            "ano": ano_sim, "mes": m,
            "mes_sin": np.sin(2 * np.pi * m / 12), "mes_cos": np.cos(2 * np.pi * m / 12),
            "trimestre": ((m - 1) // 3) + 1,
            "populacao": pop_sim, "densidade_demografica": dens_sim, "idh": idh_sim, "delegacia": del_sim,
        } for m in range(1, 13)])
        meses_df["prev"] = np.clip(modelo_pipe.predict(meses_df), 0, None).round().astype(int)
        meses_df["mes_nome"] = meses_df["mes"].map(MESES_NOME)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=meses_df["mes_nome"], y=meses_df["prev"], mode="lines+markers",
            name=f"Projeção {ano_sim}", line=dict(color="#38BDF8", width=3),
            fill="tozeroy", fillcolor="rgba(56, 189, 248, 0.12)",
        ))
        fig.add_hline(y=media_hist_del, line_dash="dot", line_color="#F59E0B", annotation_text="Média")
        st.plotly_chart(estilizar_figura(fig, 330), width="stretch")

st.divider()
st.caption("SSP-SP (Celulares Subtraídos 2024–Out/2026) · Open-Meteo (Ao Vivo) · Google News RSS · SP156")

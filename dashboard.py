"""
Dashboard Interativo — Inteligência Preditiva & Prevenção (SSP-SP)
Interface visual-first para prevenção cidadã (dados reais 2024–2026)
e análise histórica comparativa.
Executar: streamlit run dashboard.py
"""

from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

DATA_PATH = BASE_DIR / "data" / "crimes_ssp_sp.csv"
PREV_PATH = BASE_DIR / "outputs" / "previsoes_2024.csv"
AVAL_PATH = BASE_DIR / "outputs" / "avaliacao_2024_detalhada.csv"
COMP_PATH = BASE_DIR / "outputs" / "comparacao_modelos.csv"
MODEL_PATH = BASE_DIR / "models" / "modelo_ocorrencias_sp.pkl"

REAL_PAINEL_PATH = BASE_DIR / "data" / "celulares_sp_real_painel.csv"
REAL_PERFIS_PATH = BASE_DIR / "data" / "celulares_sp_perfis.csv"
REAL_ABLATION_PATH = BASE_DIR / "outputs" / "benchmark_celulares_ablation.csv"
REAL_AVAL_PATH = BASE_DIR / "outputs" / "celulares_2026_avaliacao.csv"
REAL_IMP_PATH = BASE_DIR / "outputs" / "celulares_importancia_situacional.csv"
REAL_MODEL_PATH = BASE_DIR / "models" / "modelo_celulares_sp.pkl"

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
    page_title="SP Seguro · Prevenção & Inteligência",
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
    [data-testid="stMetricValue"] { color: #F8FAFC !important; font-size: 1.50rem !important; font-weight: 700 !important; }
    .hero-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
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
    .risk-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.35rem 0.9rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.92rem;
        margin-bottom: 0.4rem;
    }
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
    ablation = pd.read_csv(REAL_ABLATION_PATH) if REAL_ABLATION_PATH.exists() else pd.DataFrame()
    aval_real = pd.read_csv(REAL_AVAL_PATH) if REAL_AVAL_PATH.exists() else pd.DataFrame()
    imp_real = pd.read_csv(REAL_IMP_PATH) if REAL_IMP_PATH.exists() else pd.DataFrame()
    return painel, perfis, ablation, aval_real, imp_real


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
        size_max=28,
        opacity=0.86,
        center={"lat": center_lat, "lon": center_lon},
        zoom=zoom,
        title=title,
        labels={color_col: label_metric},
    )
    if map_fn.__name__ == "scatter_map":
        kwargs["map_style"] = "open-street-map"
    else:
        kwargs["mapbox_style"] = "open-street-map"
    fig = map_fn(**kwargs)
    fig.update_layout(
        height=height,
        autosize=True,
        margin=dict(r=12, t=40, l=12, b=12),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def gauge_risco(indice_relativo: float, nivel: str, cor: str) -> go.Figure:
    score = min(100.0, max(5.0, indice_relativo * 45.0))
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(score),
            number={"suffix": "/100", "font": {"size": 30, "color": "#F8FAFC"}},
            title={"text": f"Índice Situacional · {nivel}", "font": {"size": 13, "color": "#CBD5E1"}},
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


hist, prev, aval, comp = carregar_dados()
painel_real, perfis_real, ablation_real, aval_real, imp_real = carregar_dados_reais()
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
            <div style="font-size:0.75rem;color:#94A3B8;">Prevenção &amp; Dados SSP-SP</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    opcoes_paginas = []
    if not painel_real.empty:
        opcoes_paginas.extend([
            "📱 Prevenção: Celulares SP",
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

    # Só exibe filtros da série sintética quando o usuário está nessas páginas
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
# PÁGINA REAL 1 — PREVENÇÃO AO CIDADÃO (VISUAL-FIRST)
# ══════════════════════════════════════════════════════════════════════════════
if pagina == "📱 Prevenção: Celulares SP":
    header_visual(
        "Prevenção a Subtração de Celulares — São Paulo",
        "Painel situacional baseado em ocorrências reais (SSP-SP 2024–Out/2026), clima, luz solar e transporte",
        badge="⚖️ Sem viés socioeconômico",
    )

    tot_bos = int(painel_real["ocorrencias"].sum())
    tot_furtos = int(painel_real["furtos"].sum())
    pct_furto = tot_furtos / max(tot_bos, 1) * 100
    dp_top = painel_real.groupby("delegacia")["ocorrencias"].sum().idxmax()
    faixa_top = perfis_real.groupby("faixa_horaria")["total_ocorrencias"].sum().idxmax() if not perfis_real.empty else "Noite"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("BOs Reais (25 áreas)", f"{tot_bos:,}")
    c2.metric("Furtos / Roubos", f"{pct_furto:.0f}% / {100 - pct_furto:.0f}%")
    c3.metric("Corredor + movimentado", dp_top.replace("º D.P. ", "º "))
    c4.metric("Janela + crítica", faixa_top)

    st.write("")

    # Painel visual do consultor (controles compactos à esquerda + gauge & gráficos à direita)
    dps_reais = sorted(perfis_real["delegacia"].unique())
    col_ctrl, col_gauge, col_split = st.columns([1.0, 1.05, 1.15])

    with col_ctrl:
        st.subheader("🧭 Simule seu trajeto")
        dp_escolhida = st.selectbox("Área / Delegacia", dps_reais)
        dia_escolhido = st.selectbox(
            "Dia da semana",
            options=list(DIAS_SEMANA_NOME.keys()),
            index=5,
            format_func=lambda d: DIAS_SEMANA_NOME[d],
        )
        faixa_escolhida = st.segmented_control(
            "Horário",
            FAIXAS_ORDEM,
            default="Noite",
        ) or "Noite"
        clima_escolhido = st.segmented_control(
            "Clima",
            ["☀️ Seco", "🌧️ Chuva"],
            default="☀️ Seco",
        ) or "☀️ Seco"
        feriado_flag = st.toggle("Feriado / Início de mês", value=False)

    sub_dp = perfis_real[perfis_real["delegacia"] == dp_escolhida]
    celula = sub_dp[(sub_dp["dia_semana"] == dia_escolhido) & (sub_dp["faixa_horaria"] == faixa_escolhida)]

    media_global_celula = perfis_real["total_ocorrencias"].mean()
    val_celula = float(celula["total_ocorrencias"].iloc[0]) if not celula.empty else media_global_celula
    prop_term = float(celula["prop_terminal"].iloc[0]) if not celula.empty else float(sub_dp["prop_terminal"].mean())
    prop_via = float(celula["prop_via_publica"].iloc[0]) if not celula.empty else float(sub_dp["prop_via_publica"].mean())
    f_dp = int(celula["furtos"].iloc[0]) if not celula.empty else int(sub_dp["furtos"].sum())
    r_dp = int(celula["roubos"].iloc[0]) if not celula.empty else int(sub_dp["roubos"].sum())
    pct_furto_local = f_dp / max(f_dp + r_dp, 1) * 100

    fator_clima = 0.93 if "Chuva" in clima_escolhido else 1.04
    fator_evento = 1.07 if feriado_flag else 1.0
    indice_relativo = (val_celula / max(media_global_celula, 1.0)) * fator_clima * fator_evento

    if indice_relativo >= 1.6:
        nivel, cor_nivel = "CRÍTICO", "#EF4444"
    elif indice_relativo >= 1.15:
        nivel, cor_nivel = "ALTO", "#F97316"
    elif indice_relativo >= 0.75:
        nivel, cor_nivel = "MODERADO", "#F59E0B"
    else:
        nivel, cor_nivel = "BAIXO", "#10B981"

    with col_gauge:
        st.plotly_chart(gauge_risco(indice_relativo, nivel, cor_nivel), width="stretch")
        g1, g2 = st.columns(2)
        g1.metric("Vs. Média da Cidade", f"{indice_relativo:.2f}x")
        g2.metric("Em Terminais/Ônibus", f"{prop_term * 100:.1f}%")

    with col_split:
        st.subheader("Perfil da Área no Horário")
        fig_donut = px.pie(
            names=["Furto (descuidado)", "Roubo (abordagem)"],
            values=[max(f_dp, 1), max(r_dp, 1)],
            hole=0.62,
            color_discrete_sequence=["#38BDF8", "#F97316"],
        )
        fig_donut.update_traces(textinfo="percent", textfont_size=13)
        fig_donut.update_layout(
            legend=dict(orientation="h", y=-0.15, x=0.5, xanchor="center"),
        )
        st.plotly_chart(estilizar_figura(fig_donut, 220), width="stretch")

        outros_loc = max(0.0, 1.0 - prop_via - prop_term)
        fig_loc = go.Figure()
        for nome_l, val_l, cor_l in [
            ("Via Pública", prop_via * 100, "#3B82F6"),
            ("Metrô/Ônibus", prop_term * 100, "#F59E0B"),
            ("Comércio/Outros", outros_loc * 100, "#64748B"),
        ]:
            fig_loc.add_trace(go.Bar(
                y=["Local"], x=[val_l], name=nome_l, orientation="h",
                marker_color=cor_l, text=f"{val_l:.0f}%" if val_l >= 8 else "", textposition="inside",
            ))
        fig_loc.update_layout(
            barmode="stack", showlegend=True,
            legend=dict(orientation="h", y=-0.55, x=0.5, xanchor="center"),
            xaxis=dict(visible=False, range=[0, 100]), yaxis=dict(visible=False),
        )
        st.plotly_chart(estilizar_figura(fig_loc, 105), width="stretch")

    # Dicas visuais curtas em 4 chips horizontais
    chips = [
        "👜 <strong>Bolsos & Zíper:</strong> evite tela exposta na calçada" if pct_furto_local >= 55
        else "🚶 <strong>Deslocamento:</strong> prefira vias iluminadas e com movimento",
        "🚇 <strong>Embarque:</strong> atenção em catracas e portas" if prop_term >= 0.06
        else "🛍️ <strong>Comércio:</strong> atenção ao pagar ou guardar o celular",
        "🌙 <strong>Noturno:</strong> aguarde carros de app em local coberto" if faixa_escolhida in ("Noite", "Madrugada")
        else "☀️ <strong>Fluxo diurno:</strong> cuidado em semáforos e faixas",
        "🔒 <strong>Prevenção:</strong> eSIM, biometria e IMEI (<code>*#06#</code>) anotado",
    ]
    chip_cols = st.columns(4)
    for col_c, texto_c in zip(chip_cols, chips):
        col_c.markdown(f'<div class="tip-chip"><span>{texto_c}</span></div>', unsafe_allow_html=True)

    st.write("")
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader(f"Ritmo Semanal por Horário — {dp_escolhida}")
        curvas = sub_dp.copy()
        curvas["dia_nome"] = curvas["dia_semana"].map(lambda d: DIAS_SEMANA_NOME[d][:3])
        fig = px.line(
            curvas.sort_values("dia_semana"),
            x="dia_nome",
            y="total_ocorrencias",
            color="faixa_horaria",
            category_orders={"faixa_horaria": FAIXAS_ORDEM},
            color_discrete_map={
                "Manhã": "#38BDF8",
                "Tarde": "#F59E0B",
                "Noite": "#EF4444",
                "Madrugada": "#A855F7",
            },
            markers=True,
            labels={"dia_nome": "", "total_ocorrencias": "Ocorrências", "faixa_horaria": "Faixa"},
        )
        fig.update_layout(legend=dict(orientation="h", y=1.12, x=0.5, xanchor="center"), hovermode="x unified")
        st.plotly_chart(estilizar_figura(fig, 350), width="stretch")

    with col_b:
        st.subheader("Top 12 Corredores por Volume")
        top_corr = (
            perfis_real.groupby("delegacia")["total_ocorrencias"]
            .sum()
            .nlargest(12)
            .sort_values(ascending=True)
        )
        fig = px.bar(
            top_corr,
            orientation="h",
            color=top_corr.values,
            color_continuous_scale="YlOrRd",
            labels={"value": "Ocorrências (2024–2026)", "index": ""},
        )
        fig.update_layout(coloraxis_showscale=False, yaxis_title="")
        st.plotly_chart(estilizar_figura(fig, 350), width="stretch")

    st.subheader("🗺️ Mapa de Corredores de Maior Fluxo (25 DPs)")
    mapa_dp = (
        perfis_real.groupby("delegacia")
        .agg(
            total_ocorrencias=("total_ocorrencias", "sum"),
            lat=("lat", "first"),
            lon=("lon", "first"),
            prop_terminal=("prop_terminal", "mean"),
        )
        .reset_index()
    )
    mapa_dp["pct_transporte"] = (mapa_dp["prop_terminal"] * 100).round(1)
    fig_mapa = plotar_mapa_pontos(
        mapa_dp,
        size_col="total_ocorrencias",
        color_col="total_ocorrencias",
        hover_name="delegacia",
        hover_data={"total_ocorrencias": ":,.0f", "pct_transporte": ":.1f", "lat": False, "lon": False},
        title="",
        label_metric="Ocorrências",
        zoom=10.1,
        height=470,
    )
    st.plotly_chart(fig_mapa, width="stretch")

    with st.expander("ℹ️ Sobre os dados e compromisso anti-viés"):
        st.markdown(
            "- **Fonte:** Boletins de Ocorrência de Furto e Roubo de Celular (Portal da Transparência SSP-SP, Jan/2024–Out/2026).\n"
            "- **Anti-viés:** Zero variáveis de renda, IDH ou vulnerabilidade social; foco exclusivo em exposição situacional."
        )

# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA REAL 2 — BENCHMARK: DADOS REAIS VS. SINTÉTICO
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
                ab_poisson,
                x="etapa",
                y="wape_2026_%",
                text=ab_poisson["wape_2026_%"].map(lambda v: f"{v:.2f}%"),
                color="etapa",
                color_discrete_sequence=["#64748B", "#3B82F6", "#10B981"],
                labels={"etapa": "", "wape_2026_%": "WAPE (%) — menor é melhor"},
            )
            fig.update_layout(showlegend=False, yaxis_range=[44, 54])
            fig.update_traces(textposition="outside")
            st.plotly_chart(estilizar_figura(fig, 330), width="stretch")

        with col2:
            st.subheader("Comparativo de Algoritmos (Nível 3)")
            n3 = ablation_real[ablation_real["nivel"].str.startswith("Nível 3")].sort_values("wape_2026_%")
            fig = px.bar(
                n3,
                x="wape_2026_%",
                y="algoritmo",
                orientation="h",
                text=n3["wape_2026_%"].map(lambda v: f"{v:.2f}%"),
                color="wape_2026_%",
                color_continuous_scale="Teal_r",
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
            fig = px.bar(
                top12,
                x="importancia_mae",
                y="feature",
                orientation="h",
                color="importancia_mae",
                color_continuous_scale="Blues",
                labels={"importancia_mae": "Ganho no MAE", "feature": ""},
            )
            fig.update_layout(coloraxis_showscale=False, yaxis_title="")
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
            fig.update_layout(
                yaxis_title="Ocorrências / dia",
                hovermode="x unified",
                legend=dict(orientation="h", y=1.12, x=0.5, xanchor="center"),
            )
            st.plotly_chart(estilizar_figura(fig, 315), width="stretch")

    with st.expander("📋 Tabela completa de métricas do benchmark"):
        st.dataframe(ablation_real, width="stretch", hide_index=True)

# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA SINTÉTICO 1 — VISÃO GERAL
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

# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA SINTÉTICO 2 — MAPA
# ══════════════════════════════════════════════════════════════════════════════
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

# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA SINTÉTICO 3 — ANÁLISE HISTÓRICA
# ══════════════════════════════════════════════════════════════════════════════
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
        fig.update_layout(coloraxis_showscale=False, yaxis_title="")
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

# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA SINTÉTICO 4 — DESEMPENHO (2024)
# ══════════════════════════════════════════════════════════════════════════════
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
            fig.update_layout(coloraxis_showscale=False, yaxis_title="")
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

# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA SINTÉTICO 5 — PREVISÕES 2024
# ══════════════════════════════════════════════════════════════════════════════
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
        fig.update_layout(coloraxis_showscale=False, yaxis_title="")
        st.plotly_chart(estilizar_figura(fig, 360), width="stretch")

    with col2:
        mensal = prev_f.groupby("mes")["previsao_ocorrencias"].sum().reset_index()
        mensal["mes_nome"] = mensal["mes"].map(MESES_NOME)
        fig = px.bar(mensal, x="mes_nome", y="previsao_ocorrencias", color="previsao_ocorrencias",
                     color_continuous_scale="Oranges", labels={"mes_nome": "", "previsao_ocorrencias": "Previsto"})
        fig.update_layout(coloraxis_showscale=False, yaxis_title="")
        st.plotly_chart(estilizar_figura(fig, 360), width="stretch")

# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA SINTÉTICO 6 — SIMULADOR
# ══════════════════════════════════════════════════════════════════════════════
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
st.caption("SSP-SP (Celulares Subtraídos 2024–Out/2026) · Open-Meteo · SP156")

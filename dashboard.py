"""
Dashboard Interativo — Inteligência Preditiva & Prevenção (SSP-SP)
Inclui módulo de Prevenção ao Cidadão com dados reais (2024–2026),
benchmark de ablação (Clima, Luz Solar, SP156, Geo) e estudo histórico.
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
    "total_ocorrencias": "Total de Ocorrências",
    "furtos": "Furtos",
    "roubos": "Roubos",
    "lesao_corporal": "Lesão Corporal",
    "estelionato": "Estelionato",
    "trafico_drogas": "Tráfico de Drogas",
    "homicidios_dolosos": "Homicídios Dolosos",
}

st.set_page_config(
    page_title="Criminalidade SP · Prevenção & Inteligência",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(30, 41, 59, 0.72), rgba(15, 23, 42, 0.92));
        border: 1px solid rgba(56, 189, 248, 0.18);
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.25);
    }
    [data-testid="stMetricLabel"] { color: #94A3B8 !important; font-size: 0.84rem !important; }
    [data-testid="stMetricValue"] { color: #F8FAFC !important; font-size: 1.55rem !important; font-weight: 700 !important; }
    .hero-banner {
        background: linear-gradient(120deg, rgba(14, 165, 233, 0.14), rgba(37, 99, 235, 0.08));
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 14px;
        padding: 1.1rem 1.4rem;
        margin-bottom: 1.2rem;
    }
    .hero-title { font-size: 1.55rem; font-weight: 700; color: #F8FAFC; margin: 0; }
    .hero-sub { font-size: 0.92rem; color: #94A3B8; margin-top: 0.25rem; margin-bottom: 0; }
    .tip-card {
        background: rgba(15, 23, 42, 0.78);
        border-left: 4px solid #38BDF8;
        border-radius: 8px;
        padding: 0.85rem 1.05rem;
        margin-bottom: 0.65rem;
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


@st.cache_resource
def carregar_modelo_real():
    if REAL_MODEL_PATH.exists():
        return joblib.load(REAL_MODEL_PATH)
    return None


def estilizar_figura(fig: go.Figure, height: int = 400) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=12, r=12, t=38, b=12),
        font=dict(color="#E2E8F0", size=12),
        xaxis=dict(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.15)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.15)"),
    )
    return fig


def banner(titulo: str, subtitulo: str) -> None:
    st.markdown(
        f'<div class="hero-banner"><p class="hero-title">{titulo}</p>'
        f'<p class="hero-sub">{subtitulo}</p></div>',
        unsafe_allow_html=True,
    )


def plotar_mapa_pontos(df_mapa: pd.DataFrame, size_col: str, color_col: str, hover_name: str,
                       hover_data: dict, title: str, label_metric: str, zoom: float = 10.1) -> go.Figure:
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
        opacity=0.85,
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
        height=480,
        autosize=True,
        margin=dict(r=12, t=44, l=12, b=12),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


hist, prev, aval, comp = carregar_dados()
painel_real, perfis_real, ablation_real, aval_real, imp_real = carregar_dados_reais()
modelo_pipe = carregar_modelo()
modelo_real_pipe = carregar_modelo_real()

DELEGACIAS = sorted(hist["delegacia"].unique())
ANOS = sorted(hist["ano"].unique())

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        """
        <div style="display:flex;align-items:center;gap:12px;margin-bottom:8px;">
          <div style="width:42px;height:42px;border-radius:10px;background:linear-gradient(135deg,#0EA5E9,#2563EB);
                      display:flex;align-items:center;justify-content:center;font-size:20px;">🛡️</div>
          <div>
            <div style="font-weight:700;font-size:1.08rem;color:#F8FAFC;">Criminalidade SP</div>
            <div style="font-size:0.78rem;color:#94A3B8;">Prevenção &amp; Dados Reais SSP-SP</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    opcoes_paginas = []
    if not painel_real.empty:
        opcoes_paginas.extend([
            "📱 Prevenção: Celulares SP (Real)",
            "🔬 Benchmark: Dados Reais vs. Sintético",
        ])
    opcoes_paginas.extend([
        "📊 Visão Geral (Sintético)",
        "🗺️ Mapa de Ocorrências (Sintético)",
        "📈 Análise Histórica",
        "🤖 Desempenho (2024 Calibrado)",
        "🔮 Previsões 2024",
        "🧪 Simulador Preditivo",
    ])

    pagina = st.radio("Navegação", opcoes_paginas)

    st.divider()
    del_sel = st.multiselect("Delegacias (série sintética)", DELEGACIAS, default=DELEGACIAS[:6])
    anos_sel = st.multiselect("Anos (histórico sintético)", ANOS, default=list(ANOS))

    if not del_sel:
        del_sel = DELEGACIAS
    if not anos_sel:
        anos_sel = list(ANOS)

hist_f = hist[hist["delegacia"].isin(del_sel) & hist["ano"].isin(anos_sel)]
prev_f = prev[prev["delegacia"].isin(del_sel)]
aval_f = aval[aval["delegacia"].isin(del_sel)]

# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA REAL 1 — PREVENÇÃO AO CIDADÃO: CELULARES SP (2024–2026)
# ══════════════════════════════════════════════════════════════════════════════
if pagina == "📱 Prevenção: Celulares SP (Real)":
    banner(
        "Alerta Preventivo — Subtração de Celulares em São Paulo (Dados Reais 2024–2026)",
        "Foco no cidadão e sem vieses socioeconômicos: análise baseada em circulação urbana, terminais, turno, clima e luminosidade solar.",
    )

    st.info(
        "⚖️ **Compromisso Anti-Viés:** Esta análise utiliza exclusivamente boletins de ocorrência registrados por vítimas "
        "(furto e roubo de celular, SSP-SP 2024–Out/2026) combinados a variáveis situacionais (clima Open-Meteo, luz solar, transporte e chamados SP156), "
        "**sem IDH ou proxies de renda** para evitar estigmatização territorial."
    )

    tot_bos = int(painel_real["ocorrencias"].sum())
    tot_furtos = int(painel_real["furtos"].sum())
    tot_roubos = int(painel_real["roubos"].sum())
    pct_furto = tot_furtos / max(tot_bos, 1) * 100
    dp_top = painel_real.groupby("delegacia")["ocorrencias"].sum().idxmax()
    faixa_top = perfis_real.groupby("faixa_horaria")["total_ocorrencias"].sum().idxmax() if not perfis_real.empty else "Noite"

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("BOs analisados (25 DPs)", f"{tot_bos:,}")
    c2.metric("Furtos vs. Roubos", f"{pct_furto:.0f}% / {100 - pct_furto:.0f}%")
    c3.metric("Corredor + movimentado", dp_top.replace("º D.P. ", "º "))
    c4.metric("Janela + sensível", faixa_top)
    c5.metric("Período real", "Jan/24–Out/26")

    st.subheader("🧭 Consulte o Risco Situacional do seu Trajeto / Horário")
    dps_reais = sorted(perfis_real["delegacia"].unique())

    col_ctrl, col_res = st.columns([1, 1.35])
    with col_ctrl:
        dp_escolhida = st.selectbox("Área / Delegacia (São Paulo Capital)", dps_reais)
        dia_escolhido = st.selectbox(
            "Dia da semana",
            options=list(DIAS_SEMANA_NOME.keys()),
            index=5,
            format_func=lambda d: DIAS_SEMANA_NOME[d],
        )
        faixa_escolhida = st.radio("Faixa horária", FAIXAS_ORDEM, horizontal=True, index=2)
        clima_escolhido = st.radio("Condição climática prevista", ["Tempo seco / agradável", "Chuva / tempo fechado"], horizontal=True)
        feriado_flag = st.checkbox("Feriado ou grande fluxo comercial (início de mês)", value=False)

    sub_dp = perfis_real[perfis_real["delegacia"] == dp_escolhida]
    celula = sub_dp[(sub_dp["dia_semana"] == dia_escolhido) & (sub_dp["faixa_horaria"] == faixa_escolhida)]

    media_global_celula = perfis_real["total_ocorrencias"].mean()
    val_celula = float(celula["total_ocorrencias"].iloc[0]) if not celula.empty else media_global_celula
    prop_term = float(celula["prop_terminal"].iloc[0]) if not celula.empty else float(sub_dp["prop_terminal"].mean())
    prop_via = float(celula["prop_via_publica"].iloc[0]) if not celula.empty else float(sub_dp["prop_via_publica"].mean())
    f_dp = int(celula["furtos"].iloc[0]) if not celula.empty else int(sub_dp["furtos"].sum())
    r_dp = int(celula["roubos"].iloc[0]) if not celula.empty else int(sub_dp["roubos"].sum())
    pct_furto_local = f_dp / max(f_dp + r_dp, 1) * 100

    # Ajuste situacional derivado do modelo real
    fator_clima = 0.93 if "Chuva" in clima_escolhido else 1.04
    fator_evento = 1.07 if feriado_flag else 1.0
    indice_relativo = (val_celula / max(media_global_celula, 1.0)) * fator_clima * fator_evento

    if indice_relativo >= 1.6:
        nivel, cor_badge = "CRÍTICO", "🔴"
    elif indice_relativo >= 1.15:
        nivel, cor_badge = "ALTO", "🟠"
    elif indice_relativo >= 0.75:
        nivel, cor_badge = "MODERADO", "🟡"
    else:
        nivel, cor_badge = "BAIXO", "🟢"

    with col_res:
        r1, r2, r3 = st.columns(3)
        r1.metric("Nível de Atenção", f"{cor_badge} {nivel}", f"{indice_relativo:.2f}x da média")
        r2.metric("Predomínio local", "Furto (descuidado)" if pct_furto_local >= 55 else "Roubo (abordagem)", f"{pct_furto_local:.0f}% furto")
        r3.metric("Ocorrências em Terminais/Coletivo", f"{prop_term * 100:.1f}%")

        dicas = []
        if pct_furto_local >= 55:
            dicas.append("👜 <strong>Atenção a furtos rápidos (mãos leves / bicicleta):</strong> evite usar o aparelho destravado na calçada, na saída de estações ou no bolso traseiro.")
        else:
            dicas.append("🚶 <strong>Atenção a abordagem em deslocamento:</strong> prefira trajetos iluminados e movimentados; mantenha o aparelho guardado ao caminhar.")
        if prop_term >= 0.06:
            dicas.append("🚇 <strong>Área com forte fluxo de Metrô/Ônibus:</strong> redobre o cuidado em catracas, escadas rolantes e embarque/desembarque.")
        if faixa_escolhida in ("Noite", "Madrugada"):
            dicas.append("🌙 <strong>Janela noturna:</strong> menor luminosidade natural aumenta vulnerabilidade — evite aguardar transporte por aplicativo com a tela exposta na guia.")
        dicas.append("🔒 <strong>Proteção preventiva:</strong> ative bloqueio por biometria/eSIM, oculte notificações bancárias na tela bloqueada e anote o IMEI (<code>*#06#</code>).")

        for d in dicas:
            st.markdown(f'<div class="tip-card">{d}</div>', unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader(f"Perfil Horário Semanal — {dp_escolhida}")
        heat = sub_dp.pivot(index="faixa_horaria", columns="dia_semana", values="total_ocorrencias").reindex(FAIXAS_ORDEM)
        heat.columns = [DIAS_SEMANA_NOME[c][:3] for c in heat.columns]
        fig = px.imshow(heat, color_continuous_scale="YlOrRd", text_auto=".0f", aspect="auto",
                        labels={"color": "Ocorrências (2024–2026)"})
        st.plotly_chart(estilizar_figura(fig, 360), width="stretch")

    with col_b:
        st.subheader("Top 12 Áreas por Volume (2024–2026)")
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
            labels={"value": "Ocorrências", "index": ""},
        )
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(estilizar_figura(fig, 360), width="stretch")

    st.subheader("🗺️ Mapa de Corredores de Maior Fluxo (25 DPs — Real)")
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
    fig = plotar_mapa_pontos(
        mapa_dp,
        size_col="total_ocorrencias",
        color_col="total_ocorrencias",
        hover_name="delegacia",
        hover_data={"total_ocorrencias": ":,.0f", "pct_transporte": ":.1f", "lat": False, "lon": False},
        title="Volume de Subtrações de Celular por Área em São Paulo (2024–2026)",
        label_metric="Ocorrências",
        zoom=10.1,
    )
    st.plotly_chart(fig, width="stretch")

# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA REAL 2 — BENCHMARK: DADOS REAIS VS. SINTÉTICO
# ══════════════════════════════════════════════════════════════════════════════
elif pagina == "🔬 Benchmark: Dados Reais vs. Sintético":
    banner(
        "Estudo de Ablação — O que realmente melhora a previsão em dados reais?",
        "Comparação rigorosa fora da amostra em Jan–Out/2026 (treino 2024–2025) testando Lags, Vizinhos Espaciais, Clima, Luz Solar e SP156.",
    )

    if not ablation_real.empty:
        melhor_ab = ablation_real.sort_values("mae_2026").iloc[0]
        base_ab = ablation_real.iloc[0]
        ganho_wape = base_ab["wape_2026_%"] - melhor_ab["wape_2026_%"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Melhor Algoritmo (2026 Real)", melhor_ab["algoritmo"])
        c2.metric("WAPE 2026 (Melhor)", f"{melhor_ab['wape_2026_%']:.2f}%", f"-{ganho_wape:.2f} pp vs. baseline")
        c3.metric("MAE por DP / Turno", f"{melhor_ab['mae_2026']:.2f}")
        c4.metric("Top-5 Hotspot Recall", f"{melhor_ab['top5_recall_%']:.1f}%")

        st.subheader("1. Ablação Progressiva de Features (Teste Real 2026)")
        col1, col2 = st.columns([1.25, 1])
        with col1:
            st.dataframe(
                ablation_real.rename(columns={
                    "nivel": "Conjunto de Features",
                    "algoritmo": "Algoritmo",
                    "mae_2026": "MAE",
                    "rmse_2026": "RMSE",
                    "wape_2026_%": "WAPE (%)",
                    "r2_2026": "R²",
                    "top5_recall_%": "Top-5 Recall (%)",
                }),
                width="stretch",
                hide_index=True,
            )
        with col2:
            ab_poisson = ablation_real[ablation_real["algoritmo"] == "HGBR Poisson"].copy()
            fig = px.bar(
                ab_poisson,
                x="wape_2026_%",
                y="nivel",
                orientation="h",
                color="wape_2026_%",
                color_continuous_scale="Teal_r",
                labels={"wape_2026_%": "WAPE em 2026 (%) — menor é melhor", "nivel": ""},
            )
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(estilizar_figura(fig, 240), width="stretch")

    col_imp, col_ts = st.columns(2)
    with col_imp:
        if not imp_real.empty:
            st.subheader("2. Top Sinais Situacionais (Importância em 2026)")
            top12 = imp_real.head(12).sort_values("importancia_mae", ascending=True)
            fig = px.bar(
                top12,
                x="importancia_mae",
                y="feature",
                orientation="h",
                color="importancia_mae",
                color_continuous_scale="Blues",
                labels={"importancia_mae": "Ganho no MAE por permutação", "feature": ""},
            )
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(estilizar_figura(fig, 400), width="stretch")

    with col_ts:
        if not aval_real.empty:
            st.subheader("3. Série Diária 2026 — Real vs. Previsto (25 DPs)")
            suavizar = st.slider("Janela de média móvel (dias)", 1, 14, 7)
            diario = aval_real.groupby("data")[["ocorrencias", "previsto"]].sum().sort_index()
            diario["Real"] = diario["ocorrencias"].rolling(suavizar, min_periods=1).mean()
            diario["Previsto"] = diario["previsto"].rolling(suavizar, min_periods=1).mean()
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=diario.index, y=diario["Real"], name="Real (SSP-SP 2026)", line=dict(color="#EF4444", width=2.5)))
            fig.add_trace(go.Scatter(x=diario.index, y=diario["Previsto"], name="Previsto", line=dict(color="#38BDF8", width=2.5, dash="dash")))
            fig.update_layout(yaxis_title="Ocorrências / dia", hovermode="x unified")
            st.plotly_chart(estilizar_figura(fig, 350), width="stretch")

    st.info(
        "💡 **Por que o R² sintético era ~0.98 e o R² real diário é ~0.24?** "
        "Séries sintéticas seguem fórmulas suaves; no mundo real, eventos de rua (como o pico do Carnaval em fev/2026) "
        "e ruído diário criam variância alta por turno/DP. Ainda assim, adicionar lags espaciotemporais, clima, luminosidade solar "
        "e sinais SP156 reduziu o WAPE de **51,83% → 49,21%** e elevou o **Top-5 Recall para 53,2%**."
    )

# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 1 (SINTÉTICO) — VISÃO GERAL
# ══════════════════════════════════════════════════════════════════════════════
elif pagina == "📊 Visão Geral (Sintético)":
    banner(
        "Visão Geral — Série Sintética Grande SP (2018–2023)",
        "Estudo histórico sintético por delegacia/mês usado como baseline e referência educacional.",
    )

    tot = hist_f["total_ocorrencias"].sum()
    media = hist_f.groupby(["delegacia", "ano", "mes"])["total_ocorrencias"].sum().mean()
    pior = hist_f.groupby("delegacia")["total_ocorrencias"].sum().idxmax()
    taxa_media = hist_f["taxa_por_100k"].mean()
    mape = aval_f["erro_%"].abs().mean() if not aval_f.empty else 0.0

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total de Ocorrências", f"{tot:,.0f}")
    c2.metric("Média Mensal / Delegacia", f"{media:,.0f}")
    c3.metric("Taxa Média / 100k hab.", f"{taxa_media:.1f}")
    c4.metric("Delegacia + Crítica", pior)
    c5.metric("MAPE 2024", f"{mape:.1f}%")

    st.write("")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Ocorrências por delegacia (total histórico)")
        tot_del = hist_f.groupby("delegacia")["total_ocorrencias"].sum().sort_values(ascending=True)
        fig = px.bar(tot_del, orientation="h", labels={"value": "Total", "index": "Delegacia"},
                     color=tot_del.values, color_continuous_scale="Blues")
        fig.update_layout(showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(estilizar_figura(fig, 420), width="stretch")

    with col2:
        st.subheader("Composição por tipo de crime")
        tipos_tot = hist_f[TIPOS_CRIME].sum().sort_values(ascending=False)
        fig = px.pie(values=tipos_tot.values, names=[NOMES_CRIME[t] for t in tipos_tot.index],
                     color_discrete_sequence=px.colors.qualitative.Set2, hole=0.48)
        fig.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(estilizar_figura(fig, 420), width="stretch")

    st.subheader("Evolução anual do total de ocorrências")
    anual = hist_f.groupby(["ano", "delegacia"])["total_ocorrencias"].sum().reset_index()
    fig = px.line(anual, x="ano", y="total_ocorrencias", color="delegacia", markers=True,
                  labels={"total_ocorrencias": "Ocorrências", "ano": "Ano", "delegacia": "Delegacia"})
    st.plotly_chart(estilizar_figura(fig, 360), width="stretch")

# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 2 (SINTÉTICO) — MAPA
# ══════════════════════════════════════════════════════════════════════════════
elif pagina == "🗺️ Mapa de Ocorrências (Sintético)":
    banner(
        "Mapa Geoespacial de Ocorrências — Grande SP (Sintético)",
        "Distribuição espacial por delegacia, com seleção de ano e natureza criminal.",
    )

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        ano_mapa = st.select_slider("Ano de referência", options=ANOS, value=ANOS[-1])
    with col2:
        tipo_mapa = st.selectbox("Tipo de crime", ["total_ocorrencias"] + TIPOS_CRIME,
                                 format_func=lambda x: NOMES_CRIME.get(x, x))
    with col3:
        normalizar = st.toggle("Taxa por 100k hab.", value=False)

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
        metrica_label = f"{metrica_label} / 100k hab."

    fig = plotar_mapa_pontos(
        hist_mapa,
        size_col=metrica_col,
        color_col=metrica_col,
        hover_name="delegacia",
        hover_data={metrica_col: ":,.1f" if normalizar else ":,.0f", "lat": False, "lon": False},
        title=f"{metrica_label} por Delegacia — {ano_mapa}",
        label_metric=metrica_label,
        zoom=9.6,
    )
    st.plotly_chart(fig, width="stretch")

    st.subheader(f"Ranking — {ano_mapa}")
    ranking = (
        hist_mapa[["delegacia", "populacao", tipo_mapa]]
        .sort_values(tipo_mapa, ascending=False)
        .rename(columns={"delegacia": "Delegacia", "populacao": "População", tipo_mapa: "Ocorrências"})
        .reset_index(drop=True)
    )
    st.dataframe(ranking, width="stretch", height=300)

# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 3 — ANÁLISE HISTÓRICA
# ══════════════════════════════════════════════════════════════════════════════
elif pagina == "📈 Análise Histórica":
    banner(
        "Análise Histórica & Sazonalidade",
        "Padrões sazonais, matriz delegacia × mês, séries por tipo de crime e correlações.",
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Sazonalidade mensal")
        saz = hist_f.groupby("mes")["total_ocorrencias"].mean().reset_index()
        saz["mes_nome"] = saz["mes"].map(MESES_NOME)
        fig = px.bar(saz, x="mes_nome", y="total_ocorrencias",
                     labels={"mes_nome": "Mês", "total_ocorrencias": "Média de Ocorrências"},
                     color="total_ocorrencias", color_continuous_scale="Blues")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(estilizar_figura(fig, 340), width="stretch")

    with col2:
        st.subheader("Heatmap delegacia × mês")
        heat = hist_f.groupby(["delegacia", "mes"])["total_ocorrencias"].mean().reset_index()
        heat_pivot = heat.pivot(index="delegacia", columns="mes", values="total_ocorrencias")
        heat_pivot.columns = [MESES_NOME[c] for c in heat_pivot.columns]
        fig = px.imshow(heat_pivot, color_continuous_scale="YlOrRd", labels={"color": "Média"}, aspect="auto")
        st.plotly_chart(estilizar_figura(fig, 340), width="stretch")

    st.subheader("Série temporal por tipo de crime")
    tipo_hist = st.selectbox("Natureza criminal", TIPOS_CRIME, format_func=lambda x: NOMES_CRIME[x])
    serie = hist_f.groupby(["ano", "mes"])[tipo_hist].sum().reset_index()
    serie["data"] = pd.to_datetime(
        serie[["ano", "mes"]].rename(columns={"ano": "year", "mes": "month"}).assign(day=1)
    )
    fig = px.area(serie, x="data", y=tipo_hist,
                  labels={"data": "Período", tipo_hist: NOMES_CRIME[tipo_hist]},
                  color_discrete_sequence=["#38BDF8"])
    st.plotly_chart(estilizar_figura(fig, 310), width="stretch")

    st.subheader("Correlação entre variáveis")
    num_cols = ["populacao", "densidade_demografica", "idh"] + TIPOS_CRIME + ["total_ocorrencias"]
    corr = hist_f[num_cols].corr()
    fig = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, text_auto=".2f", aspect="auto")
    st.plotly_chart(estilizar_figura(fig, 480), width="stretch")

# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 4 — DESEMPENHO (2024 CALIBRADO)
# ══════════════════════════════════════════════════════════════════════════════
elif pagina == "🤖 Desempenho (2024 Calibrado)":
    banner(
        "Desempenho do Modelo Preditivo (Série 2018–2024)",
        "Validação temporal sem vazamento (treino 2018–2022 → teste 2023) e aderência ao ground truth calibrado de 2024.",
    )

    if not comp.empty:
        st.subheader("Benchmark de algoritmos (Validação Temporal 2023)")
        c_left, c_right = st.columns([1.2, 1])
        with c_left:
            st.dataframe(
                comp.rename(columns={
                    "modelo": "Modelo", "mae_teste_2023": "MAE", "rmse_teste_2023": "RMSE",
                    "r2_teste_2023": "R² (2023)", "mape_teste_2023": "MAPE (%)", "cv_r2_5fold": "CV R² (5-fold)",
                }),
                width="stretch", hide_index=True,
            )
        with c_right:
            fig = px.bar(comp.sort_values("mape_teste_2023"), x="mape_teste_2023", y="modelo", orientation="h",
                         color="mape_teste_2023", color_continuous_scale="Teal_r",
                         labels={"mape_teste_2023": "MAPE no Teste 2023 (%)", "modelo": ""})
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(estilizar_figura(fig, 220), width="stretch")

    st.divider()
    st.info("Ground truth 2024 calibrado com quedas oficiais SSP-SP / Agência SP: roubos −15%, furtos −12%, homicídios −4%.")

    if aval_f.empty:
        st.warning("Nenhuma delegacia selecionada.")
        st.stop()

    mae = aval_f["erro_absoluto"].mean()
    mape = aval_f["erro_%"].abs().mean()
    vies = aval_f["erro_%"].mean()

    c1, c2, c3 = st.columns(3)
    c1.metric("MAE médio (2024)", f"{mae:.1f} ocorr./mês")
    c2.metric("MAPE médio (2024)", f"{mape:.1f}%")
    c3.metric("Viés médio", f"{vies:+.1f}%", delta_color="inverse")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Erro % por delegacia")
        err_del = aval_f.groupby("delegacia")["erro_%"].mean().sort_values()
        fig = px.bar(err_del, orientation="h", color=err_del.values,
                     color_continuous_scale=["#EF4444", "#F59E0B", "#10B981", "#F59E0B", "#EF4444"],
                     labels={"value": "Erro %", "index": "Delegacia"})
        fig.add_vline(x=0, line_dash="dash", line_color="#F8FAFC")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(estilizar_figura(fig, 400), width="stretch")

    with col2:
        st.subheader("MAPE por delegacia")
        mape_del = aval_f.groupby("delegacia")["erro_%"].apply(lambda x: x.abs().mean()).sort_values()
        cores = ["#10B981" if v < 10 else "#F59E0B" if v < 18 else "#EF4444" for v in mape_del]
        fig = go.Figure(go.Bar(x=mape_del.values, y=mape_del.index, orientation="h", marker_color=cores))
        fig.add_vline(x=10, line_dash="dot", line_color="#10B981", annotation_text="10%")
        fig.add_vline(x=18, line_dash="dot", line_color="#F59E0B", annotation_text="18%")
        fig.update_layout(xaxis_title="MAPE (%)")
        st.plotly_chart(estilizar_figura(fig, 400), width="stretch")

    st.subheader("Evolução mensal 2024 — Real vs Previsto")
    mensal_real = aval_f.groupby("mes")["total_ocorrencias_real"].sum()
    mensal_prev = aval_f.groupby("mes")["previsao_ocorrencias"].sum()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(MESES_NOME.values()), y=mensal_real.values,
                             mode="lines+markers", name="Real (ground truth)", line=dict(color="#EF4444", width=3)))
    fig.add_trace(go.Scatter(x=list(MESES_NOME.values()), y=mensal_prev.values,
                             mode="lines+markers", name="Previsto pelo modelo", line=dict(color="#38BDF8", width=3, dash="dash")))
    fig.update_layout(xaxis_title="Mês", yaxis_title="Ocorrências", hovermode="x unified")
    st.plotly_chart(estilizar_figura(fig, 340), width="stretch")

    with st.expander("Ver dados detalhados de avaliação"):
        st.dataframe(aval_f.sort_values("erro_%", ascending=False), width="stretch")

# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 5 — PREVISÕES 2024
# ══════════════════════════════════════════════════════════════════════════════
elif pagina == "🔮 Previsões 2024":
    banner(
        "Projeções de Ocorrências — 2024",
        "Previsão mensal por delegacia gerada pelo pipeline vencedor sem vazamento de subtipos criminais.",
    )

    tot_prev = prev_f["previsao_ocorrencias"].sum()
    del_maior = prev_f.groupby("delegacia")["previsao_ocorrencias"].sum().idxmax()
    mes_pico = prev_f.groupby("mes")["previsao_ocorrencias"].sum().idxmax()

    c1, c2, c3 = st.columns(3)
    c1.metric("Total previsto 2024", f"{tot_prev:,.0f}")
    c2.metric("Delegacia + crítica", del_maior)
    c3.metric("Mês de pico", MESES_NOME[mes_pico])

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Total previsto por delegacia")
        tot_del = prev_f.groupby("delegacia")["previsao_ocorrencias"].sum().sort_values(ascending=True)
        fig = px.bar(tot_del, orientation="h", color=tot_del.values, color_continuous_scale="Oranges",
                     labels={"value": "Ocorrências previstas", "index": "Delegacia"})
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(estilizar_figura(fig, 400), width="stretch")

    with col2:
        st.subheader("Distribuição mensal prevista")
        mensal = prev_f.groupby("mes")["previsao_ocorrencias"].sum().reset_index()
        mensal["mes_nome"] = mensal["mes"].map(MESES_NOME)
        fig = px.bar(mensal, x="mes_nome", y="previsao_ocorrencias", color="previsao_ocorrencias",
                     color_continuous_scale="Oranges", labels={"mes_nome": "Mês", "previsao_ocorrencias": "Ocorrências"})
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(estilizar_figura(fig, 400), width="stretch")

    st.subheader("Série mensal prevista por delegacia")
    fig = px.line(prev_f.sort_values("mes"), x="mes", y="previsao_ocorrencias", color="delegacia", markers=True,
                  labels={"mes": "Mês", "previsao_ocorrencias": "Ocorrências Previstas", "delegacia": "Delegacia"})
    fig.update_xaxes(tickvals=list(range(1, 13)), ticktext=list(MESES_NOME.values()))
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(estilizar_figura(fig, 370), width="stretch")

    with st.expander("Tabela completa de previsões"):
        tabela = prev_f.groupby(["delegacia", "mes"])["previsao_ocorrencias"].sum().reset_index()
        tabela["mes"] = tabela["mes"].map(MESES_NOME)
        tabela.columns = ["Delegacia", "Mês", "Previsão"]
        st.dataframe(tabela, width="stretch")

# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 6 — SIMULADOR PREDITIVO
# ══════════════════════════════════════════════════════════════════════════════
elif pagina == "🧪 Simulador Preditivo":
    banner(
        "Simulador Interativo de Cenários",
        "Execute inferência em tempo real com o pipeline treinado para qualquer delegacia, mês e ano.",
    )

    col_in, col_out = st.columns([1, 1.4])
    with col_in:
        del_sim = st.selectbox("Delegacia", DELEGACIAS)
        ref = hist[hist["delegacia"] == del_sim].iloc[0]

        ano_sim = st.slider("Ano alvo", min_value=2024, max_value=2027, value=2025)
        mes_sim = st.select_slider("Mês alvo", options=list(range(1, 13)), value=1, format_func=lambda m: MESES_NOME[m])
        pop_sim = st.number_input("População", min_value=10_000, max_value=3_000_000, value=int(ref["populacao"]), step=5_000)
        dens_sim = st.number_input("Densidade demográfica (hab/km²)", min_value=500, max_value=30_000, value=int(ref["densidade_demografica"]), step=200)
        idh_sim = st.slider("IDH municipal/distrital", min_value=0.60, max_value=0.95, value=float(ref["idh"]), step=0.01)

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
        m1.metric(f"Previsão ({MESES_NOME[mes_sim]}/{ano_sim})", f"{pred_mes:,}", f"{delta_pct:+.1f}% vs média")
        m2.metric("Média histórica (2018–2023)", f"{media_hist_del:,.0f}")
        m3.metric("Taxa estimada / 100k", f"{taxa_100k:.1f}")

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
        fig.add_hline(y=media_hist_del, line_dash="dot", line_color="#F59E0B", annotation_text="Média 2018–2023")
        fig.update_layout(title=f"Trajetória Sazonal Estimada — {del_sim} ({ano_sim})", yaxis_title="Ocorrências/mês")
        st.plotly_chart(estilizar_figura(fig, 340), width="stretch")

st.divider()
st.caption("Dados reais de celulares subtraídos: Portal da Transparência SSP-SP (2024–Out/2026) · Clima/luz solar: Open-Meteo · Sinais urbanos: SP156.")

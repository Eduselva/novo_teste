"""
Dashboard Interativo — Modelo Preditivo de Ocorrências Criminais SP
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
    page_title="Criminalidade SP · Inteligência Preditiva",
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
    </style>
    """,
    unsafe_allow_html=True,
)


def garantir_artefatos() -> None:
    """Garante que dados, modelo treinado e avaliações existam antes de carregar o app."""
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


@st.cache_resource
def carregar_modelo():
    garantir_artefatos()
    return joblib.load(MODEL_PATH)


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


hist, prev, aval, comp = carregar_dados()
modelo_pipe = carregar_modelo()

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
            <div style="font-size:0.78rem;color:#94A3B8;">Analytics &amp; Previsão · SSP-SP</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    pagina = st.radio(
        "Navegação",
        [
            "📊 Visão Geral",
            "🗺️ Mapa de Ocorrências",
            "📈 Análise Histórica",
            "🤖 Desempenho do Modelo",
            "🔮 Previsões 2024",
            "🧪 Simulador Preditivo",
        ],
    )

    st.divider()
    del_sel = st.multiselect("Delegacias", DELEGACIAS, default=DELEGACIAS[:6])
    anos_sel = st.multiselect("Anos (histórico)", ANOS, default=list(ANOS))

    if not del_sel:
        del_sel = DELEGACIAS
    if not anos_sel:
        anos_sel = list(ANOS)

    st.caption(f"Filtro ativo: **{len(del_sel)}** delegacia(s) · **{len(anos_sel)}** ano(s)")

hist_f = hist[hist["delegacia"].isin(del_sel) & hist["ano"].isin(anos_sel)]
prev_f = prev[prev["delegacia"].isin(del_sel)]
aval_f = aval[aval["delegacia"].isin(del_sel)]

# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 1 — VISÃO GERAL
# ══════════════════════════════════════════════════════════════════════════════
if pagina == "📊 Visão Geral":
    banner(
        "Visão Geral — Criminalidade na Grande São Paulo",
        "Panorama histórico (2018–2023), composição por natureza criminal e acurácia do modelo preditivo em 2024.",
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
        fig = px.bar(
            tot_del,
            orientation="h",
            labels={"value": "Total de Ocorrências", "index": "Delegacia"},
            color=tot_del.values,
            color_continuous_scale="Blues",
        )
        fig.update_layout(showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(estilizar_figura(fig, 420), width="stretch")

    with col2:
        st.subheader("Composição por tipo de crime")
        tipos_tot = hist_f[TIPOS_CRIME].sum().sort_values(ascending=False)
        nomes_legiveis = [NOMES_CRIME[t] for t in tipos_tot.index]
        fig = px.pie(
            values=tipos_tot.values,
            names=nomes_legiveis,
            color_discrete_sequence=px.colors.qualitative.Set2,
            hole=0.48,
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(estilizar_figura(fig, 420), width="stretch")

    st.subheader("Evolução anual do total de ocorrências")
    anual = hist_f.groupby(["ano", "delegacia"])["total_ocorrencias"].sum().reset_index()
    fig = px.line(
        anual,
        x="ano",
        y="total_ocorrencias",
        color="delegacia",
        markers=True,
        labels={"total_ocorrencias": "Ocorrências", "ano": "Ano", "delegacia": "Delegacia"},
    )
    st.plotly_chart(estilizar_figura(fig, 360), width="stretch")

# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 2 — MAPA
# ══════════════════════════════════════════════════════════════════════════════
elif pagina == "🗺️ Mapa de Ocorrências":
    banner(
        "Mapa Geoespacial de Ocorrências — Grande SP",
        "Distribuição espacial por delegacia, com seleção de ano e natureza criminal.",
    )

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        ano_mapa = st.select_slider("Ano de referência", options=ANOS, value=ANOS[-1])
    with col2:
        tipo_mapa = st.selectbox(
            "Tipo de crime",
            ["total_ocorrencias"] + TIPOS_CRIME,
            format_func=lambda x: NOMES_CRIME.get(x, x),
        )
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

    map_fn = getattr(px, "scatter_map", None) or getattr(px, "scatter_mapbox")
    map_kwargs = dict(
        data_frame=hist_mapa,
        lat="lat",
        lon="lon",
        size=metrica_col,
        color=metrica_col,
        hover_name="delegacia",
        hover_data={metrica_col: ":,.1f" if normalizar else ":,.0f", "lat": False, "lon": False},
        color_continuous_scale="YlOrRd",
        size_max=50,
        zoom=9.6,
        title=f"{metrica_label} por Delegacia — {ano_mapa}",
        labels={metrica_col: metrica_label},
    )
    if map_fn is px.scatter_map:
        map_kwargs["map_style"] = "carto-darkmatter"
    else:
        map_kwargs["mapbox_style"] = "carto-darkmatter"

    fig = map_fn(**map_kwargs)
    fig.update_layout(height=560, margin=dict(r=0, t=42, l=0, b=0), template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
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
        "Padrões sazonais, matriz delegacia × mês, séries por tipo de crime e correlações socioeconômicas.",
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Sazonalidade mensal")
        saz = hist_f.groupby("mes")["total_ocorrencias"].mean().reset_index()
        saz["mes_nome"] = saz["mes"].map(MESES_NOME)
        fig = px.bar(
            saz,
            x="mes_nome",
            y="total_ocorrencias",
            labels={"mes_nome": "Mês", "total_ocorrencias": "Média de Ocorrências"},
            color="total_ocorrencias",
            color_continuous_scale="Blues",
        )
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(estilizar_figura(fig, 340), width="stretch")

    with col2:
        st.subheader("Heatmap delegacia × mês")
        heat = hist_f.groupby(["delegacia", "mes"])["total_ocorrencias"].mean().reset_index()
        heat_pivot = heat.pivot(index="delegacia", columns="mes", values="total_ocorrencias")
        heat_pivot.columns = [MESES_NOME[c] for c in heat_pivot.columns]
        fig = px.imshow(
            heat_pivot,
            color_continuous_scale="YlOrRd",
            labels={"color": "Média"},
            aspect="auto",
        )
        st.plotly_chart(estilizar_figura(fig, 340), width="stretch")

    st.subheader("Série temporal por tipo de crime")
    tipo_hist = st.selectbox("Natureza criminal", TIPOS_CRIME, format_func=lambda x: NOMES_CRIME[x])
    serie = hist_f.groupby(["ano", "mes"])[tipo_hist].sum().reset_index()
    serie["data"] = pd.to_datetime(
        serie[["ano", "mes"]].rename(columns={"ano": "year", "mes": "month"}).assign(day=1)
    )
    fig = px.area(
        serie,
        x="data",
        y=tipo_hist,
        labels={"data": "Período", tipo_hist: NOMES_CRIME[tipo_hist]},
        color_discrete_sequence=["#38BDF8"],
    )
    st.plotly_chart(estilizar_figura(fig, 310), width="stretch")

    st.subheader("Correlação entre variáveis")
    num_cols = ["populacao", "densidade_demografica", "idh"] + TIPOS_CRIME + ["total_ocorrencias"]
    corr = hist_f[num_cols].corr()
    fig = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, text_auto=".2f", aspect="auto")
    st.plotly_chart(estilizar_figura(fig, 480), width="stretch")

# ══════════════════════════════════════════════════════════════════════════════
# PÁGINA 4 — DESEMPENHO DO MODELO
# ══════════════════════════════════════════════════════════════════════════════
elif pagina == "🤖 Desempenho do Modelo":
    banner(
        "Desempenho do Modelo Preditivo",
        "Validação temporal sem vazamento (treino 2018–2022 → teste 2023) e aderência ao ground truth calibrado de 2024.",
    )

    if not comp.empty:
        st.subheader("Benchmark de algoritmos (Validação Temporal 2023)")
        c_left, c_right = st.columns([1.2, 1])
        with c_left:
            st.dataframe(
                comp.rename(
                    columns={
                        "modelo": "Modelo",
                        "mae_teste_2023": "MAE",
                        "rmse_teste_2023": "RMSE",
                        "r2_teste_2023": "R² (2023)",
                        "mape_teste_2023": "MAPE (%)",
                        "cv_r2_5fold": "CV R² (5-fold)",
                    }
                ),
                width="stretch",
                hide_index=True,
            )
        with c_right:
            fig = px.bar(
                comp.sort_values("mape_teste_2023"),
                x="mape_teste_2023",
                y="modelo",
                orientation="h",
                color="mape_teste_2023",
                color_continuous_scale="Teal_r",
                labels={"mape_teste_2023": "MAPE no Teste 2023 (%)", "modelo": ""},
            )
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
        fig = px.bar(
            err_del,
            orientation="h",
            color=err_del.values,
            color_continuous_scale=["#EF4444", "#F59E0B", "#10B981", "#F59E0B", "#EF4444"],
            labels={"value": "Erro %", "index": "Delegacia"},
        )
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
    fig.add_trace(go.Scatter(
        x=list(MESES_NOME.values()), y=mensal_real.values,
        mode="lines+markers", name="Real (ground truth)", line=dict(color="#EF4444", width=3),
    ))
    fig.add_trace(go.Scatter(
        x=list(MESES_NOME.values()), y=mensal_prev.values,
        mode="lines+markers", name="Previsto pelo modelo", line=dict(color="#38BDF8", width=3, dash="dash"),
    ))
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
        fig = px.bar(
            tot_del,
            orientation="h",
            color=tot_del.values,
            color_continuous_scale="Oranges",
            labels={"value": "Ocorrências previstas", "index": "Delegacia"},
        )
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(estilizar_figura(fig, 400), width="stretch")

    with col2:
        st.subheader("Distribuição mensal prevista")
        mensal = prev_f.groupby("mes")["previsao_ocorrencias"].sum().reset_index()
        mensal["mes_nome"] = mensal["mes"].map(MESES_NOME)
        fig = px.bar(
            mensal,
            x="mes_nome",
            y="previsao_ocorrencias",
            color="previsao_ocorrencias",
            color_continuous_scale="Oranges",
            labels={"mes_nome": "Mês", "previsao_ocorrencias": "Ocorrências"},
        )
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(estilizar_figura(fig, 400), width="stretch")

    st.subheader("Série mensal prevista por delegacia")
    fig = px.line(
        prev_f.sort_values("mes"),
        x="mes",
        y="previsao_ocorrencias",
        color="delegacia",
        markers=True,
        labels={"mes": "Mês", "previsao_ocorrencias": "Ocorrências Previstas", "delegacia": "Delegacia"},
    )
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
        mes_sim = st.select_slider(
            "Mês alvo",
            options=list(range(1, 13)),
            value=1,
            format_func=lambda m: MESES_NOME[m],
        )
        pop_sim = st.number_input("População", min_value=10_000, max_value=3_000_000, value=int(ref["populacao"]), step=5_000)
        dens_sim = st.number_input(
            "Densidade demográfica (hab/km²)",
            min_value=500,
            max_value=30_000,
            value=int(ref["densidade_demografica"]),
            step=200,
        )
        idh_sim = st.slider("IDH municipal/distrital", min_value=0.60, max_value=0.95, value=float(ref["idh"]), step=0.01)

    entrada = pd.DataFrame([
        {
            "ano": ano_sim,
            "mes": mes_sim,
            "mes_sin": np.sin(2 * np.pi * mes_sim / 12),
            "mes_cos": np.cos(2 * np.pi * mes_sim / 12),
            "trimestre": ((mes_sim - 1) // 3) + 1,
            "populacao": pop_sim,
            "densidade_demografica": dens_sim,
            "idh": idh_sim,
            "delegacia": del_sim,
        }
    ])
    pred_mes = max(0, int(round(float(modelo_pipe.predict(entrada)[0]))))
    media_hist_del = hist[hist["delegacia"] == del_sim]["total_ocorrencias"].mean()
    delta_pct = ((pred_mes - media_hist_del) / max(media_hist_del, 1)) * 100
    taxa_100k = (pred_mes / max(pop_sim, 1)) * 100_000

    with col_out:
        m1, m2, m3 = st.columns(3)
        m1.metric(f"Previsão ({MESES_NOME[mes_sim]}/{ano_sim})", f"{pred_mes:,}", f"{delta_pct:+.1f}% vs média")
        m2.metric("Média histórica (2018–2023)", f"{media_hist_del:,.0f}")
        m3.metric("Taxa estimada / 100k", f"{taxa_100k:.1f}")

        # Curva anual simulada para os 12 meses do ano escolhido
        meses_df = pd.DataFrame([
            {
                "ano": ano_sim,
                "mes": m,
                "mes_sin": np.sin(2 * np.pi * m / 12),
                "mes_cos": np.cos(2 * np.pi * m / 12),
                "trimestre": ((m - 1) // 3) + 1,
                "populacao": pop_sim,
                "densidade_demografica": dens_sim,
                "idh": idh_sim,
                "delegacia": del_sim,
            }
            for m in range(1, 13)
        ])
        meses_df["prev"] = np.clip(modelo_pipe.predict(meses_df), 0, None).round().astype(int)
        meses_df["mes_nome"] = meses_df["mes"].map(MESES_NOME)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=meses_df["mes_nome"],
            y=meses_df["prev"],
            mode="lines+markers",
            name=f"Projeção {ano_sim}",
            line=dict(color="#38BDF8", width=3),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.12)",
        ))
        fig.add_hline(y=media_hist_del, line_dash="dot", line_color="#F59E0B", annotation_text="Média 2018–2023")
        fig.update_layout(title=f"Trajetória Sazonal Estimada — {del_sim} ({ano_sim})", yaxis_title="Ocorrências/mês")
        st.plotly_chart(estilizar_figura(fig, 340), width="stretch")

st.divider()
st.caption("Dados históricos sintéticos inspirados na estrutura da SSP-SP · Ground truth 2024 calibrado com tendências públicas Agência SP / SSP-SP.")

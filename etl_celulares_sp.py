"""
ETL de Dados Reais — Subtração de Celulares (SSP-SP 2024–2026)
Integra microdados reais da SSP-SP, clima/luminosidade solar (Open-Meteo),
sinais urbanos geolocalizados (SP156) e calendário/eventos de São Paulo,
sem uso de proxies socioeconômicos estigmatizantes e sem vazamento temporal.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
DATA_DIR = BASE_DIR / "data"

PANEL_PATH = DATA_DIR / "celulares_sp_real_painel.csv"
PERFIS_PATH = DATA_DIR / "celulares_sp_perfis.csv"
MODAIS_PATH = DATA_DIR / "celulares_sp_modais.csv"
HOTSPOTS_PATH = DATA_DIR / "celulares_sp_hotspots_micro.csv"

DATE_START = pd.Timestamp("2024-01-01")
DATE_END = pd.Timestamp("2026-10-31")
TOP_N_DPS = 25

FERIADOS_SP = {
    # 2024
    "2024-01-01", "2024-01-25", "2024-02-12", "2024-02-13", "2024-03-29",
    "2024-04-21", "2024-05-01", "2024-05-30", "2024-07-09", "2024-09-07",
    "2024-10-12", "2024-11-02", "2024-11-15", "2024-11-20", "2024-12-25",
    # 2025
    "2025-01-01", "2025-01-25", "2025-03-03", "2025-03-04", "2025-04-18",
    "2025-04-21", "2025-05-01", "2025-06-19", "2025-07-09", "2025-09-07",
    "2025-10-12", "2025-11-02", "2025-11-15", "2025-11-20", "2025-12-25",
    # 2026
    "2026-01-01", "2026-01-25", "2026-02-16", "2026-02-17", "2026-04-03",
    "2026-04-21", "2026-05-01", "2026-06-04", "2026-07-09", "2026-09-07",
    "2026-10-12",
}

EVENTOS_SP_DATAS = {
    # Carnaval estendido + Lollapalooza + Virada Cultural (datas aproximadas/oficiais em SP)
    "2024-02-10", "2024-02-11", "2024-02-12", "2024-02-13",
    "2024-03-22", "2024-03-23", "2024-03-24",
    "2024-05-18", "2024-05-19",
    "2025-03-01", "2025-03-02", "2025-03-03", "2025-03-04",
    "2025-03-28", "2025-03-29", "2025-03-30",
    "2025-05-24", "2025-05-25",
    "2026-02-14", "2026-02-15", "2026-02-16", "2026-02-17",
    "2026-03-20", "2026-03-21", "2026-03-22",
    "2026-05-23", "2026-05-24",
}

USE_COLS = [
    "ID_DELEGACIA",
    "ANO_BO",
    "NUM_BO",
    "NOME_SECCIONAL_CIRC",
    "NOME_DELEGACIA_CIRC",
    "NOME_MUNICIPIO_CIRC",
    "DATA_OCORRENCIA_BO",
    "HORA_OCORRENCIA",
    "DESCR_PERIODO",
    "RUBRICA",
    "DESCR_CONDUTA",
    "DESCR_TIPOLOCAL",
    "LATITUDE",
    "LONGITUDE",
]


def haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Calcula matriz de distâncias Haversine (km) entre vetores de coordenadas."""
    r = 6371.0
    lat1_r = np.radians(lat1)[:, None]
    lon1_r = np.radians(lon1)[:, None]
    lat2_r = np.radians(lat2)[None, :]
    lon2_r = np.radians(lon2)[None, :]
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def extrair_faixa_horaria(df: pd.DataFrame) -> pd.Series:
    """Classifica cada BO em Madrugada/Manhã/Tarde/Noite via HORA_OCORRENCIA ou DESCR_PERIODO."""
    hora = pd.to_numeric(df["HORA_OCORRENCIA"].astype(str).str.slice(0, 2), errors="coerce")
    faixa = pd.Series(index=df.index, dtype="object")
    faixa.loc[(hora >= 0) & (hora < 6)] = "Madrugada"
    faixa.loc[(hora >= 6) & (hora < 12)] = "Manhã"
    faixa.loc[(hora >= 12) & (hora < 18)] = "Tarde"
    faixa.loc[(hora >= 18) & (hora <= 23)] = "Noite"

    mapa_periodo = {
        "De madrugada": "Madrugada",
        "Pela manhã": "Manhã",
        "A tarde": "Tarde",
        "A noite": "Noite",
    }
    fallback = df["DESCR_PERIODO"].map(mapa_periodo)
    return faixa.fillna(fallback)


def carregar_ssp_bruto() -> pd.DataFrame:
    frames = []
    for ano in (2024, 2025, 2026):
        path = RAW_DIR / f"CelularesSubtraidos_{ano}.xlsx"
        print(f"Lendo {path.name}...", flush=True)
        df = pd.read_excel(path, sheet_name=f"CELULAR_{ano}", usecols=USE_COLS, engine="calamine")
        df = df[
            (df["NOME_MUNICIPIO_CIRC"] == "S.PAULO")
            & (df["RUBRICA"].isin(["Furto (art. 155)", "Roubo (art. 157)"]))
        ].copy()
        frames.append(df)

    full = pd.concat(frames, ignore_index=True)
    full = full.drop_duplicates(subset=["ID_DELEGACIA", "ANO_BO", "NUM_BO", "RUBRICA"]).copy()
    full["data"] = pd.to_datetime(full["DATA_OCORRENCIA_BO"], errors="coerce").dt.normalize()
    full = full[(full["data"] >= DATE_START) & (full["data"] <= DATE_END)].copy()
    full["faixa_horaria"] = extrair_faixa_horaria(full)
    full = full[full["faixa_horaria"].notna()].copy()
    full["turno"] = np.where(full["faixa_horaria"].isin(["Manhã", "Tarde"]), "Diurno", "Noturno")
    full["tipo_crime"] = np.where(full["RUBRICA"].str.startswith("Furto"), "Furto", "Roubo")

    full["LATITUDE"] = pd.to_numeric(full["LATITUDE"], errors="coerce")
    full["LONGITUDE"] = pd.to_numeric(full["LONGITUDE"], errors="coerce")
    valid_geo = full["LATITUDE"].between(-24.1, -23.3) & full["LONGITUDE"].between(-46.9, -46.3)
    full.loc[~valid_geo, ["LATITUDE", "LONGITUDE"]] = np.nan

    print(f"Total de BOs deduplicados com turno válido (2024–2026): {len(full):,}", flush=True)
    return full


def carregar_clima() -> pd.DataFrame:
    weather_path = RAW_DIR / "open_meteo_sp_2024_2026.json"
    raw = json.loads(weather_path.read_text(encoding="utf-8"))["daily"]
    w = pd.DataFrame({
        "data": pd.to_datetime(raw["time"]),
        "temp_media": raw["temperature_2m_mean"],
        "temp_max": raw["temperature_2m_max"],
        "precipitacao_mm": raw["precipitation_sum"],
        "vento_max_kmh": raw["wind_speed_10m_max"],
        "horas_luz_solar": np.array(raw["daylight_duration"], dtype=float) / 3600.0,
    })
    w["choveu"] = (w["precipitacao_mm"] >= 1.0).astype(int)
    w["chuva_forte"] = (w["precipitacao_mm"] >= 10.0).astype(int)
    return w


def construir_sinais_sp156(centroides: pd.DataFrame) -> pd.DataFrame:
    sp_path = RAW_DIR / "sp156_sinais.csv"
    datas = pd.date_range(DATE_START, DATE_END, freq="D")
    base_idx = pd.MultiIndex.from_product([centroides["delegacia"], datas], names=["delegacia", "data"])
    out = pd.DataFrame(index=base_idx).reset_index()
    out["sp156_fiacao_postes_28d"] = 0.0
    out["sp156_psiu_28d"] = 0.0
    out["sp156_sinalizacao_28d"] = 0.0

    if not sp_path.exists():
        return out

    sp = pd.read_csv(sp_path)
    sp["lat"] = pd.to_numeric(sp["lat"], errors="coerce")
    sp["lon"] = pd.to_numeric(sp["lon"], errors="coerce")
    sp["data"] = pd.to_datetime(sp["data_abertura"], format="mixed", dayfirst=False, errors="coerce").dt.normalize()
    sp = sp.dropna(subset=["lat", "lon", "data"])
    sp = sp[sp["lat"].between(-24.1, -23.3) & sp["lon"].between(-46.9, -46.3)]
    sp = sp[(sp["data"] >= DATE_START) & (sp["data"] <= DATE_END)].copy()

    # Mapeia cada chamado ao centroide de DP mais próximo (até 3 km)
    dists = haversine_km(
        sp["lat"].to_numpy(),
        sp["lon"].to_numpy(),
        centroides["lat"].to_numpy(),
        centroides["lon"].to_numpy(),
    )
    nearest_idx = np.argmin(dists, axis=1)
    min_dist = dists[np.arange(len(sp)), nearest_idx]
    sp["delegacia"] = centroides["delegacia"].iloc[nearest_idx].to_numpy()
    sp = sp[min_dist <= 3.0].copy()

    mapa_col = {
        "Fiação e Postes": "fiacao_postes",
        "Poluição Sonora - PSIU": "psiu",
        "Sinalização e Circulação de Veículos e Pedestres": "sinalizacao",
    }
    sp["tipo"] = sp["assunto"].map(mapa_col)
    agg = sp.groupby(["delegacia", "data", "tipo"]).size().unstack(fill_value=0).reset_index()

    merged = out[["delegacia", "data"]].merge(agg, on=["delegacia", "data"], how="left").fillna(0)
    merged = merged.sort_values(["delegacia", "data"])

    for col_src, col_dst in [
        ("fiacao_postes", "sp156_fiacao_postes_28d"),
        ("psiu", "sp156_psiu_28d"),
        ("sinalizacao", "sp156_sinalizacao_28d"),
    ]:
        if col_src not in merged.columns:
            merged[col_src] = 0.0
        # Soma estritamente nos 28 dias anteriores (t-28 a t-1) para evitar vazamento
        merged[col_dst] = (
            merged.groupby("delegacia")[col_src]
            .transform(lambda s: s.shift(1).rolling(28, min_periods=1).sum())
            .fillna(0.0)
        )

    return merged[["delegacia", "data", "sp156_fiacao_postes_28d", "sp156_psiu_28d", "sp156_sinalizacao_28d"]]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    full = carregar_ssp_bruto()

    # Seleciona Top 25 delegacias usando apenas o período de treino (2024–2025)
    treino_raw = full[full["data"] < pd.Timestamp("2026-01-01")]
    top_dps = treino_raw["NOME_DELEGACIA_CIRC"].value_counts().head(TOP_N_DPS).index.tolist()
    df_top = full[full["NOME_DELEGACIA_CIRC"].isin(top_dps)].copy()
    treino_top = df_top[df_top["data"] < pd.Timestamp("2026-01-01")]

    centroides = (
        treino_top.dropna(subset=["LATITUDE", "LONGITUDE"])
        .groupby("NOME_DELEGACIA_CIRC")
        .agg(
            lat=("LATITUDE", "median"),
            lon=("LONGITUDE", "median"),
            seccional=("NOME_SECCIONAL_CIRC", lambda s: s.mode().iloc[0] if not s.mode().empty else "DECAP"),
        )
        .reset_index()
        .rename(columns={"NOME_DELEGACIA_CIRC": "delegacia"})
    )

    # Características urbanas situacionais (somente 2024–2025, sem IDH/proxies sociais)
    treino_top["eh_terminal"] = (
        (treino_top["DESCR_TIPOLOCAL"] == "Terminal/Estação")
        | (treino_top["DESCR_CONDUTA"] == "Interior Transporte Coletivo")
    ).astype(int)
    treino_top["eh_via_publica"] = (treino_top["DESCR_TIPOLOCAL"] == "Via Pública").astype(int)
    treino_top["eh_furto"] = (treino_top["tipo_crime"] == "Furto").astype(int)

    ctx = (
        treino_top.groupby("NOME_DELEGACIA_CIRC")
        .agg(
            prop_terminal_hist=("eh_terminal", "mean"),
            prop_via_publica_hist=("eh_via_publica", "mean"),
            prop_furto_hist=("eh_furto", "mean"),
        )
        .reset_index()
        .rename(columns={"NOME_DELEGACIA_CIRC": "delegacia"})
    )

    # Matriz de vizinhos espaciais (k=3 DPs mais próximas)
    dist_mat = haversine_km(
        centroides["lat"].to_numpy(),
        centroides["lon"].to_numpy(),
        centroides["lat"].to_numpy(),
        centroides["lon"].to_numpy(),
    )
    vizinhos_map = {}
    dps_list = centroides["delegacia"].tolist()
    for i, dp in enumerate(dps_list):
        order = np.argsort(dist_mat[i])
        vizinhos_map[dp] = [dps_list[j] for j in order if j != i][:3]

    # Painel completo (25 DPs x 2 Turnos x 1035 dias)
    datas = pd.date_range(DATE_START, DATE_END, freq="D")
    idx = pd.MultiIndex.from_product([top_dps, ["Diurno", "Noturno"], datas], names=["delegacia", "turno", "data"])
    painel = pd.DataFrame(index=idx).reset_index()

    agg_obs = (
        df_top.groupby(["NOME_DELEGACIA_CIRC", "turno", "data"])
        .agg(
            ocorrencias=("NUM_BO", "count"),
            furtos=("tipo_crime", lambda s: int((s == "Furto").sum())),
            roubos=("tipo_crime", lambda s: int((s == "Roubo").sum())),
        )
        .reset_index()
        .rename(columns={"NOME_DELEGACIA_CIRC": "delegacia"})
    )
    painel = painel.merge(agg_obs, on=["delegacia", "turno", "data"], how="left")
    painel[["ocorrencias", "furtos", "roubos"]] = painel[["ocorrencias", "furtos", "roubos"]].fillna(0).astype(int)

    painel = painel.sort_values(["delegacia", "turno", "data"]).reset_index(drop=True)

    # Lags temporais (estritamente <= t-1)
    grp = painel.groupby(["delegacia", "turno"])["ocorrencias"]
    painel["lag_1d"] = grp.shift(1)
    painel["lag_7d"] = grp.shift(7)
    painel["media_movel_7d"] = grp.transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    painel["media_movel_28d"] = grp.transform(lambda s: s.shift(1).rolling(28, min_periods=1).mean())

    # Spillover espacial dos 3 vizinhos mais próximos (média móvel de 7 dias <= t-1)
    piv_m7 = painel.pivot(index=["turno", "data"], columns="delegacia", values="media_movel_7d")
    viz_vals = pd.DataFrame(index=piv_m7.index)
    for dp, vizs in vizinhos_map.items():
        viz_vals[dp] = piv_m7[vizs].mean(axis=1)
    viz_long = viz_vals.stack().rename("vizinhos_media_7d").reset_index().rename(columns={"level_2": "delegacia"})
    painel = painel.merge(viz_long, on=["delegacia", "turno", "data"], how="left")

    # Clima & Luz solar (Open-Meteo)
    clima = carregar_clima()
    painel = painel.merge(clima, on="data", how="left")
    painel["turno_noturno"] = (painel["turno"] == "Noturno").astype(int)
    painel["indice_escuridao_noturna"] = np.where(
        painel["turno_noturno"] == 1, np.maximum(0.0, 14.0 - painel["horas_luz_solar"]), 0.0
    )

    # SP156 sinais urbanos
    sp156 = construir_sinais_sp156(centroides)
    painel = painel.merge(sp156, on=["delegacia", "data"], how="left")

    # Contexto estático (centroides + exposição transporte)
    painel = painel.merge(centroides, on="delegacia", how="left")
    painel = painel.merge(ctx, on="delegacia", how="left")

    # Calendário & Eventos SP
    painel["ano"] = painel["data"].dt.year
    painel["mes"] = painel["data"].dt.month
    painel["dia"] = painel["data"].dt.day
    painel["dia_semana"] = painel["data"].dt.day_of_week
    painel["fim_de_semana"] = (painel["dia_semana"] >= 5).astype(int)
    painel["mes_sin"] = np.sin(2 * np.pi * painel["mes"] / 12)
    painel["mes_cos"] = np.cos(2 * np.pi * painel["mes"] / 12)
    painel["dia_sem_sin"] = np.sin(2 * np.pi * painel["dia_semana"] / 7)
    painel["dia_sem_cos"] = np.cos(2 * np.pi * painel["dia_semana"] / 7)
    painel["janela_pagamento"] = (painel["dia"] <= 7).astype(int)
    data_str = painel["data"].dt.strftime("%Y-%m-%d")
    painel["feriado_sp"] = data_str.isin(FERIADOS_SP).astype(int)
    pico_compras = ((painel["mes"] == 11) & (painel["dia"] >= 22)) | ((painel["mes"] == 12) & (painel["dia"].between(10, 24)))
    painel["evento_ou_pico_sp"] = (data_str.isin(EVENTOS_SP_DATAS) | pico_compras).astype(int)
    painel["ferias_escolares"] = painel["mes"].isin([1, 7]).astype(int)

    # Remove primeiros 7 dias sem lag_7d completo para treino/teste limpos
    painel = painel.dropna(subset=["lag_7d", "lag_1d"]).copy()
    painel["data"] = painel["data"].dt.strftime("%Y-%m-%d")
    painel.to_csv(PANEL_PATH, index=False)
    print(f"Painel salvo: {PANEL_PATH} ({len(painel):,} linhas)", flush=True)

    # Tabela de perfis de prevenção para o cidadão (DP x dia_semana x faixa_horaria)
    df_top["dia_semana"] = df_top["data"].dt.day_of_week
    df_top["eh_terminal"] = (
        (df_top["DESCR_TIPOLOCAL"] == "Terminal/Estação")
        | (df_top["DESCR_CONDUTA"] == "Interior Transporte Coletivo")
    ).astype(int)
    df_top["eh_via_publica"] = (df_top["DESCR_TIPOLOCAL"] == "Via Pública").astype(int)

    perfis = (
        df_top.groupby(["NOME_DELEGACIA_CIRC", "dia_semana", "faixa_horaria"])
        .agg(
            total_ocorrencias=("NUM_BO", "count"),
            furtos=("tipo_crime", lambda s: int((s == "Furto").sum())),
            roubos=("tipo_crime", lambda s: int((s == "Roubo").sum())),
            prop_terminal=("eh_terminal", "mean"),
            prop_via_publica=("eh_via_publica", "mean"),
            local_mais_comum=("DESCR_TIPOLOCAL", lambda s: s.mode().iloc[0] if not s.mode().empty else "Via Pública"),
        )
        .reset_index()
        .rename(columns={"NOME_DELEGACIA_CIRC": "delegacia"})
        .merge(centroides, on="delegacia", how="left")
    )
    perfis.to_csv(PERFIS_PATH, index=False)
    print(f"Perfis salvos: {PERFIS_PATH} ({len(perfis):,} linhas)", flush=True)

    # Perfil real por Modal de Transporte (DP x faixa_horaria x modal)
    conduta = df_top["DESCR_CONDUTA"].fillna("")
    local = df_top["DESCR_TIPOLOCAL"].fillna("")
    df_top["modal"] = np.select(
        [
            (local == "Terminal/Estação") | (conduta == "Interior Transporte Coletivo"),
            conduta.isin(["Interior de Veículo", "Veículo", "Aplicativo de Mobilidade Urbana"])
            | local.isin(["Estacionamento/Garagem", "Rodovia/Estrada"]),
            local.isin(["Comércio e Serviços", "Restaurante e Afins", "Lazer e Recreação", "Shopping Center"]),
        ],
        [
            "Transporte Público",
            "Carro / App",
            "Comércio / Lazer",
        ],
        default="A pé / Rua",
    )

    modais = (
        df_top.groupby(["NOME_DELEGACIA_CIRC", "faixa_horaria", "modal"])
        .agg(
            ocorrencias=("NUM_BO", "count"),
            furtos=("tipo_crime", lambda s: int((s == "Furto").sum())),
            roubos=("tipo_crime", lambda s: int((s == "Roubo").sum())),
        )
        .reset_index()
        .rename(columns={"NOME_DELEGACIA_CIRC": "delegacia"})
    )
    modais.to_csv(MODAIS_PATH, index=False)
    print(f"Modais salvos: {MODAIS_PATH} ({len(modais):,} linhas)", flush=True)

    # Micro-hotspots anonimizados (~500m grid 0.005 graus) para o mapa estilo Waze
    geo_ok = df_top.dropna(subset=["LATITUDE", "LONGITUDE"]).copy()
    geo_ok["grid_lat"] = (geo_ok["LATITUDE"] / 0.005).round() * 0.005
    geo_ok["grid_lon"] = (geo_ok["LONGITUDE"] / 0.005).round() * 0.005
    geo_ok["eh_noturno"] = (geo_ok["turno"] == "Noturno").astype(int)

    hotspots = (
        geo_ok.groupby(["NOME_DELEGACIA_CIRC", "grid_lat", "grid_lon"])
        .agg(
            total_ocorrencias=("NUM_BO", "count"),
            furtos=("tipo_crime", lambda s: int((s == "Furto").sum())),
            roubos=("tipo_crime", lambda s: int((s == "Roubo").sum())),
            pct_noturno=("eh_noturno", "mean"),
            faixa_pico=("faixa_horaria", lambda s: s.mode().iloc[0] if not s.mode().empty else "Noite"),
            modal_pico=("modal", lambda s: s.mode().iloc[0] if not s.mode().empty else "A pé / Rua"),
        )
        .reset_index()
        .rename(columns={"NOME_DELEGACIA_CIRC": "delegacia", "grid_lat": "lat", "grid_lon": "lon"})
    )
    hotspots = hotspots[hotspots["total_ocorrencias"] >= 35].copy()
    hotspots["lat"] = hotspots["lat"].round(4)
    hotspots["lon"] = hotspots["lon"].round(4)
    hotspots["pct_noturno"] = hotspots["pct_noturno"].round(3)
    hotspots.to_csv(HOTSPOTS_PATH, index=False)
    print(f"Micro-hotspots salvos: {HOTSPOTS_PATH} ({len(hotspots):,} células ~500m)", flush=True)


if __name__ == "__main__":
    main()

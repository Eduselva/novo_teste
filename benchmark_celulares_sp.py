"""
Benchmark e Estudo de Ablação — Subtração de Celulares (Dados Reais SSP-SP 2024–2026)
Treino estritamente temporal (2024–2025) e teste fora da amostra em Jan–Out/2026.
Compara Baseline vs. Lags Espaciotemporais vs. Enriquecido (Clima + Luz Solar + SP156 + Eventos).
"""

from pathlib import Path
import sys
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "celulares_sp_real_painel.csv"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

CAT_FEATURES = ["delegacia", "turno"]

LEVEL_1_NUM = [
    "mes_sin",
    "mes_cos",
    "dia_sem_sin",
    "dia_sem_cos",
    "fim_de_semana",
]

LEVEL_2_NUM = LEVEL_1_NUM + [
    "lag_1d",
    "lag_7d",
    "media_movel_7d",
    "media_movel_28d",
    "vizinhos_media_7d",
    "prop_terminal_hist",
    "prop_via_publica_hist",
]

LEVEL_3_CURATED = LEVEL_2_NUM + [
    "temp_media",
    "temp_max",
    "precipitacao_mm",
    "horas_luz_solar",
    "indice_escuridao_noturna",
    "sp156_psiu_28d",
    "sp156_sinalizacao_28d",
    "janela_pagamento",
    "feriado_sp",
]

TARGET = "ocorrencias"


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sum(np.abs(y_true - y_pred)) / max(np.sum(y_true), 1.0) * 100.0)


def top_k_recall(df_test: pd.DataFrame, preds: np.ndarray, k: int = 5) -> float:
    tmp = df_test[["data", "turno", "delegacia", TARGET]].copy()
    tmp["pred"] = preds
    recalls = []
    for _, grp in tmp.groupby(["data", "turno"]):
        if len(grp) < k:
            continue
        top_real = set(grp.nlargest(k, TARGET)["delegacia"])
        top_pred = set(grp.nlargest(k, "pred")["delegacia"])
        recalls.append(len(top_real & top_pred) / k)
    return float(np.mean(recalls) * 100.0) if recalls else 0.0


def criar_pipeline(num_cols: list[str], model, scale_num: bool = False) -> Pipeline:
    num_trans = StandardScaler() if scale_num else "passthrough"
    prep = ColumnTransformer(
        transformers=[
            ("num", num_trans, num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ]
    )
    return Pipeline([("prep", prep), ("model", model)])


def configurar_estilo() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#F8FAFC",
        "axes.edgecolor": "#CBD5E1",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.alpha": 0.8,
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
    })


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    configurar_estilo()

    if not DATA_PATH.exists():
        import etl_celulares_sp
        etl_celulares_sp.main()

    df = pd.read_csv(DATA_PATH)
    df["data_dt"] = pd.to_datetime(df["data"])
    treino = df[df["ano"] < 2026].copy()
    teste = df[df["ano"] == 2026].copy()

    print("=" * 72)
    print("BENCHMARK REAL — SUBTRAÇÃO DE CELULARES EM SÃO PAULO (2024–2026)")
    print("=" * 72)
    print(f"Treino (2024–2025): {len(treino):,} registros | Teste (2026): {len(teste):,} registros")

    experimentos = [
        ("Nível 1: Baseline (Local + Calendário)", "HGBR Poisson", LEVEL_1_NUM,
         HistGradientBoostingRegressor(loss="poisson", max_iter=300, max_depth=6, learning_rate=0.05, min_samples_leaf=30, l2_regularization=1.0, random_state=42), False),
        ("Nível 2: + Lags Temporais & Espaciais", "HGBR Poisson", LEVEL_2_NUM,
         HistGradientBoostingRegressor(loss="poisson", max_iter=300, max_depth=6, learning_rate=0.05, min_samples_leaf=30, l2_regularization=1.0, random_state=42), False),
        ("Nível 3: + Clima, Luz Solar, SP156 & Feriados", "HGBR Poisson", LEVEL_3_CURATED,
         HistGradientBoostingRegressor(loss="poisson", max_iter=300, max_depth=6, learning_rate=0.05, min_samples_leaf=30, l2_regularization=1.0, random_state=42), False),
        ("Nível 3: + Clima, Luz Solar, SP156 & Feriados", "HGBR Quadrático", LEVEL_3_CURATED,
         HistGradientBoostingRegressor(loss="squared_error", max_iter=300, max_depth=6, learning_rate=0.05, min_samples_leaf=30, l2_regularization=1.0, random_state=42), False),
        ("Nível 3: + Clima, Luz Solar, SP156 & Feriados", "Ridge Linear", LEVEL_3_CURATED,
         Ridge(alpha=5.0, random_state=42), True),
        ("Nível 3: + Clima, Luz Solar, SP156 & Feriados", "Random Forest", LEVEL_3_CURATED,
         RandomForestRegressor(n_estimators=160, max_depth=12, min_samples_leaf=10, random_state=42, n_jobs=-1), False),
    ]

    resultados = []
    pipelines = {}

    for nivel, alg, num_cols, est, scale in experimentos:
        cols = CAT_FEATURES + num_cols
        pipe = criar_pipeline(num_cols, est, scale_num=scale)
        pipe.fit(treino[cols], treino[TARGET])
        preds = np.clip(pipe.predict(teste[cols]), 0.0, None)

        y_true = teste[TARGET].to_numpy()
        mae = mean_absolute_error(y_true, preds)
        rmse = float(np.sqrt(mean_squared_error(y_true, preds)))
        r2 = r2_score(y_true, preds)
        err_wape = wape(y_true, preds)
        top5 = top_k_recall(teste, preds, k=5)

        chave = f"{nivel} | {alg}"
        pipelines[chave] = (pipe, cols, preds)
        resultados.append({
            "nivel": nivel,
            "algoritmo": alg,
            "mae_2026": round(mae, 3),
            "rmse_2026": round(rmse, 3),
            "wape_2026_%": round(err_wape, 2),
            "r2_2026": round(r2, 4),
            "top5_recall_%": round(top5, 1),
        })
        print(f"  {nivel:46s} | {alg:15s} | MAE={mae:.2f} | WAPE={err_wape:.2f}% | R²={r2:.4f} | Top5={top5:.1f}%")

    df_res = pd.DataFrame(resultados)
    df_res.to_csv(OUTPUTS_DIR / "benchmark_celulares_ablation.csv", index=False)

    melhor_row = df_res.sort_values("mae_2026").iloc[0]
    melhor_chave = f"{melhor_row['nivel']} | {melhor_row['algoritmo']}"
    melhor_pipe, melhor_cols, melhor_preds = pipelines[melhor_chave]

    print(f"\nMelhor configuração em 2026: {melhor_chave}")
    joblib.dump(melhor_pipe, MODELS_DIR / "modelo_celulares_sp.pkl")

    # Salva avaliação detalhada 2026
    df_aval = teste[["data", "delegacia", "turno", "dia_semana", "temp_max", "precipitacao_mm", "horas_luz_solar", TARGET]].copy()
    df_aval["previsto"] = np.round(melhor_preds, 2)
    df_aval["erro_abs"] = np.abs(df_aval[TARGET] - df_aval["previsto"]).round(2)
    df_aval.to_csv(OUTPUTS_DIR / "celulares_2026_avaliacao.csv", index=False)

    # Importância por permutação no conjunto de teste 2026
    perm = permutation_importance(
        melhor_pipe,
        teste[melhor_cols],
        teste[TARGET],
        n_repeats=5,
        random_state=42,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )
    df_imp = (
        pd.DataFrame({
            "feature": melhor_cols,
            "importancia_mae": perm.importances_mean,
        })
        .sort_values("importancia_mae", ascending=False)
    )
    df_imp.to_csv(OUTPUTS_DIR / "celulares_importancia_situacional.csv", index=False)

    # Gráfico resumo 2x2
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle(
        "Dados Reais SSP-SP (2024–2026): Subtração de Celulares — Ablação & Avaliação 2026",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # 1. Ablation (HGBR Poisson Nível 1 -> 2 -> 3)
    ablation = df_res[df_res["algoritmo"] == "HGBR Poisson"].copy()
    labels_ab = ["Nível 1\n(Local + Calendário)", "Nível 2\n(+ Lags & Vizinhos)", "Nível 3\n(+ Clima, Luz, SP156)"]
    cores_ab = ["#94A3B8", "#3B82F6", "#10B981"]
    bars = axes[0, 0].bar(labels_ab, ablation["wape_2026_%"], color=cores_ab, width=0.55)
    axes[0, 0].set_title("Impacto das Features no Erro (WAPE % em 2026)")
    axes[0, 0].set_ylabel("WAPE (%) — menor é melhor")
    axes[0, 0].set_ylim(0, ablation["wape_2026_%"].max() * 1.25)
    for bar, (_, row) in zip(bars, ablation.iterrows()):
        axes[0, 0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{row['wape_2026_%']:.2f}%\n(R²={row['r2_2026']:.3f})",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # 2. Série diária agregada 2026 (média móvel 7 dias para clareza visual)
    diario = df_aval.groupby("data")[[TARGET, "previsto"]].sum().sort_index()
    diario_dt = pd.to_datetime(diario.index)
    axes[0, 1].plot(diario_dt, diario[TARGET].rolling(7).mean(), color="#EF4444", linewidth=2.2, label="Real (média móvel 7d)")
    axes[0, 1].plot(diario_dt, diario["previsto"].rolling(7).mean(), color="#2563EB", linewidth=2.2, linestyle="--", label="Previsto (média móvel 7d)")
    axes[0, 1].set_title("2026 Fora da Amostra: Total Diário nas 25 DPs (Jan–Out)")
    axes[0, 1].set_ylabel("Ocorrências / dia")
    axes[0, 1].legend()

    # 3. Top 12 Features Situacionais (Permutation Importance)
    top_imp = df_imp.head(12).sort_values("importancia_mae", ascending=True)
    axes[1, 0].barh(top_imp["feature"], top_imp["importancia_mae"], color="#0EA5E9", edgecolor="white")
    axes[1, 0].set_title("Top 12 Sinais Situacionais (Importância por Permutação em 2026)")
    axes[1, 0].set_xlabel("Impacto no MAE ao permutar feature")

    # 4. Real vs Previsto por Dia da Semana & Turno
    dias_pt = {0: "Seg", 1: "Ter", 2: "Qua", 3: "Qui", 4: "Sex", 5: "Sáb", 6: "Dom"}
    sem = df_aval.groupby(["dia_semana", "turno"])[[TARGET, "previsto"]].mean().reset_index()
    for turno, cor in [("Diurno", "#F59E0B"), ("Noturno", "#6366F1")]:
        sub = sem[sem["turno"] == turno].sort_values("dia_semana")
        axes[1, 1].plot([dias_pt[d] for d in sub["dia_semana"]], sub[TARGET], "o-", color=cor, linewidth=2.2, label=f"{turno} Real")
        axes[1, 1].plot([dias_pt[d] for d in sub["dia_semana"]], sub["previsto"], "s--", color=cor, linewidth=1.5, alpha=0.75, label=f"{turno} Previsto")
    axes[1, 1].set_title("Padrão Semanal e por Turno — Real vs. Previsto (2026)")
    axes[1, 1].set_ylabel("Média por DP / Turno")
    axes[1, 1].legend(ncol=2, fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_img = OUTPUTS_DIR / "06_benchmark_celulares_real.png"
    plt.savefig(out_img, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Gráfico salvo: {out_img.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()

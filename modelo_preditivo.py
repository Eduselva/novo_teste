"""
Modelo Preditivo de Ocorrências Criminais — SSP-SP
Treinamento com validação temporal (2018-2022 -> 2023), sem vazamento de dados,
e projeção mensal para 2024 por delegacia da Grande São Paulo.
"""

from pathlib import Path
import sys
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "crimes_ssp_sp.csv"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from data.gerar_dados_ssp import gerar_dataset  # noqa: E402

NUM_FEATURES = [
    "ano",
    "mes",
    "mes_sin",
    "mes_cos",
    "trimestre",
    "populacao",
    "densidade_demografica",
    "idh",
]
CAT_FEATURES = ["delegacia"]
FEATURES = NUM_FEATURES + CAT_FEATURES
TARGET = "total_ocorrencias"
SUBCRIMES = ["furtos", "roubos", "lesao_corporal", "estelionato", "trafico_drogas", "homicidios_dolosos"]

PALETTE = {
    "primary": "#2563EB",
    "secondary": "#0EA5E9",
    "accent": "#F97316",
    "success": "#10B981",
    "danger": "#EF4444",
    "muted": "#64748B",
}


def configurar_estilo_graficos() -> None:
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
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    })


def criar_preprocessador() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ]
    )


def gerar_analise_exploratoria(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(
        "Análise Exploratória — Ocorrências Criminais na Grande SP (2018–2023)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    axes[0, 0].hist(df[TARGET], bins=36, edgecolor="white", color=PALETTE["primary"], alpha=0.9)
    axes[0, 0].axvline(df[TARGET].mean(), color=PALETTE["danger"], linestyle="--", linewidth=1.6,
                       label=f"Média: {df[TARGET].mean():.0f}")
    axes[0, 0].set_title("Distribuição Mensal por Delegacia")
    axes[0, 0].set_xlabel("Total de Ocorrências")
    axes[0, 0].set_ylabel("Frequência")
    axes[0, 0].legend()

    media_mes = df.groupby("mes")[TARGET].mean()
    meses_label = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun", "Jul", "Ago", "Set", "Out", "Nov", "Dez"]
    axes[0, 1].plot(media_mes.index, media_mes.values, marker="o", color=PALETTE["success"], linewidth=2.5)
    axes[0, 1].fill_between(media_mes.index, media_mes.values, media_mes.values.min() * 0.95,
                            color=PALETTE["success"], alpha=0.12)
    axes[0, 1].set_title("Sazonalidade Mensal (Média Geral)")
    axes[0, 1].set_xlabel("Mês")
    axes[0, 1].set_ylabel("Média de Ocorrências")
    axes[0, 1].set_xticks(range(1, 13))
    axes[0, 1].set_xticklabels(meses_label)

    top10 = df.groupby("delegacia")[TARGET].mean().nlargest(10).sort_values()
    axes[1, 0].barh(top10.index, top10.values, color=PALETTE["accent"], edgecolor="white")
    axes[1, 0].set_title("Top 10 Delegacias (Média Mensal)")
    axes[1, 0].set_xlabel("Média de Ocorrências/Mês")
    for idx, val in enumerate(top10.values):
        axes[1, 0].text(val + 8, idx, f"{val:.0f}", va="center", fontsize=8.5, color="#334155")

    num_cols = ["populacao", "densidade_demografica", "idh", "ano", TARGET]
    corr = df[num_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", ax=axes[1, 1], vmin=-1, vmax=1,
                linewidths=0.5, cbar_kws={"shrink": 0.85})
    axes[1, 1].set_title("Correlação entre Variáveis Estruturais")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = OUTPUTS_DIR / "01_analise_exploratoria.png"
    plt.savefig(out, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Gráfico salvo: {out.relative_to(BASE_DIR)}")


def treinar_e_avaliar(df: pd.DataFrame) -> tuple[str, dict, pd.DataFrame]:
    # Validação temporal realista: treina em 2018-2022 e avalia em 2023
    treino = df[df["ano"] < 2023]
    teste = df[df["ano"] == 2023]

    X_train, y_train = treino[FEATURES], treino[TARGET]
    X_test, y_test = teste[FEATURES], teste[TARGET]

    print(f"\nSplit temporal -> Treino (2018-2022): {len(X_train)} | Teste (2023): {len(X_test)}")

    candidatos = {
        "Regressão Linear": LinearRegression(),
        "Ridge (alpha=1.0)": Ridge(alpha=1.0, random_state=42),
        "Ridge (Log-Target)": TransformedTargetRegressor(
            regressor=Ridge(alpha=1.0, random_state=42),
            func=np.log1p,
            inverse_func=np.expm1,
        ),
        "Random Forest": RandomForestRegressor(n_estimators=250, max_depth=14, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.06, random_state=42),
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    resultados = {}
    linhas_comp = []

    print("\n--- Treinando e avaliando modelos (validação temporal em 2023) ---")
    for nome, estimador in candidatos.items():
        pipe = Pipeline([
            ("prep", criar_preprocessador()),
            ("model", estimador),
        ])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        r2 = r2_score(y_test, y_pred)
        mape = float((np.abs(y_test - y_pred) / np.maximum(y_test, 1)).mean() * 100)
        cv_r2 = float(cross_val_score(pipe, df[FEATURES], df[TARGET], cv=kf, scoring="r2").mean())

        resultados[nome] = {
            "MAE": mae,
            "RMSE": rmse,
            "R²": r2,
            "MAPE_%": mape,
            "CV R²": cv_r2,
            "pipeline": pipe,
            "pred": y_pred,
            "y_test": y_test,
        }
        linhas_comp.append({
            "modelo": nome,
            "mae_teste_2023": round(mae, 2),
            "rmse_teste_2023": round(rmse, 2),
            "r2_teste_2023": round(r2, 4),
            "mape_teste_2023": round(mape, 2),
            "cv_r2_5fold": round(cv_r2, 4),
        })
        print(
            f"  {nome:20s} | MAE={mae:6.1f} | RMSE={rmse:6.1f} | "
            f"MAPE={mape:5.2f}% | R²(2023)={r2:.4f} | CV R²={cv_r2:.4f}"
        )

    df_comp = pd.DataFrame(linhas_comp).sort_values("r2_teste_2023", ascending=False)
    df_comp.to_csv(OUTPUTS_DIR / "comparacao_modelos.csv", index=False)

    melhor_nome = df_comp.iloc[0]["modelo"]
    return melhor_nome, resultados, df_comp


def gerar_graficos_avaliacao(melhor_nome: str, resultados: dict) -> None:
    melhor = resultados[melhor_nome]
    y_test = melhor["y_test"]
    y_pred = melhor["pred"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    fig.suptitle(f"Avaliação Temporal (Teste 2023) — Melhor Modelo: {melhor_nome}",
                 fontsize=13.5, fontweight="bold", y=1.01)

    axes[0].scatter(y_test, y_pred, alpha=0.55, color=PALETTE["primary"], s=24, edgecolors="white", linewidth=0.4)
    lim = [min(y_test.min(), y_pred.min()) * 0.95, max(y_test.max(), y_pred.max()) * 1.05]
    axes[0].plot(lim, lim, "--", color=PALETTE["danger"], linewidth=1.6, label="Referência ideal")
    axes[0].set_xlabel("Real (2023)")
    axes[0].set_ylabel("Previsto")
    axes[0].set_title(f"Real vs Previsto\nR² = {melhor['R²']:.4f} | MAPE = {melhor['MAPE_%']:.1f}%")
    axes[0].legend()

    residuos = y_test.values - y_pred
    axes[1].scatter(y_pred, residuos, alpha=0.55, color=PALETTE["accent"], s=24, edgecolors="white", linewidth=0.4)
    axes[1].axhline(0, color="#0F172A", linewidth=1.4, linestyle="--")
    axes[1].set_xlabel("Valor Previsto")
    axes[1].set_ylabel("Resíduo (Real − Previsto)")
    axes[1].set_title(f"Distribuição dos Resíduos\nMAE = {melhor['MAE']:.1f} ocorrências/mês")

    nomes = list(resultados.keys())
    mapes = [resultados[n]["MAPE_%"] for n in nomes]
    cores = [PALETTE["success"] if n == melhor_nome else "#94A3B8" for n in nomes]
    bars = axes[2].barh(nomes, mapes, color=cores, edgecolor="white")
    axes[2].set_xlabel("MAPE no Teste 2023 (%) — menor é melhor")
    axes[2].set_title("Comparação de Modelos (MAPE)")
    axes[2].set_xlim(0, max(mapes) * 1.25)
    for bar, val in zip(bars, mapes):
        axes[2].text(val + 0.15, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=9)

    plt.tight_layout()
    out = OUTPUTS_DIR / "02_avaliacao_modelo.png"
    plt.savefig(out, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Gráfico salvo: {out.relative_to(BASE_DIR)}")


def gerar_grafico_importancia(resultados: dict) -> None:
    rf_pipe = resultados["Random Forest"]["pipeline"]
    prep = rf_pipe.named_steps["prep"]
    feature_names = prep.get_feature_names_out()
    importancias = rf_pipe.named_steps["model"].feature_importances_

    # Agrega importâncias one-hot das delegacias em um único grupo legível + top features
    serie = pd.Series(importancias, index=feature_names)
    limpos = {}
    for nome, val in serie.items():
        if nome.startswith("cat__delegacia_"):
            limpos["delegacia (One-Hot agregado)"] = limpos.get("delegacia (One-Hot agregado)", 0.0) + val
        else:
            limpos[nome.replace("num__", "")] = val

    feat_imp = pd.Series(limpos).sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    cores = [PALETTE["primary"] if v >= feat_imp.median() else PALETTE["secondary"] for v in feat_imp.values]
    bars = ax.barh(feat_imp.index, feat_imp.values, color=cores, edgecolor="white")
    ax.set_title("Importância Relativa das Variáveis (Random Forest — Sem Vazamento)", pad=12)
    ax.set_xlabel("Importância")
    ax.set_xlim(0, feat_imp.max() * 1.18)
    for bar, val in zip(bars, feat_imp.values):
        ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2, f"{val * 100:.1f}%", va="center", fontsize=9)

    plt.tight_layout()
    out = OUTPUTS_DIR / "03_importancia_features.png"
    plt.savefig(out, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Gráfico salvo: {out.relative_to(BASE_DIR)}")


def gerar_previsoes_2024(df: pd.DataFrame, modelo_final: Pipeline) -> pd.DataFrame:
    # Retreina o melhor pipeline com todo o histórico 2018-2023 para projetar 2024
    modelo_final.fit(df[FEATURES], df[TARGET])

    df_2023 = df[df["ano"] == 2023]
    prop_2023 = (
        df_2023.groupby("delegacia")[SUBCRIMES]
        .sum()
        .div(df_2023.groupby("delegacia")[TARGET].sum(), axis=0)
    )

    base_delegacias = df[["delegacia", "populacao", "densidade_demografica", "idh"]].drop_duplicates()
    registros_fut = []
    for _, row in base_delegacias.iterrows():
        for mes in range(1, 13):
            registros_fut.append({
                "ano": 2024,
                "mes": mes,
                "mes_sin": np.sin(2 * np.pi * mes / 12),
                "mes_cos": np.cos(2 * np.pi * mes / 12),
                "trimestre": ((mes - 1) // 3) + 1,
                "populacao": row["populacao"],
                "densidade_demografica": row["densidade_demografica"],
                "idh": row["idh"],
                "delegacia": row["delegacia"],
            })

    df_futuro = pd.DataFrame(registros_fut)
    preds = np.clip(modelo_final.predict(df_futuro[FEATURES]), 0, None)
    df_futuro["previsao_ocorrencias"] = np.round(preds).astype(int)

    # Estima distribuição por tipo de crime com base na proporção observada em 2023
    for sub in SUBCRIMES:
        df_futuro[sub] = (
            df_futuro["previsao_ocorrencias"] * df_futuro["delegacia"].map(prop_2023[sub])
        ).round().astype(int)

    df_futuro.to_csv(OUTPUTS_DIR / "previsoes_2024.csv", index=False)
    print(f"\nPrevisões salvas: {(OUTPUTS_DIR / 'previsoes_2024.csv').relative_to(BASE_DIR)}")

    resumo_futuro = df_futuro.groupby("delegacia")["previsao_ocorrencias"].sum().sort_values(ascending=False)
    print(resumo_futuro.to_string())

    fig, ax = plt.subplots(figsize=(11, 5.8))
    top5 = resumo_futuro.head(5).index.tolist()
    meses_label = ["Jan", "Fev", "Mar", "Abr", "Mai", "Jun", "Jul", "Ago", "Set", "Out", "Nov", "Dez"]
    cores_top = ["#2563EB", "#EF4444", "#10B981", "#F59E0B", "#8B5CF6"]

    for cor, del_name in zip(cores_top, top5):
        subset = df_futuro[df_futuro["delegacia"] == del_name].sort_values("mes")
        ax.plot(subset["mes"], subset["previsao_ocorrencias"], marker="o", linewidth=2.2,
                color=cor, label=del_name)

    ax.set_title("Projeção Mensal de Ocorrências para 2024 — Top 5 Delegacias", pad=12)
    ax.set_xlabel("Mês")
    ax.set_ylabel("Ocorrências Previstas")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(meses_label)
    ax.legend(frameon=True, facecolor="white")

    plt.tight_layout()
    out = OUTPUTS_DIR / "04_previsao_2024.png"
    plt.savefig(out, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Gráfico salvo: {out.relative_to(BASE_DIR)}")

    return df_futuro


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    configurar_estilo_graficos()

    print("=" * 64)
    print("MODELO PREDITIVO DE OCORRÊNCIAS CRIMINAIS — SSP-SP")
    print("=" * 64)

    if not DATA_PATH.exists():
        print("\nGerando dataset sintético...")
        gerar_dataset(DATA_PATH)

    df = pd.read_csv(DATA_PATH)
    print(f"\nDataset carregado: {df.shape[0]} registros, {df.shape[1]} colunas")

    gerar_analise_exploratoria(df)
    melhor_nome, resultados, _ = treinar_e_avaliar(df)
    gerar_graficos_avaliacao(melhor_nome, resultados)
    gerar_grafico_importancia(resultados)

    melhor = resultados[melhor_nome]
    modelo_final = melhor["pipeline"]
    df_futuro = gerar_previsoes_2024(df, modelo_final)

    model_path = MODELS_DIR / "modelo_ocorrencias_sp.pkl"
    joblib.dump(modelo_final, model_path)
    print(f"\nModelo exportado: {model_path.relative_to(BASE_DIR)}")

    print("\n" + "=" * 64)
    print("RELATÓRIO FINAL")
    print("=" * 64)
    print(f"Melhor modelo       : {melhor_nome}")
    print(f"R² (teste 2023)     : {melhor['R²']:.4f}")
    print(f"MAPE (teste 2023)   : {melhor['MAPE_%']:.2f}%")
    print(f"MAE (teste 2023)    : {melhor['MAE']:.1f} ocorrências/mês")
    print(f"RMSE (teste 2023)   : {melhor['RMSE']:.1f} ocorrências/mês")
    print(f"CV R² (5-fold)      : {melhor['CV R²']:.4f}")
    print(f"Total previsto 2024 : {df_futuro['previsao_ocorrencias'].sum():,} ocorrências")
    print("=" * 64)


if __name__ == "__main__":
    main()

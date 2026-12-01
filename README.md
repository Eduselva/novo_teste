# 🛡️ Inteligência Preditiva & Prevenção — Criminalidade SP (SSP-SP)

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge)](LICENSE)

Projeto completo de Ciência de Dados e Machine Learning aplicado à segurança urbana na **Grande São Paulo**, com **duas frentes integradas**:

1. **📱 Prevenção ao Cidadão com Dados Reais (2024–Out/2026):** Análise e previsão diária por turno (`Diurno` / `Noturno`) para **subtração de celulares (furto e roubo)** na capital paulista com microdados oficiais do **Portal da Transparência SSP-SP**, enriquecidos com **clima & luminosidade solar (Open-Meteo)**, **sinais urbanos geolocalizados (SP156)** e **lags espaciotemporais** — **sem variáveis socioeconômicas/IDH** para evitar vieses territoriais estigmatizantes.
2. **📊 Estudo Histórico & Simulador (2018–2024):** Baseline em série sintética mensal por delegacia calibrada com tendências públicas da **Agência SP / SSP-SP**.

---

## ⚖️ Design Ético e Anti-Viés (Foco em Prevenção Cidadã)

Ao contrário de abordagens tradicionais de policiamento preditivo (*PredPol*) que podem amplificar vieses de abordagem ao misturar crimes de iniciativa policial ou proxies de renda, a trilha de dados reais deste projeto adota três salvaguardas:

- **Apenas ocorrências reportadas por vítimas:** Foco exclusivo em *Furto (art. 155)* e *Roubo (art. 157)* de celulares (`447.704` BOs deduplicados de Jan/2024 a Out/2026 em São Paulo Capital).
- **Zero proxies socioeconômicos:** Nenhuma variável de renda, IDH ou vulnerabilidade habitacional entra no modelo real. Nos dados reais, a concentração ocorre justamente em corredores de alto fluxo comercial, noturno e de transporte (Pinheiros, Perdizes, Consolação, Jardins, Sé, Brás, Santo Amaro).
- **Sinais puramente situacionais:** Lags temporais (`<= t-1`), spillover de delegacias vizinhas, exposição a terminais/transporte coletivo, temperatura, chuva, horas de luz solar noturna, feriados e chamados SP156 (PSIU / sinalização / fiação).

---

## 🔬 Resultados em Dados Reais vs. Dados Sintéticos

### 1. Estudo de Ablação — Celulares Subtraídos SP (Treino: 2024–2025 | Teste Real: Jan–Out/2026)

| Nível de Features | Algoritmo | MAE (2026) | WAPE (2026) | R² (2026) | Top-5 Hotspot Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Nível 1:** Baseline (Local + Calendário) | `HGBR Poisson` | 2.57 | 51.83% | 0.2359 | 50.8% |
| **Nível 2:** + Lags Temporais & Vizinhos Espaciais | `HGBR Poisson` | 2.49 | 50.07% | 0.2439 | 52.7% |
| **Nível 3:** + Clima, Luz Solar, SP156 & Feriados 🏆 | `HGBR Poisson` | **2.44** | **49.21%** | 0.2423 | **53.2%** |
| **Nível 3:** + Clima, Luz Solar, SP156 & Feriados | `HGBR Quadrático` | 2.48 | 49.97% | **0.2449** | 53.0% |
| **Nível 3:** + Clima, Luz Solar, SP156 & Feriados | `Random Forest` | 2.49 | 50.03% | 0.2408 | **53.3%** |
| **Nível 3:** + Clima, Luz Solar, SP156 & Feriados | `Ridge Linear` | 2.66 | 53.52% | 0.1650 | 51.5% |

> [!TIP]
> Adicionar lags espaciotemporais, clima, luminosidade noturna, exposição a terminais e sinais SP156 reduziu o erro WAPE de **51,83% → 49,21%** e elevou a precisão diária de identificação dos Top-5 corredores críticos (**50,8% → 53,2%**). Os testes também mostraram honestamente que sinais como *temperatura, chuva, escuridão noturna, feriados e PSIU* agregam valor real, enquanto bandeiras genéricas de eventos estáticos adicionam ruído.

![Benchmark Dados Reais 2024-2026](outputs/06_benchmark_celulares_real.png)

### 2. Baseline Sintético Mensal (Treino: 2018–2022 | Teste: 2023 | Ground Truth Calibrado: 2024)

| Modelo | MAE (2023) | RMSE (2023) | MAPE (2023) | R² (Teste 2023) |
| :--- | :---: | :---: | :---: | :---: |
| **Ridge (Log-Target)** 🏆 | **21.0** | **30.7** | **6.92%** | **0.9796** |
| Gradient Boosting | 23.0 | 32.9 | 7.60% | 0.9765 |
| Random Forest | 25.0 | 36.3 | 8.07% | 0.9715 |

![Avaliação 2024](outputs/05_avaliacao_2024_real.png)

---

## ⚙️ Arquitetura do Pipeline

```mermaid
flowchart LR
    A["SSP-SP Celulares Subtraídos<br/>(2024–Out/2026)"] --> D["etl_celulares_sp.py<br/>Deduplicação + Turnos + Lags"]
    B["Open-Meteo API<br/>Clima & Luz Solar SP"] --> D
    C["Prefeitura SP (SP156)<br/>PSIU, Sinalização, Postes"] --> D
    D --> E["data/celulares_sp_real_painel.csv<br/>(51.400 linhas · 25 DPs × 2 turnos)"]
    E --> F["benchmark_celulares_sp.py<br/>Ablação Temporal (2024-25 → 2026)"]
    F --> G["outputs/06_benchmark_celulares_real.png<br/>+ modelo_celulares_sp.pkl"]
    G --> H["dashboard.py<br/>Streamlit + Alerta Cidadão"]
```

---

## 🖥️ Dashboard Interativo (`dashboard.py`)

O painel conta com **8 páginas**, com destaque para o módulo cidadão em dados reais:

1. **📱 Prevenção: Celulares SP (Real):** Consultor interativo de risco situacional por região, dia da semana, faixa horária e clima, com dicas práticas de prevenção e mapa de corredores de fluxo.
2. **🔬 Benchmark: Dados Reais vs. Sintético:** Estudo de ablação em 2026, importância por permutação dos sinais situacionais e série diária Real vs. Previsto.
3. **📊 Visão Geral / 🗺️ Mapa / 📈 Análise Histórica / 🤖 Desempenho / 🔮 Previsões / 🧪 Simulador Preditivo:** Exploração completa da série histórica e simulação interativa.

---

## 🚀 Como Executar Localmente

```bash
git clone https://github.com/Eduselva/novo_teste.git
cd novo_teste
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# Linux / macOS:        source .venv/bin/activate
pip install -r requirements.txt
```

Para rodar o benchmark com os dados reais já processados em `data/`:

```bash
python benchmark_celulares_sp.py
python modelo_preditivo.py
python avaliar_modelo_2024.py
streamlit run dashboard.py
```

*(Opcional: caso deseje reprocessar os `.xlsx` brutos da SSP-SP e o histórico SP156 em `data/raw/`, execute `python etl_celulares_sp.py`.)*

---

## 📁 Estrutura do Projeto

```text
novo_teste/
├── .streamlit/config.toml               # Tema escuro customizado do Streamlit
├── data/
│   ├── gerar_dados_ssp.py               # Gerador sintético (2018–2023)
│   ├── crimes_ssp_sp.csv                # Base sintética mensal
│   ├── celulares_sp_real_painel.csv     # Painel real 2024–2026 (25 DPs × turno × dia)
│   └── celulares_sp_perfis.csv          # Perfis horários e de local para prevenção cidadã
├── outputs/
│   ├── 01..05_*.png                     # Gráficos do baseline sintético & calibração 2024
│   ├── 06_benchmark_celulares_real.png  # Ablação & série real 2026 (SSP-SP)
│   ├── benchmark_celulares_ablation.csv
│   ├── celulares_2026_avaliacao.csv
│   └── celulares_importancia_situacional.csv
├── etl_celulares_sp.py                  # ETL real (SSP-SP + Open-Meteo + SP156)
├── benchmark_celulares_sp.py            # Benchmark e ablação temporal (2024-25 → 2026)
├── modelo_preditivo.py                  # Pipeline baseline sintético (2018–2024)
├── avaliar_modelo_2024.py               # Avaliação contra tendências SSP-SP 2024
├── dashboard.py                         # Aplicação Streamlit interativa (8 páginas)
├── requirements.txt
├── LICENSE                              # Licença MIT
└── README.md
```

---

## 📄 Licença

Distribuído sob a licença **MIT**. Consulte [LICENSE](LICENSE).

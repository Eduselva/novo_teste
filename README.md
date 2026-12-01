# 🛡️ Modelo Preditivo de Ocorrências Criminais — SSP-SP

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge)](LICENSE)

Pipeline completo de Ciência de Dados e Machine Learning para **análise exploratória, previsão mensal de ocorrências criminais por delegacia na Grande São Paulo** e visualização interativa em **Streamlit + Plotly**, com validação temporal e avaliação contra tendências reais de 2024 divulgadas pela **SSP-SP / Agência SP**.

> [!NOTE]
> Os dados históricos (2018–2023) são **sintéticos**, estruturados a partir de indicadores demográficos e criminais inspirados no portal de transparência da SSP-SP. O *ground truth* de 2024 é calibrado com variações percentuais oficiais publicadas pela Agência SP e SSP-SP.

---

## 📊 Resultados e Benchmark de Modelos

O treinamento utiliza **validação temporal realista** (treino em **2018–2022**, teste fora da amostra em **2023**) e pré-processamento encapsulado em `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`), sem vazamento de subtipos criminais do próprio mês:

| Modelo | MAE (2023) | RMSE (2023) | MAPE (2023) | R² (Teste 2023) | CV R² (5-fold) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ridge (Log-Target)** 🏆 | **21.0** | **30.7** | **6.92%** | **0.9796** | **0.9791** |
| Gradient Boosting | 23.0 | 32.9 | 7.60% | 0.9765 | 0.9761 |
| Random Forest | 25.0 | 36.3 | 8.07% | 0.9715 | 0.9732 |
| Ridge (`alpha=1.0`) | 31.1 | 40.5 | 13.78% | 0.9645 | 0.9651 |
| Regressão Linear | 31.2 | 40.6 | 13.85% | 0.9643 | 0.9652 |

### Aderência ao Ground Truth Calibrado (2024)
- **R² Global (2024):** `0.9568`
- **MAPE Global (2024):** `10.81%`
- **MAE Global (2024):** `28.2 ocorrências/mês por delegacia`
- **Total projetado (20 delegacias):** `73.957 ocorrências`

---

## 🖼️ Visualizações Geradas pelo Pipeline

### Análise Exploratória (2018–2023)
![Análise Exploratória](outputs/01_analise_exploratoria.png)

### Avaliação Temporal dos Modelos (Teste 2023)
![Avaliação do Modelo](outputs/02_avaliacao_modelo.png)

### Projeção 2024 vs. Ground Truth Calibrado (SSP-SP)
![Avaliação 2024](outputs/05_avaliacao_2024_real.png)

---

## ⚙️ Arquitetura do Pipeline

```mermaid
flowchart LR
    A["data/gerar_dados_ssp.py<br/>Dados Sintéticos (2018–2023)"] --> B["data/crimes_ssp_sp.csv"]
    B --> C["modelo_preditivo.py<br/>Split Temporal + ColumnTransformer"]
    C --> D["models/modelo_ocorrencias_sp.pkl<br/>Ridge Log-Target Pipeline"]
    C --> E["outputs/previsoes_2024.csv<br/>+ Gráficos EDA/Avaliação"]
    E --> F["avaliar_modelo_2024.py<br/>Ground Truth SSP-SP 2024"]
    F --> G["outputs/avaliacao_2024_detalhada.csv<br/>+ 05_avaliacao_2024_real.png"]
    D & E & G --> H["dashboard.py<br/>Streamlit + Plotly (6 Páginas)"]
```

---

## 🖥️ Dashboard Interativo (`dashboard.py`)

O aplicativo Streamlit conta com tema escuro customizado (`.streamlit/config.toml`), auto-inicialização de artefatos e **6 módulos interativos**:

1. **📊 Visão Geral:** KPIs consolidados, ranking de delegacias, composição por tipo de crime e evolução anual.
2. **🗺️ Mapa de Ocorrências:** Mapa geoespacial interativo da Grande SP com alternância entre volume absoluto e taxa por 100 mil habitantes.
3. **📈 Análise Histórica:** Sazonalidade mensal, heatmap delegacia × mês, série temporal por natureza criminal e matriz de correlação.
4. **🤖 Desempenho do Modelo:** Benchmark entre os 5 algoritmos, análise de erro percentual/MAPE por delegacia e curva mensal Real vs. Previsto.
5. **🔮 Previsões 2024:** Projeções mensais detalhadas por delegacia e tabela exportável.
6. **🧪 Simulador Preditivo:** Inferência em tempo real com o pipeline treinado para simular cenários futuros (2024–2027) ajustando população, densidade e IDH.

---

## 🚀 Como Executar Localmente

### 1. Clonar o repositório e criar o ambiente virtual

```bash
git clone https://github.com/Eduselva/novo_teste.git
cd novo_teste
python -m venv .venv
```

Ative o ambiente virtual:
- **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`
- **Linux / macOS:** `source .venv/bin/activate`

Instale as dependências:

```bash
pip install -r requirements.txt
```

### 2. Executar o pipeline de treinamento e avaliação

```bash
python data/gerar_dados_ssp.py
python modelo_preditivo.py
python avaliar_modelo_2024.py
```

### 3. Iniciar o dashboard Streamlit

```bash
streamlit run dashboard.py
```

---

## 📁 Estrutura do Projeto

```text
novo_teste/
├── .streamlit/
│   └── config.toml                 # Tema escuro e configuração do servidor Streamlit
├── data/
│   ├── gerar_dados_ssp.py          # Gerador do dataset sintético (2018–2023)
│   └── crimes_ssp_sp.csv           # Base histórica gerada (1.440 registros)
├── outputs/
│   ├── 01_analise_exploratoria.png
│   ├── 02_avaliacao_modelo.png
│   ├── 03_importancia_features.png
│   ├── 04_previsao_2024.png
│   ├── 05_avaliacao_2024_real.png
│   ├── comparacao_modelos.csv
│   ├── previsoes_2024.csv
│   └── avaliacao_2024_detalhada.csv
├── models/                         # Artefatos .pkl gerados localmente (ignorados pelo Git)
├── modelo_preditivo.py             # Treinamento, benchmark e projeção 2024
├── avaliar_modelo_2024.py          # Avaliação contra tendências SSP-SP 2024
├── dashboard.py                    # Aplicação Streamlit interativa (6 páginas)
├── requirements.txt                # Dependências Python
├── LICENSE                         # Licença MIT
└── README.md
```

---

## 📄 Licença

Distribuído sob a licença **MIT**. Consulte o arquivo [LICENSE](LICENSE) para mais informações.

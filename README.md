# Detecção de Fraudes em Cartões de Crédito

Projeto completo em Python para detecção de fraudes em transações reais de cartão de crédito (`creditcard.csv`), cobrindo desde a análise exploratória e preparação sem vazamento de dados (*data leakage*) até a comparação de algoritmos desbalanceados, ajuste de limiar de decisão, busca de hiperparâmetros e explicabilidade com **SHAP**.

> **Notebook com todas as saídas executadas:** [`deteccao_fraude_cartao_credito.ipynb`](deteccao_fraude_cartao_credito.ipynb) — inclui tabelas, matrizes de confusão, curvas ROC e Precisão-Recall e gráficos SHAP já renderizados.

---

## 1. O Problema e Por Que o Desbalanceamento Muda a Avaliação

A base reúne **284.807 transações** e **31 colunas** (`Time`, `V1` a `V28` transformadas por PCA para privacidade, `Amount` e `Class`), sem valores ausentes:

| Classe | Quantidade | Proporção |
|---|---:|---:|
| Normal (`0`) | 284.315 | 99,8273% |
| Fraude (`1`) | 492 | 0,1727% |

Com apenas **0,17%** de fraudes, a **acurácia engana**: no experimento com um `DummyClassifier` que sempre prevê `0` (normal), o modelo atinge **99,83% de acurácia**, mas captura **0% das fraudes** (`Recall = 0,0000`, `PR-AUC = 0,0017`).

Por isso, a avaliação sai da acurácia e foca na classe **Fraude (`1`)**:
- **Recall (Sensibilidade)**: proporção das fraudes reais capturadas pelo modelo (`VP / (VP + FN)`). É a métrica principal quando o custo de deixar uma fraude passar é alto.
- **Precisão (Precision)**: proporção de alertas que eram realmente fraude (`VP / (VP + FP)`). Controla falsos alarmes e bloqueios indevidos de clientes.
- **F1-Score**: média harmônica entre Precisão e Recall.
- **Curva Precisão-Recall (PR-AUC)**: mais informativa que a curva ROC nesse cenário, pois não é diluída pelo volume massivo de verdadeiros negativos.

---

## 2. Preparação dos Dados

1. **Transformação logarítmica de valor**: criação de `Amount_log = np.log1p(Amount)` para reduzir a forte assimetria dos valores e lidar com transações de valor `0`, descartando o `Amount` bruto.
2. **Divisão estratificada (`stratify=y`)**: separação em **80% treino** (227.845 transações, 394 fraudes — `0,1729%`) e **20% teste** (56.962 transações, 98 fraudes — `0,1720%`), preservando a taxa de fraude nos dois conjuntos.
3. **Padronização sem *data leakage***: `StandardScaler` ajustado **apenas no treino** (`fit_transform`) e aplicado ao teste (`transform`), além de encapsulado dentro de `Pipeline` (e `imblearn.pipeline.Pipeline` nos experimentos de reamostragem) para que cada dobra da validação cruzada escale e reamostre apenas os dados de treino.

---

## 3. Comparação Entre os Modelos (Classe Fraude)

Todos os resultados abaixo foram medidos no mesmo conjunto de teste (**56.962 transações / 98 fraudes**), ordenados pelo **Recall**:

| Modelo / Estratégia | Recall (Fraude) | Precisão (Fraude) | F1-Score | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| `GridSearch XGB Pipeline (limiar=0.3)` | **0,9184** | 0,0578 | 0,1088 | 0,7552 | 0,9755 |
| `RegLog + SMOTE` | **0,9184** | 0,0581 | 0,1093 | 0,7215 | 0,9710 |
| `GridSearch RegLog (limiar=0.5)` | **0,9184** | 0,0623 | 0,1167 | 0,7159 | 0,9714 |
| `GridSearch RegLog (limiar=0.3)` | **0,9184** | 0,0268 | 0,0521 | 0,7159 | 0,9714 |
| `XGBoost + Undersampling` | **0,9184** | 0,0350 | 0,0673 | 0,6413 | 0,9745 |
| `RegLog + Undersampling` | **0,9184** | 0,0373 | 0,0717 | 0,6067 | 0,9766 |
| `GridSearch RF Pipeline (limiar=0.3)` | **0,8980** | 0,2217 | 0,3556 | 0,8135 | 0,9734 |
| `GridSearch XGB Pipeline (limiar=0.5)` | **0,8980** | 0,1317 | 0,2298 | 0,7552 | 0,9755 |
| `HistGradientBoosting (balanced)` | **0,8980** | 0,3398 | 0,4930 | 0,7449 | 0,9579 |
| `GridSearch RF Pipeline (limiar=0.5)` | **0,8878** | 0,5088 | 0,6468 | 0,8135 | 0,9734 |
| `XGBoost + SMOTE` | **0,8571** | 0,4828 | 0,6176 | 0,8488 | **0,9820** |
| `XGBoost (scale_pos_weight)` | **0,8265** | 0,8438 | 0,8351 | 0,8655 | 0,9772 |
| `ExtraTrees (balanced)` | **0,8061** | **0,9634** | **0,8778** | **0,8754** | 0,9527 |
| `Random Forest (balanced)` | **0,7857** | 0,9059 | 0,8415 | 0,8630 | 0,9573 |
| `Pipeline RegLog (limiar=0.3)` | **0,6939** | 0,7556 | 0,7234 | 0,7386 | 0,9595 |
| `Regressão Logística (Baseline)` | **0,6531** | 0,8312 | 0,7314 | 0,7386 | 0,9595 |
| `Dummy (Sempre Normal)` | **0,0000** | 0,0000 | 0,0000 | 0,0017 | 0,5000 |

**Leitura prática dos resultados:**
- Técnicas agressivas de reamostragem (`Undersampling`, `SMOTE` na Regressão Logística) e `GridSearchCV` com `scoring='recall'` atingem **0,9184 de Recall** (90 de 98 fraudes capturadas), mas derrubam a precisão para ~3%–6% (muitos falsos alarmes).
- `XGBoost (scale_pos_weight=577.29)` e `ExtraTrees (balanced)` entregam o melhor equilíbrio geral (`F1` de **0,8351** e **0,8778**; `PR-AUC` de **0,8655** e **0,8754**).
- `GridSearch RF Pipeline (limiar=0.5)` e `XGBoost + SMOTE` ficam no meio-termo ideal quando se busca subir o Recall (**0,8878** e **0,8571**) mantendo precisão próxima de **50%**.

---

## 4. Limiar de Decisão Escolhido e o Que o SHAP Mostrou

### Limiar de Decisão (`0.5` vs `0.3`)
- Na `Pipeline` de Regressão Logística, reduzir o limiar de `0.5` para `0.3` elevou o **Recall** de **0,6531** para **0,6939** mantendo **0,7556** de precisão.
- No `GridSearch RF Pipeline`, reduzir o limiar para `0.3` elevou o **Recall** de **0,8878** para **0,8980**, porém com queda de precisão de **0,5088** para **0,2217** (mais que dobrando os falsos positivos para ganhar 1 fraude extra no teste).
- **Escolha recomendada:**
  - Para **operação com equipe enxuta de revisão** (equilíbrio entre captura e falsos alarmes): **`XGBoost (scale_pos_weight)` com limiar `0.5`** (`Recall = 0,8265`, `Precisão = 0,8438`) ou **`GridSearch RF Pipeline` com limiar `0.5`** (`Recall = 0,8878`, `Precisão = 0,5088`).
  - Para **triagem automática onde perder fraude custa muito mais que enviar um alerta de verificação ao cliente**: **`limiar = 0.3`** no `GridSearch RF Pipeline` (`Recall = 0,8980`, `Precisão = 0,2217`) ou no `GridSearch XGB Pipeline` (`Recall = 0,9184`, `Precisão = 0,0578`).

### Explicabilidade com SHAP (`TreeExplainer` no XGBoost)
Aplicado sobre **1.098 transações do conjunto de teste** (todas as 98 fraudes + 1.000 transações normais):
- **Variáveis mais influentes globalmente** (`mean(|SHAP|)`):
  1. `V14` (`2,3833`)
  2. `V4` (`1,6278`)
  3. `V12` (`0,8541`)
  4. `V10` (`0,7201`)
  5. `Time` (`0,4129`)
  6. `V8` (`0,4107`)
  7. `V11` (`0,3978`)
  8. `V3` (`0,3600`)
  9. `V16` (`0,3504`)
  10. `V7` (`0,3496`)
- **Explicação local (*waterfall plot*)**: na fraude real detectada com probabilidade `1,0000`, os principais fatores que empurraram a decisão para fraude foram **`V14` (+5,2542)**, **`V4` (+1,7294)**, **`V10` (+1,5524)**, **`V16` (+0,9020)** e **`V17` (+0,8798)**, permitindo auditar cada bloqueio individualmente.

---

## 5. O Que Mudou em Relação ao Que a Expert Fez

Além do fluxo base da Expert (Explore $\rightarrow$ Prepare $\rightarrow$ Treine $\rightarrow$ Avalie $\rightarrow$ Ajuste $\rightarrow$ Explique), foram implementadas todas as evoluções propostas:

1. **Carregamento híbrido (local + Colab)**: detecção automática de `creditcard.csv` local com opção de `COLAB_URL` no `pd.read_csv` e checagem automática de pacotes (`xgboost`, `imbalanced-learn`, `shap`).
2. **Undersampling vs Oversampling (SMOTE)**: comparação direta entre `RandomUnderSampler` e `SMOTE` dentro de `imblearn.pipeline.Pipeline` (sem vazamento entre folds), mostrando que o `XGBoost + SMOTE` preserva **0,4828** de precisão com **0,8571** de recall, enquanto o `Undersampling` maximiza o recall (**0,9184**) ao custo de baixa precisão (**0,0350**).
3. **Random Forest e XGBoost em `Pipeline` com `GridSearchCV` ampliado**: busca de hiperparâmetros focada em `scoring='recall'` (`max_depth`, `min_samples_leaf`, `class_weight`, `learning_rate`, `scale_pos_weight`) combinada com ajuste de limiar (`0.5` vs `0.3`).
4. **Engenharia de atributos temporais causais**: criação de `hour_of_day`, `time_diff`, `amount_roll_mean_10` e `amount_ratio_roll10` após ordenação por `Time`, avaliadas em *split* temporal cronológico 80/20 (elevando o Recall do XGBoost de **0,7467** para **0,7600**).
5. **Ampliação de algoritmos e ranking final**: inclusão de `HistGradientBoostingClassifier` e `ExtraTreesClassifier` no benchmark consolidado ordenado pelo **Recall**.

---

## Como Executar

1. Instale as dependências:
   ```bash
   pip install -r requirements.txt
   ```
2. Coloque o arquivo `creditcard.csv` na mesma pasta do notebook (ou informe uma URL em `COLAB_URL` na primeira célula de dados no Google Colab).
3. Abra e execute [`deteccao_fraude_cartao_credito.ipynb`](deteccao_fraude_cartao_credito.ipynb).

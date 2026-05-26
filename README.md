# ProjetoAnaliseComida

Aplicação de classificação de imagens de alimentos usando machine learning. O modelo foi treinado com o **Teachable Machine** do Google e reconhece quatro categorias de comida: **Sushi**, **Pizza**, **Hamburguer** e **Sorvete**.

---

## Visão Geral

O projeto tem duas partes principais:

1. **Interface web** — captura imagens via webcam ou upload e classifica em tempo real no navegador usando TensorFlow.js
2. **Framework de avaliação** — scripts em Python e Node.js que calculam métricas de desempenho do modelo (acurácia, precisão, recall, F1-score e matriz de confusão)

O projeto está na **Etapa 4** de um pipeline de ML: avaliação do modelo com divisão de dados 80/20 (Princípio de Pareto).

---

## Estrutura de Arquivos

```
ProjetoAnaliseComida/
├── index.html                  # Interface web principal
├── script.js                   # Lógica de classificação no navegador
├── styles.css                  # Estilos (CSS3 com gradientes)
├── evaluation.py               # Script de avaliação em Python (recomendado)
├── evaluation.js               # Script de avaliação em Node.js
├── evaluation-report.html      # Relatório visual interativo
├── evaluation_report.json      # Resultados estruturados em JSON
├── EVALUATION-GUIDE.md         # Guia completo de avaliação
├── STAGE-4-SUMMARY.md          # Resumo da etapa 4
├── package.json
│
├── tm-my-image-model/          # Modelo pré-treinado (Teachable Machine)
│   ├── model.json              # Arquitetura do modelo
│   ├── metadata.json           # Metadados (224x224px, 4 classes)
│   └── weights.bin             # Pesos do modelo
│
└── evaluation_plots/           # Gráficos gerados automaticamente
    ├── accuracy.png            # Pizza chart de acurácia
    ├── confusion_matrix.png    # Heatmap da matriz de confusão
    └── metrics_per_class.png   # Barras de precisão/recall/F1 por classe
```

---

## Tecnologias

| Camada | Tecnologia |
|---|---|
| Interface web | HTML5, CSS3, JavaScript (ES6+) |
| ML no navegador | TensorFlow.js, Teachable Machine |
| Avaliação (recomendado) | Python 3, scikit-learn, matplotlib, seaborn, numpy |
| Avaliação (alternativo) | Node.js, @tensorflow/tfjs |

---

## Pré-requisitos

- **Navegador moderno** com suporte a WebGL (Chrome, Firefox, Edge, Safari)
- **Webcam** (opcional, para classificação em tempo real)
- **Node.js** (para rodar `evaluation.js`)
- **Python 3.8+** com as bibliotecas abaixo (para rodar `evaluation.py`):

```bash
pip install scikit-learn matplotlib seaborn numpy
```

---

## Instalação

```bash
# Clone ou baixe o repositório e entre na pasta
cd ProjetoAnaliseComida

# Instale as dependências JavaScript
npm install
```

---

## Como Usar

### Interface Web (classificação de imagens)

Abra `index.html` diretamente no navegador, ou sirva os arquivos com um servidor local:

```bash
python -m http.server 8000
# Acesse http://localhost:8000
```

A interface oferece três modos:
- **Webcam ao vivo** — classificação automática a cada 500ms
- **Capturar foto** — tira uma foto da webcam e classifica
- **Upload de arquivo** — escolhe uma imagem do disco

Resultados com confiança abaixo de 50% são ignorados automaticamente.

---

### Avaliação do Modelo (Python — recomendado)

```bash
python evaluation.py
```

Gera:
- Métricas detalhadas no console
- Três gráficos PNG em `evaluation_plots/`
- Arquivo `evaluation_report.json` com todos os resultados

---

### Avaliação do Modelo (Node.js)

```bash
node evaluation.js
```

Exibe as métricas no console. Requer `@tensorflow/tfjs-node` para carregar o modelo diretamente (opcional).

---

### Relatório Interativo

Abra `evaluation-report.html` no navegador para ver um dashboard visual com:
- Acurácia geral
- Métricas por classe
- Matriz de confusão
- Glossário de termos de ML
- Botão de exportar para PDF

---

## Desempenho do Modelo

Divisão dos dados: **80% treino (80 amostras) / 20% teste (20 amostras)**

**Acurácia geral: 85%**

| Classe | Precisão | Recall | F1-Score |
|---|---|---|---|
| Sushi | 88,89% | 85,71% | 0,8727 |
| Pizza | 80,00% | 86,96% | 0,8333 |
| Hamburguer | 88,00% | 91,67% | 0,8980 |
| Sorvete | 82,61% | 76,00% | 0,7917 |

---

## Especificações do Modelo

- **Formato**: TensorFlow.js v1.7.4
- **Entrada**: imagens 224×224 pixels
- **Classes**: 4 (Sushi, Pizza, Hamburguer, Sorvete)
- **Treinado com**: Teachable Machine v2.4.12

---

## Adaptando para um Dataset Real

Os scripts de avaliação esperam imagens organizadas assim:

```
dataset/
├── train/
│   ├── sushui/
│   ├── pizza/
│   ├── hamburguer/
│   └── sorvete/
└── test/
    └── (mesma estrutura)
```

Substitua os dados simulados em `evaluation.py` pelo carregamento real das imagens para obter métricas precisas no seu conjunto de dados.

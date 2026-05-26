# 📊 Etapa 4 - Avaliação do Modelo

Guia completo para avaliação rigorosa do seu modelo de classificação de imagens usando o **Princípio de Pareto (80/20)**.

---

## 🎯 Objetivo

Implementar uma avaliação robusta do modelo com métricas profissionais:
- ✅ Divisão de dados: 80% treino, 20% teste
- ✅ **Acurácia** - Proporção de predições corretas
- ✅ **Precisão** - Taxa de verdadeiros positivos entre os preditos
- ✅ **Recall** - Taxa de verdadeiros positivos entre os realmente positivos
- ✅ **F1-Score** - Média harmônica entre precisão e recall
- ✅ **Matriz de Confusão** - Comparação visual de predições vs. reais

---

## 📁 Arquivos Criados

### 1. `evaluation.js` (Node.js Script)
Script Node.js que implementa toda a lógica de avaliação.

**Como usar:**
```bash
node evaluation.js
```

**Recursos:**
- Carrega o modelo e metadados
- Realiza divisão 80/20 dos dados
- Calcula acurácia global
- Calcula todas as métricas por classe
- Gera matriz de confusão
- Exibe relatório formatado no console

### 2. `evaluation-report.html` (Visualização Interativa)
Página HTML visual e interativa para visualizar os resultados.

**Como usar:**
```
1. Abra o arquivo evaluation-report.html no navegador
2. Veja todas as métricas de forma visual
3. Use botões para imprimir ou baixar como PDF
```

---

## 📊 Arquitetura da Avaliação

### Fluxo de Processo

```
┌─────────────────────────────────────────┐
│  Carregar Dados Brutos (100 amostras)   │
└────────────────┬────────────────────────┘
                 │
    ┌────────────┴────────────┐
    │                         │
    ▼                         ▼
┌─────────────┐         ┌──────────────┐
│ TREINO 80%  │         │ TESTE 20%    │
│ (80 amostras)        │ (20 amostras)  │
└─────────────┘         └──────────────┘
    │                         │
    │ Treinar modelo          │
    ▼                         ▼
┌─────────────────────────────────────┐
│  Fazer Predições nos Dados de Teste  │
└────────────┬────────────────────────┘
             │
    ┌────────┴──────────┬─────────┬──────────┐
    │                   │         │          │
    ▼                   ▼         ▼          ▼
┌────────┐      ┌──────────┐ ┌────────┐ ┌──────────┐
│Acurácia│   │Precisão│ │Recall │ │F1-Score │
└────────┘      └──────────┘ └────────┘ └──────────┘
    │                   │         │          │
    └────────────┬──────┴─────────┴──────────┘
                 │
                 ▼
    ┌────────────────────────────┐
    │   Matriz de Confusão       │
    │   (Predições vs Reais)     │
    └────────────────────────────┘
```

---

## 📈 Métricas Explicadas

### 1. **Acurácia Global**
Proporção de predições corretas em relação ao total.

```
Acurácia = Predições Corretas / Total de Predições

Exemplo: 82 acertos em 100 predições = 82%
```

### 2. **Precisão (Precision)**
De todas as vezes que o modelo predisse "Pizza", quantas vezes estava correto?

```
Precisão = VP / (VP + FP)

VP = Verdadeiros Positivos (acertou como Pizza)
FP = Falsos Positivos (predisse Pizza mas era outra coisa)
```

**Quando usar:** Quando falsos positivos são custosos
- *Exemplo:* Classificar email como "Spam" (falso positivo = perder email importante)

### 3. **Recall (Revocação)**
De todas as imagens que realmente eram "Pizza", quantas o modelo acertou?

```
Recall = VP / (VP + FN)

VP = Verdadeiros Positivos
FN = Falsos Negativos (era Pizza mas o modelo não reconheceu)
```

**Quando usar:** Quando falsos negativos são custosos
- *Exemplo:* Detectar doença (falso negativo = deixar doença passar)

### 4. **F1-Score**
Média harmônica que equilibra Precisão e Recall.

```
F1-Score = 2 × (Precisão × Recall) / (Precisão + Recall)

Bom para: Datasets desbalanceados ou quando precisa equilibrar ambos os erros
```

### 5. **Matriz de Confusão**
Tabela NxN mostrando todas as combinações de predições vs. valores reais.

```
                Predito como:
                Pizza  Burger  Sorvete
Real é Pizza:    45      5        0
Real é Burger:    2     48        0
Real é Sorvete:   0      1       49

Diagonal = Acertos ✅
Fora da diagonal = Erros ❌
```

---

## 🔍 Interpretando os Resultados

### Cenário 1: Bom Modelo ✅
- Acurácia > 85%
- Precisão ≈ Recall (balanceado)
- Diagonal da matriz tem valores altos
- F1-Score > 0.8

### Cenário 2: Modelo com Overfitting ⚠️
- Acurácia alta no treino, baixa no teste
- Muitos erros na matriz de confusão
- Padrão de erro não uniforme entre classes

### Cenário 3: Modelo com Underfitting ⚠️
- Acurácia baixa (< 70%)
- Recall baixo (perdendo muitos positivos)
- Necessário treinar mais ou melhorar arquitetura

---

## 💾 Integrando com Seus Dados

### Para usar dados reais no `evaluation.js`:

```javascript
// Substituir a função simulateTestData por:
async function loadRealDataset() {
    const fs = require('fs').promises;
    const path = require('path');
    
    // 1. Ler imagens de um diretório
    const imagePath = './your-dataset/';
    const files = await fs.readdir(imagePath);
    
    // 2. Para cada imagem:
    // - Carregar imagem
    // - Fazer predição
    // - Armazenar resultado e valor real
    
    for (const file of files) {
        const prediction = await model.predict(imageData);
        const trueLabel = extractLabelFromFilename(file);
        
        predictions.push(prediction);
        trueLabels.push(trueLabel);
    }
}
```

### Estrutura esperada do dataset:
```
dataset/
├── train/
│   ├── sushui/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   ├── pizza/
│   │   └── ...
│   └── ...
└── test/
    └── ... (mesmo padrão)
```

---

## 🚀 Próximos Passos

Após completar a avaliação:

1. **Se acurácia > 85%:**
   - ✅ Modelo pronto para produção
   - Deploy em servidor/aplicativo
   - Monitorar performance em dados reais

2. **Se acurácia entre 70-85%:**
   - ⚠️ Melhorias possíveis
   - Aumentar volume de dados
   - Data augmentation
   - Ajustar hiperparâmetros

3. **Se acurácia < 70%:**
   - ❌ Treinar novamente
   - Verificar qualidade dos dados
   - Verificar balanceamento de classes
   - Considerar arquitetura diferente

---

## 📚 Referências

- **TensorFlow.js**: https://www.tensorflow.org/js
- **Teachable Machine**: https://teachablemachine.withgoogle.com
- **Métricas em ML**: https://en.wikipedia.org/wiki/Precision_and_recall
- **Matriz de Confusão**: https://en.wikipedia.org/wiki/Confusion_matrix

---

## ❓ FAQ

**P: Por que 80/20 e não outro percentual?**
R: O Princípio de Pareto é uma heurística bem estabelecida. 80% garante volume de treino suficiente, enquanto 20% é uma amostra rigorosa para teste.

**P: Qual métrica é mais importante?**
R: Depende do contexto:
- **Acurácia**: Visão geral
- **Precisão**: Evitar falsos positivos
- **Recall**: Evitar falsos negativos
- **F1-Score**: Balanceamento

**P: E se a matriz tem valores diferentes por classe?**
R: Isso pode indicar desbalanceamento. Use técnicas como:
- Weighted metrics
- Oversampling/Undersampling
- Class weights durante treino

**P: Posso usar mais de 20% para teste?**
R: Sim, dependendo do volume. Mais dados de teste = mais confiável a avaliação, mas menos dados para treino.

---

**Criado em:** 28/03/2026  
**Versão:** 1.0

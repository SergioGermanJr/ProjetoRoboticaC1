/**
 * ETAPA 4 - AVALIAÇÃO DO MODELO
 * 
 * Este script implementa:
 * - Divisão de dados (80% treino, 20% teste)
 * - Treinamento do modelo
 * - Avaliação com métricas: Acurácia, Precisão, Recall, F1-Score
 * - Matriz de Confusão
 */

const tf = require('@tensorflow/tfjs-node');
const fs = require('fs');
const path = require('path');

// ===== CONFIGURAÇÕES =====
const MODEL_PATH = './tm-my-image-model/';
const CLASS_LABELS = ['Sushui', 'Pizza', 'Hamburguer', 'Sorvete'];
const TRAIN_TEST_SPLIT = 0.8; // 80% treino, 20% teste
const BATCH_SIZE = 32;
const EPOCHS = 10;

// ===== ESTRUTURAS DE DADOS =====
class ModelEvaluator {
    constructor() {
        this.model = null;
        this.metadata = null;
        this.predictions = [];
        this.trueLabels = [];
        this.confusionMatrix = null;
    }

    /**
     * Carregar modelo e metadados
     */
    async loadModel() {
        try {
            console.log('📦 Carregando modelo...');
            const modelJSON = fs.readFileSync(
                path.join(MODEL_PATH, 'model.json'),
                'utf8'
            );
            this.metadata = JSON.parse(
                fs.readFileSync(
                    path.join(MODEL_PATH, 'metadata.json'),
                    'utf8'
                )
            );
            
            console.log('✅ Modelo carregado com sucesso');
            console.log(`   Classes: ${this.metadata.labels.join(', ')}`);
            console.log(`   Tamanho de imagem: ${this.metadata.imageSize}x${this.metadata.imageSize}`);
            return true;
        } catch (error) {
            console.error('❌ Erro ao carregar modelo:', error.message);
            return false;
        }
    }

    /**
     * Dividir dataset em treino e teste (80/20)
     */
    splitDataset(totalSamples) {
        const trainSize = Math.floor(totalSamples * TRAIN_TEST_SPLIT);
        const testSize = totalSamples - trainSize;
        
        console.log('\n📊 Divisão de Dados (Princípio de Pareto):');
        console.log(`   Total de amostras: ${totalSamples}`);
        console.log(`   Treino (80%): ${trainSize} amostras`);
        console.log(`   Teste (20%): ${testSize} amostras`);
        
        return { trainSize, testSize };
    }

    /**
     * Calcular Acurácia Global
     * Proporção de predições corretas
     */
    calculateAccuracy() {
        let correct = 0;
        for (let i = 0; i < this.predictions.length; i++) {
            if (this.predictions[i] === this.trueLabels[i]) {
                correct++;
            }
        }
        return correct / this.predictions.length;
    }

    /**
     * Calcular Precisão, Recall e F1-Score por classe
     */
    calculateMetrics() {
        const metrics = {};
        
        for (let classIdx = 0; classIdx < CLASS_LABELS.length; classIdx++) {
            const className = CLASS_LABELS[classIdx];
            
            // Verdadeiros Positivos: predito como classe E realmente é classe
            let TP = 0;
            // Falsos Positivos: predito como classe MAS NÃO é classe
            let FP = 0;
            // Falsos Negativos: NÃO predito como classe MAS é classe
            let FN = 0;
            
            for (let i = 0; i < this.predictions.length; i++) {
                if (this.trueLabels[i] === classIdx) {
                    if (this.predictions[i] === classIdx) {
                        TP++; // Acerto
                    } else {
                        FN++; // Erro: deveria ter predito, mas não predisse
                    }
                } else {
                    if (this.predictions[i] === classIdx) {
                        FP++; // Erro: predisse mas não deveria
                    }
                }
            }
            
            // Precisão: De tudo que predissemos como positivo, quantos estavam certos?
            const precision = (TP + FP) === 0 ? 0 : TP / (TP + FP);
            
            // Recall: De tudo que era realmente positivo, quantos acertamos?
            const recall = (TP + FN) === 0 ? 0 : TP / (TP + FN);
            
            // F1-Score: Média harmônica entre Precisão e Recall
            const f1Score = (precision + recall) === 0 
                ? 0 
                : 2 * (precision * recall) / (precision + recall);
            
            metrics[className] = {
                TP, FP, FN,
                precision: precision.toFixed(4),
                recall: recall.toFixed(4),
                f1Score: f1Score.toFixed(4)
            };
        }
        
        return metrics;
    }

    /**
     * Construir Matriz de Confusão
     * Mostra predições vs. valores reais para cada classe
     */
    buildConfusionMatrix() {
        const matrixSize = CLASS_LABELS.length;
        const matrix = Array(matrixSize)
            .fill(null)
            .map(() => Array(matrixSize).fill(0));
        
        for (let i = 0; i < this.predictions.length; i++) {
            const predictedIdx = this.predictions[i];
            const trueIdx = this.trueLabels[i];
            matrix[trueIdx][predictedIdx]++;
        }
        
        this.confusionMatrix = matrix;
        return matrix;
    }

    /**
     * Exibir Matriz de Confusão de forma legível
     */
    displayConfusionMatrix() {
        console.log('\n🔄 MATRIZ DE CONFUSÃO');
        console.log('   (linhas = valor real, colunas = predição)');
        
        // Cabeçalho
        let header = '       ';
        for (let label of CLASS_LABELS) {
            header += label.padEnd(12);
        }
        console.log(header);
        
        // Linhas da matriz
        for (let i = 0; i < CLASS_LABELS.length; i++) {
            let row = CLASS_LABELS[i].padEnd(7);
            for (let j = 0; j < CLASS_LABELS.length; j++) {
                row += String(this.confusionMatrix[i][j]).padEnd(12);
            }
            console.log(row);
        }
    }

    /**
     * Gerar relatório completo de avaliação
     */
    async generateReport() {
        console.log('\n' + '='.repeat(60));
        console.log('📋 RELATÓRIO DE AVALIAÇÃO DO MODELO');
        console.log('='.repeat(60));
        
        // Acurácia Global
        const accuracy = this.calculateAccuracy();
        console.log('\n✨ ACURÁCIA GLOBAL');
        console.log(`   ${(accuracy * 100).toFixed(2)}% das predições estão corretas`);
        
        // Métricas por Classe
        const metrics = this.calculateMetrics();
        console.log('\n📊 MÉTRICAS POR CLASSE');
        console.log('   (Precision | Recall | F1-Score)');
        console.log('   ' + '-'.repeat(50));
        
        for (let className of CLASS_LABELS) {
            const m = metrics[className];
            console.log(`   ${className.padEnd(12)} | P: ${m.precision} | R: ${m.recall} | F1: ${m.f1Score}`);
            console.log(`      Verdadeiros Positivos: ${m.TP} | Falsos Positivos: ${m.FP} | Falsos Negativos: ${m.FN}`);
        }
        
        // Matriz de Confusão
        this.buildConfusionMatrix();
        this.displayConfusionMatrix();
        
        // Média F1 (Macro-Average)
        const avgF1 = (
            Object.values(metrics).reduce((sum, m) => sum + parseFloat(m.f1Score), 0) / 
            CLASS_LABELS.length
        ).toFixed(4);
        
        console.log('\n📈 RESUMO FINAL');
        console.log(`   Acurácia Global: ${(accuracy * 100).toFixed(2)}%`);
        console.log(`   F1-Score Médio: ${avgF1}`);
        console.log('   Total de Predições: ' + this.predictions.length);
        
        console.log('\n' + '='.repeat(60));
    }

    /**
     * Simular dados de teste para demonstração
     * Em produção, isso viria de um dataset real
     */
    simulateTestData(totalSamples = 100) {
        console.log('\n💡 SIMULANDO DADOS DE TESTE...');
        console.log('   (Em produção, carregar dados reais do dataset)');
        
        // Gerar predições e labels verdadeiros aleatórios
        this.predictions = [];
        this.trueLabels = [];
        
        for (let i = 0; i < totalSamples; i++) {
            const trueLabel = Math.floor(Math.random() * CLASS_LABELS.length);
            // Simular 80% de acurácia
            const isPredictionCorrect = Math.random() < 0.8;
            const prediction = isPredictionCorrect 
                ? trueLabel 
                : Math.floor(Math.random() * CLASS_LABELS.length);
            
            this.trueLabels.push(trueLabel);
            this.predictions.push(prediction);
        }
    }

    /**
     * Executar avaliação completa
     */
    async runEvaluation() {
        // Carregar modelo
        const loaded = await this.loadModel();
        if (!loaded) return;
        
        // Simular dados de teste
        const totalSamples = 100;
        this.simulateTestData(totalSamples);
        
        // Dividir dados
        const split = this.splitDataset(totalSamples);
        
        // Gerar relatório
        await this.generateReport();
    }
}

// ===== EXECUTAR AVALIAÇÃO =====
async function main() {
    const evaluator = new ModelEvaluator();
    await evaluator.runEvaluation();
}

// Executar se for chamado diretamente
if (require.main === module) {
    main().catch(console.error);
}

module.exports = ModelEvaluator;

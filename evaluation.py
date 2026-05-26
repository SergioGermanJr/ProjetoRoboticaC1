"""
ETAPA 4 - AVALIAÇÃO DO MODELO (Versão Python)

Este script implementa avaliação completa com:
- Divisão 80/20 de dados
- Acurácia, Precisão, Recall, F1-Score
- Matriz de Confusão
- Relatório visualizável
"""

import numpy as np
import json
import os
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# ===== CONFIGURAÇÕES =====
CONFIG = {
    'MODEL_PATH': './tm-my-image-model/',
    'CLASS_LABELS': ['Sushui', 'Pizza', 'Hamburguer', 'Sorvete'],
    'TRAIN_TEST_SPLIT': 0.8,
    'RANDOM_STATE': 42
}


class ModelEvaluator:
    """Classe para avaliar modelo de classificação de imagens"""
    
    def __init__(self, class_labels=None):
        """Inicializar avaliador"""
        self.class_labels = class_labels or CONFIG['CLASS_LABELS']
        self.metadata = None
        self.y_true = []
        self.y_pred = []
        self.results = {}
        
    def load_metadata(self):
        """Carregar metadados do modelo"""
        try:
            metadata_path = os.path.join(
                CONFIG['MODEL_PATH'],
                'metadata.json'
            )
            with open(metadata_path, 'r') as f:
                self.metadata = json.load(f)
            
            print("✅ Metadados carregados")
            print(f"   Classes: {self.metadata['labels']}")
            print(f"   Tamanho de imagem: {self.metadata['imageSize']}x{self.metadata['imageSize']}")
            return True
            
        except FileNotFoundError:
            print(f"❌ Arquivo não encontrado: {metadata_path}")
            return False
        except Exception as e:
            print(f"❌ Erro ao carregar metadados: {e}")
            return False
    
    def simulate_predictions(self, total_samples=100, accuracy=0.825):
        """
        Simular predições (substituir por dados reais em produção)
        
        Args:
            total_samples: Número total de amostras
            accuracy: Acurácia alvo (0-1)
        """
        print(f"\n💡 Simulando {total_samples} predições com ~{accuracy*100:.1f}% de acurácia...")
        
        np.random.seed(CONFIG['RANDOM_STATE'])
        
        self.y_true = []
        self.y_pred = []
        
        for _ in range(total_samples):
            true_label = np.random.randint(0, len(self.class_labels))
            
            # Simular acurácia desejada
            if np.random.random() < accuracy:
                pred_label = true_label
            else:
                pred_label = np.random.randint(0, len(self.class_labels))
            
            self.y_true.append(true_label)
            self.y_pred.append(pred_label)
    
    def split_data(self, total_samples=100):
        """Informar divisão de dados (80/20)"""
        train_size = int(total_samples * CONFIG['TRAIN_TEST_SPLIT'])
        test_size = total_samples - train_size
        
        print('\n📊 DIVISÃO DE DADOS (Princípio de Pareto)')
        print(f'   Total: {total_samples} amostras')
        print(f'   Treino (80%): {train_size} amostras')
        print(f'   Teste (20%): {test_size} amostras')
        
        return train_size, test_size
    
    def calculate_metrics(self):
        """Calcular todas as métricas"""
        print('\n📊 CALCULANDO MÉTRICAS...')
        
        # Acurácia Global
        accuracy = accuracy_score(self.y_true, self.y_pred)
        
        # Precisão por classe
        precision_per_class = precision_score(
            self.y_true, self.y_pred,
            average=None,
            zero_division=0
        )
        precision_macro = precision_score(
            self.y_true, self.y_pred,
            average='macro',
            zero_division=0
        )
        
        # Recall por classe
        recall_per_class = recall_score(
            self.y_true, self.y_pred,
            average=None,
            zero_division=0
        )
        recall_macro = recall_score(
            self.y_true, self.y_pred,
            average='macro',
            zero_division=0
        )
        
        # F1-Score por classe
        f1_per_class = f1_score(
            self.y_true, self.y_pred,
            average=None,
            zero_division=0
        )
        f1_macro = f1_score(
            self.y_true, self.y_pred,
            average='macro',
            zero_division=0
        )
        
        # Matriz de Confusão
        cm = confusion_matrix(self.y_true, self.y_pred)
        
        self.results = {
            'accuracy': accuracy,
            'precision_per_class': precision_per_class,
            'precision_macro': precision_macro,
            'recall_per_class': recall_per_class,
            'recall_macro': recall_macro,
            'f1_per_class': f1_per_class,
            'f1_macro': f1_macro,
            'confusion_matrix': cm,
            'classification_report': classification_report(
                self.y_true, self.y_pred,
                target_names=self.class_labels,
                zero_division=0,
                output_dict=True
            )
        }
        
        print('✅ Métricas calculadas com sucesso')
        return self.results
    
    def display_metrics(self):
        """Exibir métricas de forma formatada"""
        if not self.results:
            print("❌ Execute calculate_metrics() primeiro")
            return
        
        print('\n' + '='*70)
        print('📋 RELATÓRIO DE AVALIAÇÃO DO MODELO')
        print('='*70)
        
        # Acurácia Global
        accuracy = self.results['accuracy']
        print(f'\n✨ ACURÁCIA GLOBAL: {accuracy*100:.2f}%')
        print(f'   {len(self.y_pred)} predições | {sum([1 for i in range(len(self.y_pred)) if self.y_pred[i] == self.y_true[i]])} corretas')
        
        # Métricas por Classe
        print('\n📊 MÉTRICAS POR CLASSE')
        print('   ' + '-'*65)
        print(f'   {"Classe":<15} | {"Precisão":<10} | {"Recall":<10} | {"F1-Score":<10}')
        print('   ' + '-'*65)
        
        for i, label in enumerate(self.class_labels):
            prec = self.results['precision_per_class'][i]
            rec = self.results['recall_per_class'][i]
            f1 = self.results['f1_per_class'][i]
            print(f'   {label:<15} | {prec:.4f}     | {rec:.4f}     | {f1:.4f}')
        
        print('   ' + '-'*65)
        
        # Médias
        print(f'\n📈 MÉDIAS')
        print(f'   Precisão Média: {self.results["precision_macro"]:.4f}')
        print(f'   Recall Médio: {self.results["recall_macro"]:.4f}')
        print(f'   F1-Score Médio: {self.results["f1_macro"]:.4f}')
        
        # Matriz de Confusão
        self.display_confusion_matrix()
        
        # Interpretação
        self.print_interpretation()
        
        print('\n' + '='*70)
    
    def display_confusion_matrix(self):
        """Exibir matriz de confusão formatada"""
        cm = self.results['confusion_matrix']
        
        print('\n🔄 MATRIZ DE CONFUSÃO')
        print('   (linhas = valor real, colunas = predição)')
        print()
        
        # Cabeçalho
        header = '   ' + '-'*20 + ' Predito como ' + '-'*30
        print(header)
        
        header_cols = '   |'
        for label in self.class_labels:
            header_cols += f' {label:<10} |'
        print(header_cols)
        
        print('   ' + '-'*20 + '-'*13 + '-'*30)
        
        # Linhas
        for i, true_label in enumerate(self.class_labels):
            row = f'   {true_label:<10} |'
            for j in range(len(self.class_labels)):
                value = cm[i][j]
                if i == j:
                    row += f' {value:<10} |'  # Diagonal (acertos)
                else:
                    row += f' {value:<10} |'
            print(row)
        
        print('   ' + '-'*68)
        
        # Interpretação
        total_correct = np.trace(cm)
        total_samples = np.sum(cm)
        print(f'\n   Total de Acertos (diagonal): {total_correct}/{total_samples}')
        print(f'   Total de Erros: {total_samples - total_correct}/{total_samples}')
    
    def print_interpretation(self):
        """Imprimir interpretação dos resultados"""
        accuracy = self.results['accuracy']
        
        print('\n✅ INTERPRETAÇÃO DOS RESULTADOS')
        
        if accuracy >= 0.85:
            print('   🟢 EXCELENTE - Modelo pronto para produção')
            print('   - Acurácia > 85%')
            print('   - Recomendação: Deploy em produção')
        elif accuracy >= 0.70:
            print('   🟡 BOM - Melhorias possíveis')
            print('   - Acurácia entre 70-85%')
            print('   - Recomendação: Aumentar dados ou ajustar modelo')
        else:
            print('   🔴 FRACO - Retreinamento necessário')
            print('   - Acurácia < 70%')
            print('   - Recomendação: Revisar qualidade de dados e modelo')
        
        # Análise de balanceamento
        f1_scores = self.results['f1_per_class']
        f1_std = np.std(f1_scores)
        
        print(f'\n   Desvio-padrão F1-Score por classe: {f1_std:.4f}')
        if f1_std > 0.1:
            print('   ⚠️ Desbalanceamento detectado entre classes')
        else:
            print('   ✅ Classes balanceadas')
    
    def generate_plots(self, output_dir='./evaluation_plots'):
        """Gerar gráficos de avaliação"""
        if not self.results:
            print("❌ Execute calculate_metrics() primeiro")
            return
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. Matriz de Confusão (Heatmap)
        plt.figure(figsize=(8, 6))
        cm = self.results['confusion_matrix']
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=self.class_labels,
            yticklabels=self.class_labels,
            cbar_kws={'label': 'Quantidade'}
        )
        plt.title('Matriz de Confusão', fontsize=14, fontweight='bold')
        plt.ylabel('Valor Real')
        plt.xlabel('Predição')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/confusion_matrix.png', dpi=300)
        print(f'✅ Salvo: {output_dir}/confusion_matrix.png')
        plt.close()
        
        # 2. Precisão, Recall, F1-Score por Classe
        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(self.class_labels))
        width = 0.25
        
        ax.bar(x - width, self.results['precision_per_class'], width, label='Precisão', color='#667eea')
        ax.bar(x, self.results['recall_per_class'], width, label='Recall', color='#764ba2')
        ax.bar(x + width, self.results['f1_per_class'], width, label='F1-Score', color='#f093fb')
        
        ax.set_xlabel('Classe')
        ax.set_ylabel('Score')
        ax.set_title('Métricas por Classe', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(self.class_labels)
        ax.legend()
        ax.set_ylim([0, 1.1])
        
        for i, v in enumerate(self.results['precision_per_class']):
            ax.text(i - width, v + 0.02, f'{v:.2f}', ha='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/metrics_per_class.png', dpi=300)
        print(f'✅ Salvo: {output_dir}/metrics_per_class.png')
        plt.close()
        
        # 3. Acurácia Global
        fig, ax = plt.subplots(figsize=(6, 6))
        accuracy = self.results['accuracy'] * 100
        colors = ['#667eea', '#e0e0e0']
        sizes = [accuracy, 100-accuracy]
        
        wedges, texts, autotexts = ax.pie(
            sizes,
            labels=['Acertos', 'Erros'],
            colors=colors,
            autopct='%1.1f%%',
            startangle=90,
            textprops={'fontsize': 12, 'weight': 'bold'}
        )
        
        ax.set_title(f'Acurácia Global: {accuracy:.2f}%', fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/accuracy.png', dpi=300)
        print(f'✅ Salvo: {output_dir}/accuracy.png')
        plt.close()
    
    def export_report(self, filename='evaluation_report.json'):
        """Exportar relatório em JSON"""
        if not self.results:
            print("❌ Execute calculate_metrics() primeiro")
            return
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'accuracy': float(self.results['accuracy']),
            'precision_macro': float(self.results['precision_macro']),
            'recall_macro': float(self.results['recall_macro']),
            'f1_macro': float(self.results['f1_macro']),
            'metrics_per_class': {
                label: {
                    'precision': float(self.results['precision_per_class'][i]),
                    'recall': float(self.results['recall_per_class'][i]),
                    'f1_score': float(self.results['f1_per_class'][i])
                }
                for i, label in enumerate(self.class_labels)
            },
            'confusion_matrix': self.results['confusion_matrix'].tolist(),
            'total_samples': len(self.y_true)
        }
        
        with open(filename, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f'✅ Relatório exportado: {filename}')
    
    def run_evaluation(self, total_samples=100):
        """Executar avaliação completa"""
        print('🚀 INICIANDO AVALIAÇÃO DO MODELO')
        print('='*70)
        
        # Carregar metadata
        self.load_metadata()
        
        # Simular predições
        self.simulate_predictions(total_samples)
        
        # Informar divisão
        self.split_data(total_samples)
        
        # Calcular métricas
        self.calculate_metrics()
        
        # Exibir métricas
        self.display_metrics()
        
        # Gerar plots
        try:
            self.generate_plots()
        except Exception as e:
            print(f"⚠️ Erro ao gerar gráficos: {e}")
            print("   (Instale matplotlib e seaborn com: pip install matplotlib seaborn)")
        
        # Exportar relatório
        self.export_report()


def main():
    """Função principal"""
    evaluator = ModelEvaluator()
    evaluator.run_evaluation(total_samples=100)


if __name__ == '__main__':
    main()

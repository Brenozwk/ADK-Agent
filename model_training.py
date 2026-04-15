import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report

def carregar_e_limpar(caminho_arquivo, label_geometria):
    print(f"\nCarregando: {caminho_arquivo}...")
    df = pd.read_excel(caminho_arquivo, decimal=',')
    
    # Remove espaços em branco invisíveis do início e do fim dos nomes das colunas
    df.columns = df.columns.str.strip()
    
    # CORREÇÃO: Usando 'Lambda' com L maiúsculo exatamente como está na planilha
    df = df[df['Lambda (nm)'] != 'Lambda (nm)']
    
    # Adiciona a classe da geometria
    df['classe'] = label_geometria
    
    # Remove linhas vazias baseadas na coluna de absorção, caso existam
    df = df.dropna()
    
    return df

# =========================================================
# 1. CARREGANDO AS DUAS PLANILHAS (Pirâmides e Esferas)
# =========================================================
df_piramides = carregar_e_limpar('piramides_unificadas.xlsx', 1) # Pirâmide = 1
df_esferas = carregar_e_limpar('esferas_unificadas.xlsx', 2)     # Esfera = 2
df_cubos = carregar_e_limpar('cubos_unificados.xlsx', 0)         # Cubo = 0

# Unindo tudo em um único banco de dados Pandas
df_completo = pd.concat([df_cubos, df_piramides, df_esferas ], ignore_index=True)

# =========================================================
# 2. PREPARANDO AS FEATURES (Colunas de entrada)
# =========================================================
# CORREÇÃO: 'Lambda' com L maiúsculo aqui também
features = [
    'Lambda (nm)', 
    'Absorption cross section (m^2)', 
    'Scattering cross section (m^2)', 
    'Extinction cross section (m^2)',
    'Scattering backward (m^2)'
]

# Garantindo que o Pandas trate os dados de entrada como números float e as classes como inteiros
X = df_completo[features].astype(float)
y = df_completo['classe'].astype(int)

X = X.dropna()
y = y[X.index] # Sincroniza os índices para garantir que X e y estejam alinhados após a remoção de NaNs

# =========================================================
# 3. SEPARAÇÃO (Treino/Teste) E ESCALONAMENTO
# =========================================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================================================
# 4. TREINANDO OS MODELOS
# =========================================================
print("\nTreinando o modelo Random Forest...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_scaled, y_train)

print("Treinando o modelo SVM (isso pode demorar um pouquinho mais)...")
svm_model = SVC(kernel='rbf', random_state=42)
svm_model.fit(X_train_scaled, y_train)


nomes_classes = ['Cubo', 'Piramide', 'Esfera']

# =========================================================
# 5. AVALIAÇÃO DOS RESULTADOS (A Prova Final)
# =========================================================
y_pred_rf = rf_model.predict(X_test_scaled)
y_pred_svm = svm_model.predict(X_test_scaled)

print("\n" + "="*40)
print("--- RESULTADOS: RANDOM FOREST ---")
print("="*40)
print(classification_report(y_test, y_pred_rf, target_names=nomes_classes))

print("\n" + "="*40)
print("--- RESULTADOS: SVM ---")
print("="*40)
print(classification_report(y_test, y_pred_svm, target_names=nomes_classes))

print("Gerando os gráficos para as 3 classes")

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

print("\nGerando gráficos...")

# =========================================================
# GRÁFICO 1: Matriz de Confusão do Random Forest
# =========================================================
# A Matriz de Confusão mostra exatamente quantos itens ele acertou e onde ele se confundiu
cm = confusion_matrix(y_test, y_pred_rf)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=nomes_classes, 
            yticklabels=nomes_classes)
plt.title('Matriz de Confusão - Random Forest\n(Visão completa)')
plt.ylabel('Classe Real (Verdadeira)')
plt.xlabel('Classe Prevista pelo Modelo')
#plt.show() # Pausa o código e mostra o gráfico 1

# =========================================================
# GRÁFICO 2: Visualizando a Separação dos Dados (Dispersão)
# =========================================================
# Vamos pegar as 2 features mais visuais para plotar: Comprimento de onda e Espalhamento
plt.figure(figsize=(10, 6))

# Criamos um DataFrame temporário só com os dados de teste para facilitar o plot
df_plot = X_test.copy()
# Mapeamos os números (1 e 2) de volta para os nomes para a legenda ficar bonita
df_plot['Geometria Real'] = y_test.map({1: 'Pirâmide', 2: 'Esfera', 0: 'Cubo'})

# Plota os pontos reais
sns.scatterplot(data=df_plot, 
                x='Lambda (nm)', 
                y='Scattering cross section (m^2)', 
                hue='Geometria Real', 
                palette=['#0e590c', '#1f77b4', '#ff7f0e'], # Laranja e Azul
                alpha=0.7)

plt.title('Distribuição Óptica: Comprimento de Onda vs Espalhamento')
plt.grid(True, linestyle='--', alpha=0.5)
#plt.show() # Pausa o código e mostra o gráfico 2

# =========================================================
# 7. INTERFACE GRÁFICA DE TESTES (Tkinter)
# =========================================================
import tkinter as tk
from tkinter import messagebox
import numpy as np

def abrir_interface():
    # Cria a janela principal
    janela = tk.Tk()
    janela.title("Preditor de Geometria - Nanofotônica")
    janela.geometry("450x400")
    janela.configure(padx=20, pady=20)

    tk.Label(janela, text="Insira os dados da simulação (notação científica permitida, ex: 3.1e-13):", wraplength=400).pack(pady=10)

    # Função auxiliar para criar os campos de texto
    def criar_campo(texto):
        tk.Label(janela, text=texto).pack()
        entrada = tk.Entry(janela, width=30)
        entrada.pack(pady=2)
        return entrada

    # Criando os 5 campos de entrada baseados nas features de treinamento
    entrada_lambda = criar_campo("Comprimento de Onda (nm):")
    entrada_abs = criar_campo("Absorção (m^2):")
    entrada_scat = criar_campo("Espalhamento (m^2):")
    entrada_ext = criar_campo("Extinção (m^2):")
    entrada_back = criar_campo("Back Scattering (m^2):")

    # Texto onde o resultado vai aparecer
    resultado_label = tk.Label(janela, text="Resultado da Predição: ---", font=("Arial", 12, "bold"))

    def fazer_previsao():
        try:
            # 1. Pega os valores digitados e converte para números
            val_lambda = float(entrada_lambda.get())
            val_abs = float(entrada_abs.get())
            val_scat = float(entrada_scat.get())
            val_ext = float(entrada_ext.get())
            val_back = float(entrada_back.get())

            # 2. Coloca no formato que o modelo exige (Matriz de 1 linha e 5 colunas)
            entrada_dados = np.array([[val_lambda, val_abs, val_scat, val_ext, val_back]])
            
            # 3. Escalonamento crucial (usando o MESMO scaler do treinamento)
            entrada_scaled = scaler.transform(entrada_dados)

            # 4. Faz a previsão com o Random Forest
            predicao_num = rf_model.predict(entrada_scaled)[0]
            geometria = nomes_classes[predicao_num] # Mapeia 0, 1, 2 para os nomes

            # 5. Atualiza a tela
            resultado_label.config(text=f"Resultado: {geometria}", fg="green")
            
        except ValueError:
            # Caso o usuário digite letras ou deixe vazio
            messagebox.showerror("Erro de Digitação", "Por favor, insira apenas números. Use ponto (.) para decimais ou notação científica (ex: 4.2e-15).")

    # Botão de Ação
    tk.Button(janela, text="Prever Geometria", command=fazer_previsao, bg="#1f77b4", fg="white", font=("Arial", 10, "bold")).pack(pady=20)
    
    resultado_label.pack()

    # Mantém a janela aberta
    janela.mainloop()

print("\nAbrindo Interface Gráfica de Testes...")
abrir_interface()


# ==========================================
# PROJETO: ANÁLISE ESTATÍSTICA DE E-COMMERCE
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs('graficos', exist_ok=True)

# 1. CARREGAR OS DADOS
df = pd.read_csv('ecommerce_estatistica (2).csv')
# LIMPEZA E VERIFICAÇÃO DOS DADOS

print("\nCOLUNAS DA BASE:")
print(df.columns.tolist())

print("\nVALORES AUSENTES:")
print(df.isnull().sum())

print("\nREGISTROS DUPLICADOS:")
print(df.duplicated().sum())
# VERIFICAR COLUNA DE ÍNDICE
print("\nCOLUNA UNNAMED:")
print(df['Unnamed: 0'].head(10))

# VERIFICAR CATEGORIAS DE GÊNERO
print("\nCATEGORIAS DE GÊNERO:")
print(df['Gênero'].value_counts())

# TOTAL DE VALORES AUSENTES
print("\nTOTAL DE VALORES AUSENTES:")
print(df.isnull().sum().sum())
# PADRONIZAÇÃO DA COLUNA GÊNERO

# PADRONIZAÇÃO DA COLUNA GÊNERO

df['Gênero'] = df['Gênero'].str.strip()

df['Gênero'] = df['Gênero'].replace({
    'Sem gênero': 'Unissex',
    'Sem gênero infantil': 'Unissex infantil'
})

df.loc[df['Gênero'].str.contains(
    'gordinha', case=False, na=False
), 'Gênero'] = 'Não identificado'

print("\nGÊNERO APÓS A LIMPEZA:")
print(df['Gênero'].value_counts()) 

# Configuração visual
sns.set_theme(style='whitegrid')

# 2. ANÁLISE INICIAL DOS DADOS
print("DIMENSÕES DA BASE:")
print(df.shape)

print("\nINFORMAÇÕES DOS DADOS:")
print(df.info())

print("\nESTATÍSTICAS:")
print(df.describe())

print("\nMARCAS MAIS FREQUENTES:")
print(df['Marca'].value_counts().head(10))


# ==========================================
# GRÁFICO 1 - HISTOGRAMA
# Distribuição dos preços dos produtos
# ==========================================

plt.figure(figsize=(10, 5))

sns.histplot(data=df, x='Preço', bins=20, kde=True)

plt.title('Distribuição dos Preços dos Produtos')
plt.xlabel('Preço (R$)')
plt.ylabel('Quantidade de Produtos')
plt.savefig('graficos/distribuicao_precos.png', dpi=300)
plt.show()


# ==========================================
# GRÁFICO 2 - DISPERSÃO
# Relação entre preço e nota
# ==========================================

plt.figure(figsize=(10, 5))

sns.scatterplot(
    data=df,
    x='Preço',
    y='Nota'
)

plt.title('Relação entre Preço e Nota dos Produtos')
plt.xlabel('Preço (R$)')
plt.ylabel('Nota')
plt.savefig('graficos/preco_nota.png', dpi=300)
plt.show()


# ==========================================
# GRÁFICO 3 - MAPA DE CALOR
# Correlação entre dados numéricos
# ==========================================

colunas = [
    'Nota',
    'N_Avaliações',
    'Desconto',
    'Preço',
    'Qtd_Vendidos_Cod'
]

correlacao = df[colunas].corr()

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlacao,
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)

plt.title('Mapa de Calor - Correlação dos Dados')
plt.savefig('graficos/mapa_calor.png', dpi=300)
plt.show()


# ==========================================
# GRÁFICO 4 - BARRAS
# Dez marcas com mais produtos
# ==========================================

top_marcas = df['Marca'].value_counts().head(10)

plt.figure(figsize=(12, 6))

sns.barplot(
    x=top_marcas.index,
    y=top_marcas.values
)

plt.title('As 10 Marcas com Mais Produtos')
plt.xlabel('Marcas')
plt.ylabel('Quantidade de Produtos')
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig('graficos/top_10_marcas.png', dpi=300)
plt.show()


# ==========================================
# GRÁFICO 5 - BARRAS HORIZONTAIS
# Distribuição dos produtos por gênero
# ==========================================

generos = df['Gênero'].value_counts()

plt.figure(figsize=(10, 6))

barras = plt.barh(
    generos.index,
    generos.values,
    color='steelblue'
)

plt.gca().invert_yaxis()

plt.bar_label(barras, padding=3)

plt.title('Distribuição dos Produtos por Gênero')
plt.xlabel('Quantidade de Produtos')
plt.ylabel('Gênero')

plt.xlim(0, generos.max() * 1.15)
plt.tight_layout()
plt.savefig('graficos/distribuicao_genero.png', dpi=300)
plt.show()


# ==========================================
# GRÁFICO 6 - DENSIDADE
# Distribuição da densidade dos preços
# ==========================================

plt.figure(figsize=(10, 5))

sns.kdeplot(
    data=df,
    x='Preço'
)

plt.title('Densidade dos Preços dos Produtos')
plt.xlabel('Preço (R$)')
plt.ylabel('Densidade')
plt.savefig('graficos/densidade_precos.png', dpi=300)
plt.show()


# ==========================================
# GRÁFICO 7 - REGRESSÃO
# Relação entre desconto e preço
# ==========================================

plt.figure(figsize=(10, 5))

sns.regplot(
    data=df,
    x='Desconto',
    y='Preço'
)

plt.title('Regressão Linear: Desconto x Preço')
plt.xlabel('Desconto (%)')
plt.ylabel('Preço (R$)')
plt.savefig('graficos/regressao_linear.png', dpi=300)
plt.show()


print("\nAnálise concluída! Os 7 gráficos foram gerados.")

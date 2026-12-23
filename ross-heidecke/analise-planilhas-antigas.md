# Planilhas antigas de avaliação abertas em 22/12/2026

Autorização de Rafael. Relatório só de método: sem endereços, informantes,
clientes ou valores identificáveis. As 4 planilhas com avaliação no nome
(2019-2022) não são do método evolutivo de benfeitoria e nenhuma usa
Ross-Heidecke. Busca por conteúdo no Drive confirma: Ross-Heidecke só
aparece no notebook de depreciação de 2022. A memória de planilha evolutiva
não se confirmou nestes arquivos; o que há é o entorno do método.

## 1. ODS de 2022: comparativo de terrenos

Amostra de 60 dados, variáveis área, valor unitário de referência (V0) e
distância ao polo valorizante. Abas de análise com homogeneização por fator
de área em potência, regressão múltipla, saneamento por quartis, Chauvenet
e faixa IBAPE, intervalo de confiança de 80% e leitura por subamostras.
É a perna do terreno que o evolutivo soma à benfeitoria depreciada: sem
valor de terreno fundamentado, a depreciação certa não fecha o laudo.

## 2. XLSX involutivo de 2020: gleba por fluxo de caixa

Método involutivo, primo do evolutivo. Custos de urbanização por 1.000 m²
em cenários leve/médio, atualizados no tempo pelo INCC e compatibilizados
entre estados pela razão de CUBs regionais (correção total multiplicativa,
não soma de percentuais). BDI composto pela fórmula do TCU, separado para
mão de obra e materiais/equipamentos e ponderado pela participação de cada
um (40/60 no caso, BDI final de 20,80%). Área útil descontando área pública
legal, lote paradigma precificado pelo comparativo, receita de vendas ao
longo de 18 meses a partir do mês 11, despesas de venda de 8%, compra de
3%, imposto territorial e de renda, valorização real mensal e TMA sorteada
em cenários (Monte Carlo entre referências CAPM e FIPE), com aba congelada
do cenário adotado. Valor da gleba é o resíduo: VPL menos despesas de compra
e imposto territorial.

Lição para o evolutivo: CUB tem data, estado e regime (desonerado ou não);
atualizar custo antigo pede índice no tempo e compatibilização regional
declarados, e BDI é composição ponderada, não percentual solto. Aplicar BDI
sobre custo que já o embute, ou CUB de outro estado sem compatibilizar, é
erro maior que o da coluna B.

## 3 e 4. XLSX de 2019 e 2020: duplicatas, regressão comparativa

Arquivos idênticos (mesmo hash). Modelo de valor total em função de área
transformada e distância ao polo, com matriz de dados, cenários de mudança
de variável, PCA, autovalores, Durbin-Watson, distribuição F e diagnósticos
de resíduo e micronumerosidade. Nenhuma depreciação: é o comparativo que
alimenta terreno e lote paradigma nas outras planilhas.

## O que entrou na ferramenta e no artigo

- Fechamento evolutivo explícito: valor do terreno + custo de reedição,
  com fator de comercialização opcional e convenção declarada.
- Núcleo com BDI ponderado mão de obra/materiais e atualização de custo
  por índice no tempo vezes compatibilização regional de CUB, como na
  planilha involutiva, testados contra os números dela sem expor o caso.
- Artigo ganha a seção das planilhas antigas: o evolutivo mora entre o
  comparativo do terreno e a disciplina de custo, e é aí que os erros
  grandes se escondem.

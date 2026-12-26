# RegLin — avaliação de imóveis por regressão linear múltipla

Ferramenta aberta de apoio à avaliação de imóveis pelo método comparativo
direto com inferência estatística, nos princípios da **NBR 14653**
(partes 1 e 2). Roda **inteiramente no navegador** do avaliador
(Python via [Pyodide](https://pyodide.org), com numpy e scipy):
**nenhum dado sai da máquina de quem avalia**.

**Use online:** https://rafaeldjsm.github.io/avaliacao-de-imoveis/
(ative o GitHub Pages do repositório se o link ainda não responder:
*Settings → Pages → Branch: main / (root) → Save*.)

## Enquadramento e relatório

Enquadramento pela NBR 14653-2:2011 (Tabelas 1, 2 e 5, regressão
linear): itens 1 (caracterização do avaliando) e 3 (identificação
dos dados) declarados pelo avaliador; itens 2 (quantidade de dados),
4 (extrapolação, com a variação da estimativa na fronteira
amostral), 5 (significância dos regressores) e 6 (significância do
modelo) calculados. Grau de fundamentação pela pontuação e itens
obrigatórios; grau de precisão pela amplitude do IC de 80%.

Relatório da regressão em texto, Word (.doc) e PDF (impressão do
navegador): modelo, equação, estimativa e intervalos, análise
textual, enquadramento, coeficientes, diagnósticos e dados
sinalizados, recalculado para o modelo escolhido.

## História

O RegLin nasceu quando seu autor, Rafael de Jesus Silva Monteiro,
precisava fazer avaliações de imóveis na Conab. Começou como modelo em planilha
(Excel/LibreOffice), evoluiu para notebooks Python usados em avaliações
reais e agora vira ferramenta web aberta para outros avaliadores.

### Fontes

1. Artigo do MBA em Perícia, Auditoria e Gestão Ambiental do IPOG:
   [Aplicação do Método Bootstrap não paramétrico na avaliação de
   áreas em Unidades de Conservação](https://www.academia.edu/81312158/Aplicação_do_Método_Bootstrap_não_paramétrico_na_avaliação_de_áreas_em_Unidades_de_Conservação) (Academia.edu).
2. Artigo publicado na [revista técnica do IBAPE-GO, 1ª edição,
   novembro/2022](https://ibape-go.com.br/2022/wp-content/uploads/2023/06/revista-tecnica-ibape-go-1a-edicao-11-2022-rev-06-2023.pdf)
   (rev. 06/2023), páginas 39–43. É dele o `exemplo_ibape.csv`.
   O mesmo estudo também está no
   [Docsity](https://www.docsity.com/pt/docs/aplicacao-do-metodo-bootstrap-nao-parametrico-aliado-a-regressao-nao-linear-na-avaliacao-d/9427533/).
3. Vídeo no YouTube, canal EstaTiDados: [Avaliação de Imóveis —
   Rafael de Jesus (Engenheiro IME/RJ)](https://youtu.be/NwL_MrTzg7w).

## Como usar

1. Abra a página da ferramenta.
2. Envie um CSV, cole os dados ou clique em **Usar exemplo sintético**
   para testar sem arquivo.
3. Clique em **Calcular**. Tudo é calculado no seu navegador.

### Formato do CSV e numeração dos dados

Como é costume em avaliação, cada registro deve ter **numeração
própria**, para o avaliador saber exatamente qual dado foi sinalizado
ou retirado no saneamento (outliers e influenciantes), sem depender
da posição da linha na planilha. Formato recomendado: **primeira
coluna de identificação** (cabeçalho `dado`, `id`, `registro`, `n` ou
`#`, ou identificadores como `A1`, `A2`), segunda coluna o preço (ou
valor unitário), demais colunas as variáveis. O identificador é
preservado tal como escrito e aparece nos dados sinalizados, na
distância de Cook, nos resíduos e nos gráficos. Uma linha por dado de
mercado e, na **última linha, o avaliando, com o preço vazio**:

```csv
dado,preco,area,idade,padrao,distancia
1,350000,180,10,2,4.0
2,420000,220,5,3,2.5
avaliando,,180,10,2,4.0
```

Também é aceito o formato **sem coluna de identificação** (primeira
coluna é o preço: `preco,area,idade,padrao,distancia`, com o
avaliando na última linha e preço vazio); nesse caso os dados são
numerados **1..n na ordem de entrada**, e o resultado declara que a
numeração veio da ordem das linhas. Identificadores repetidos são
recusados: a numeração do registro precisa ser única para o
saneamento ser verificável.

Separador vírgula ou ponto e vírgula (neste caso, decimal com vírgula,
como exporta o Excel em português). Variáveis qualitativas devem entrar
já codificadas numericamente (por exemplo, padrão construtivo 1 a 3),
com a codificação justificada no laudo.

## Método

- **Transformações de variáveis:** as **7 do notebook original**
  (1/x², 1/x, 1/√x, ln(x), √x, x e x²), para o preço e para cada
  variável, com a validade do notebook (zero exclui expoentes
  negativos e log; negativo exclui raiz, log e inversas). A busca é
  **vetorizada** (QR em lote com numpy), sem loop sobre modelos;
  acima de 16.807 combinações, amostra determinística de
  combinações, como no notebook. Checkboxes permitem restringir as
  transformações e um campo permite retirar dados do saneamento
  pelo identificador, como no notebook.
- **Critério de escolha: R²**, como se faz em avaliação (não se usa
  PRESS, inclusive pelo tamanho usual da amostra). A tabela une os
  top 10 do notebook: R² da estimativa, R² da regressão, nota
  combinada (postos de significância + R² + amplitude), melhor
  significância e menor amplitude do IC de 80%, com pior
  significância, amplitude, nota e atendimento aos limites padrão
  do notebook (R² da estimativa ≥ 0,60, pior significância ≤ 10%,
  amplitude ≤ 30%) por modelo. O modelo inicial é o de maior R² da
  estimativa; a escolha final é discricionária do avaliador.
- **Saídas do modelo escolhido:** equação da estimativa, R² e Ra²
  da estimativa e da regressão, R da estimativa, graus de
  liberdade, coeficientes com erro-padrão, t, p-valor e IC de 80%,
  significâncias e teste F, modelo linear básico sem
  transformação, valor estimado com **intervalo de confiança de
  80%** (mínimo, máximo e amplitude, fundamentação da NBR
  14653-2), intervalos de predição de 80% e 95%, campo de
  arbítrio de ±15%, elasticidades no ponto do avaliando,
  extrapolação e texto de análise pronto para conferir e colar.
- **Gráficos do avaliador** em SVG: resíduos studentizados, Cook,
  QQ-plot, real × estimado, histograma de padronizados com curva
  normal e tabela de frequências, homocedasticidade
  (padronizado × estimado, faixas ±2), pontos influenciantes
  (alavancagem × studentizado, tamanho por Cook), banda do IC de
  80% por dado com o avaliando, pairplot das variáveis e heatmaps
  de correlação e correlação parcial entre explicativas
  (|r| > 0,8 em destaque).
- **Diagnósticos:** tabela de resíduos por dado (relativo,
  padronizado, studentizado, Cook, alavancagem; outlier
  |padronizado| > 2 e influência Cook > 1, critérios do
  notebook), bateria de normalidade (qui-quadrado, Shapiro-Wilk,
  D'Agostino-Pearson, Anderson-Darling, Kolmogorov-Smirnov,
  Jarque-Bera), Durbin-Watson, Breusch-Pagan, VIF e PCA das
  explicativas (variância, cargas e variáveis relevantes).
- **Micronumerosidade:** verificação de n ≥ 3(k+1) e, para
  variáveis dicotômicas (0/1), mínimo de 3 dados de mesma
  característica, com as contagens por categoria.
- **Saídas clássicas de fundamentação** (conferidas contra o
  relatório de referência de avaliação em 23/12/2026): estatísticas descritivas
  (mínimo, máximo, amplitude e média de cada variável e do
  preço), análise da variância (somas de quadrados, graus de
  liberdade, quadrados médios e F, na escala linearizada),
  tabela dos dados utilizados e dos retirados no saneamento,
  amplitudes do IC de 80% por lado, valor e IC na fronteira
  amostral quando o avaliando extrapola (a estimativa principal
  continua no ponto do avaliando; o valor truncado na fronteira
  é o que relatórios de referência apresentam como estimativa nesse
  caso), elasticidades no avaliando e no ponto médio com as
  curvas da estimativa por variável, e resíduos também na
  escala transformada.
- **Estimador declarado:** com a dependente transformada, a
  retransformação direta entrega a mediana condicional; sem
  transformação, sob resíduos simétricos, média e mediana
  coincidem. A NBR 14653-2 fala em estimativa de tendência
  central sem escolher entre média, mediana e moda; a
  declaração no resultado, na análise para o laudo e no
  relatório é transparência estatística, não exigência literal
  da norma.
- **Alerta de sinal de coeficiente:** o avaliador pode declarar,
  por variável, se espera que a dependente suba ou desça quando a
  variável aumenta. A conferência é pelo efeito marginal no
  avaliando, não pelo sinal cru do coeficiente, porque
  transformação decrescente (1/x, 1/√x) inverte o sinal do
  coeficiente em relação ao efeito no preço. Sinal
  contraintuitivo significante gera alerta forte; não
  significante, alerta fraco. O alerta não bloqueia a
  modelagem, não muda a seleção por R², a estimativa nem o IC
  de 80%; hipóteses, estados e justificativa opcional entram na
  análise para o laudo e no relatório. Ao trocar a dependente
  entre valor total e unitário, as declarações devem ser
  revistas: a área tende a elevar o total e reduzir o unitário.
- **Bootstrap:** 2.000 reamostras de pares, semente fixa, com
  mediana, quartis, IC de 80% e 95%, distribuição do R² da
  estimativa e dos coeficientes.
- **Box-Cox contínuo:** expoentes otimizados para melhor R² da
  estimativa e para menor amplitude do IC, quando preço,
  variáveis e avaliando são positivos.
- **Saneamento:** dados atípicos são **sinalizados com o motivo** e
  **nunca excluídos automaticamente**; a retirada é pelo campo de
  identificadores, decisão registrada do avaliador.

## Limitações declaradas

- Máximo de **8 variáveis** nesta versão; acima de 16.807
  combinações a busca usa amostra determinística, como o
  notebook, e declara isso no resultado.
- Variáveis qualitativas categóricas do notebook (dummies via
  patsy) ainda não entram: codifique numericamente antes, com a
  codificação justificada no laudo.
- As zonas dl/dh do Durbin-Watson do notebook dependem de tabela
  externa (DW.csv); a ferramenta mostra a estatística, sem a
  zona de inconclusão.
- Ajustes exploratórios do notebook fora da fundamentação
  (menor erro absoluto, mínimos quadrados não lineares e
  bootstrap não linear) não foram portados.
- Um avaliando por cálculo (última linha do CSV); relatórios
  com vários avaliandos são refeitos trocando essa linha.
  Variáveis de texto (endereço, informante) e variáveis
  desabilitadas não entram no CSV: só preço e variáveis
  numéricas utilizadas no modelo.
- Sem testes que dependem do statsmodels (diagnósticos com
  numpy/scipy); gráficos simples em SVG, sem interatividade além do
  número do dado ao passar o cursor.
- Transformação escolhida por busca exaustiva tem risco de sobreajuste
  à amostra; por isso os dois R² são apresentados lado a lado para a
  escolha discricionária, e a significância dos coeficientes deve ser
  lida depois da escolha, com esse desconto.
- **A ferramenta não substitui o juízo nem a responsabilidade técnica
  do avaliador.** Grau de fundamentação, especificação das variáveis,
  vistoria, saneamento e justificativa do campo de arbítrio continuam
  sendo de quem assina o laudo.

## Estrutura

- `index.html` — página única, responsiva, sem dependências além do
  Pyodide via CDN.
- `reglin_core.py` — núcleo de cálculo (numpy/scipy), o mesmo código que
  roda no navegador e fora dele: `python3 reglin_core.py` executa o
  exemplo sintético e imprime os resultados em JSON.
- `exemplo.csv` — amostra 100% sintética (40 dados fictícios + avaliando)
  para testar sem arquivo próprio.
- `exemplo_ibape.csv` — os 15 dados (anonimizados) publicados na
  Tabela 1 do artigo do autor na revista técnica do IBAPE-GO, 1ª
  edição (2022), imóvel em Goiânia-GO, com o avaliando na última
  linha; crédito: Rafael de Jesus Silva Monteiro, fonte 2 acima.
  Os dados vêm numerados de 1 a 15 na coluna `dado`, como na
  Tabela 1 do artigo; os maiores Cook são os dados 2, 5 e 10
  (0,7315 / 0,4407 / 0,1148). Com as 7 transformações, o modelo de
  maior R² da estimativa é outro (unitário, localização e distância
  em 1/√x, área em 1/x, esquina em √x; R² da estimativa 0,9225,
  valor R$ 1.967,28/m²). O modelo do artigo (unitário em log;
  localização em raiz, área em inversa, esquina em identidade,
  distância em log) continua na tabela e reproduz o publicado:
  R$ 2.004,63/m², IC de 80% de R$ 1.901,49 a R$ 2.113,36
  (amplitude 10,57%), predição de 80% de R$ 1.705,41 a
  R$ 2.356,35, campo de arbítrio de R$ 1.703,94 a R$ 2.305,33/m²
  e frequências de normalidade de 80,00% / 93,33% / 93,33%.

No exemplo sintético, com as 7 transformações, o modelo padrão
(maior R² da estimativa, 0,9774) é preço em identidade com área e
padrão em quadrada e idade e distância em identidade, valor
estimado de R$ 87.967,25, IC de 80% de R$ 86.262,60 a
R$ 89.671,89 (amplitude 3,88%).

## Licença

MIT (veja `LICENSE`). Rafael pode trocar a licença quando quiser.

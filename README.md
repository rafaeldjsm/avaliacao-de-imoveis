# RegLin — avaliação de imóveis por regressão linear múltipla

Ferramenta aberta de apoio à avaliação de imóveis pelo método comparativo
direto com inferência estatística, nos princípios da **NBR 14653**
(partes 1 e 2). Roda **inteiramente no navegador** do avaliador
(Python via [Pyodide](https://pyodide.org), com numpy e scipy):
**nenhum dado sai da máquina de quem avalia**.

**Use online:** https://rafaeldjsm.github.io/reglin-avaliacao/
(ative o GitHub Pages do repositório se o link ainda não responder:
*Settings → Pages → Branch: main / (root) → Save*.)

## História

O RegLin nasceu quando seu autor, Rafael de Jesus Silva Monteiro,
precisava fazer avaliações de imóveis na Conab **sem acesso aos softwares
comerciais da área (SISDEA e SISREG)**. Começou como modelo em planilha
(Excel/LibreOffice), evoluiu para notebooks Python usados em avaliações
reais e agora vira ferramenta web aberta para outros avaliadores.

O método de bootstrap que acompanha a ferramenta está descrito no artigo
[Aplicação do método bootstrap não paramétrico aliado à regressão não
linear na avaliação de imóveis urbanos](https://www.docsity.com/pt/docs/aplicacao-do-metodo-bootstrap-nao-parametrico-aliado-a-regressao-nao-linear-na-avaliacao-d/9427533/),
também publicado na revista técnica do IBAPE-GO
([PDF](https://ibape-go.com.br/2022/wp-content/uploads/2023/06/revista-tecnica-ibape-go-1a-edicao-11-2022-rev-06-2023.pdf)),
e apresentado em vídeo no canal EstaTiDados:
[Avaliação de Imóveis — Rafael de Jesus (Engenheiro IME/RJ)](https://youtu.be/NwL_MrTzg7w).

## Como usar

1. Abra a página da ferramenta.
2. Envie um CSV, cole os dados ou clique em **Usar exemplo sintético**
   para testar sem arquivo.
3. Clique em **Calcular**. Tudo é calculado no seu navegador.

### Formato do CSV

Primeira coluna: preço (ou valor unitário). Demais colunas: variáveis.
Uma linha por dado de mercado e, na **última linha, o avaliando, com o
preço vazio**:

```csv
preco,area,idade,padrao,distancia
350000,180,10,2,4.0
420000,220,5,3,2.5
,180,10,2,4.0
```

Separador vírgula ou ponto e vírgula (neste caso, decimal com vírgula,
como exporta o Excel em português). Variáveis qualitativas devem entrar
já codificadas numericamente (por exemplo, padrão construtivo 1 a 3),
com a codificação justificada no laudo.

## Método

- **Transformações de variáveis:** identidade, log, raiz quadrada e
  inversa, para o preço e para cada variável. A busca de combinações é
  **vetorizada** (tensor de desenhos + QR em lote com numpy), sem loop
  sobre modelos.
- **Critério de escolha: R²**, como se faz em avaliação (não se usa
  PRESS, inclusive pelo tamanho usual da amostra). A ferramenta
  apresenta a união dos 10 modelos de maior **R² da estimativa**
  (valor real × estimado, na escala original do preço) com os 10 de
  maior **R² da regressão** (da linearização, na escala transformada),
  com transformações, os dois R², R² ajustado e valor estimado. O
  modelo inicial é o de maior R² da estimativa; clicando em outro
  modelo da tabela, diagnósticos, gráficos, intervalo, campo de
  arbítrio e bootstrap são recalculados. A escolha final é
  discricionária do avaliador, registrada no laudo.
- **Gráficos do avaliador**, desenhados em SVG no navegador, sem
  biblioteca: resíduos studentizados × estimado, distância de Cook
  por dado (com o limite 4/n), aderência à normal (QQ-plot e
  **histograma dos resíduos padronizados** — resíduo dividido pelo
  erro-padrão da regressão — com a curva normal teórica N(0,1)
  sobreposta, μ e σ exibidos) e valor real × estimado, com os dados
  sinalizados em destaque. Junto ao histograma, a **tabela de
  aderência pela distribuição de frequência** (intervalos
  [-1;+1], [-1,64;+1,64] e [-1,96;+1,96] contra as faixas da curva
  normal 63–73%, 85–95% e 95–100%), como na Figura 2/Tabela 3 do
  artigo do autor: amostra pequena dificulta os testes formais de
  normalidade, então a leitura visual do avaliador é parte do método,
  não veredito automático. Histograma e tabela recalculam ao trocar
  de modelo.
- **Diagnósticos:** Shapiro-Wilk (normalidade), Durbin-Watson,
  Breusch-Pagan (homocedasticidade), VIF (multicolinearidade), distância
  de Cook, resíduos studentizados externos e alavancagem, calculados
  com numpy/scipy (o statsmodels não roda completo no navegador).
- **Micronumerosidade:** verificação de n ≥ 3(k+1), critério usual da
  norma.
- **Estimativa:** valor central do avaliando, intervalo de predição de
  95% e **campo de arbítrio de ±15%**.
- **Bootstrap:** intervalo percentil de 95% com 2.000 reamostras de
  pares e **semente fixa** (reproduzível), para medir a incerteza vinda
  da amostra sem depender só dos pressupostos do modelo linear.
- **Saneamento:** dados atípicos são **sinalizados com o motivo**
  (|studentizado| > 2,5 ou Cook > 4/n) e **nunca excluídos
  automaticamente**. A decisão, registrada, é do avaliador.

## Limitações declaradas

- Máximo de **8 variáveis** nesta versão (a busca exaustiva testa
  4^(k+1) combinações).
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
  linha; crédito: Rafael de Jesus Silva Monteiro, artigo citado
  acima. Serve de teste de reprodução: o modelo de maior R² da
  estimativa reproduz a equação do artigo (unitário em log;
  localização em raiz, área do lote em inversa, esquina em
  identidade, distância em log), valor unitário estimado de
  R$ 2.004,63/m², campo de arbítrio de R$ 1.703,94 a R$ 2.305,33/m²
  e frequências de normalidade de 80,00% / 93,33% / 93,33%, como
  publicados. O bootstrap da ferramenta é o linear percentil de 95%
  com 2.000 reamostras e semente fixa; o do artigo é o não linear
  com 5.000 reamostras e intervalo de 80%, por isso os intervalos
  diferem.

No exemplo sintético, o modelo padrão (maior R² da estimativa,
0,9733; R² da regressão 0,9708; R² ajustado 0,9674) é preço em raiz
quadrada com as variáveis em identidade, valor estimado de
R$ 92.296,77. Neste exemplo os dois critérios apontam o mesmo modelo
no topo; em amostras reais eles podem divergir, e é para isso que a
tabela existe.

## Licença

MIT (veja `LICENSE`). Rafael pode trocar a licença quando quiser.

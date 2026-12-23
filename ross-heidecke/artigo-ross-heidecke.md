# A tabela Ross-Heidecke que circula tem a coluna B errada

Quem avalia pelo método evolutivo conhece a cena: custo de reprodução pela área e pelo CUB, depreciação física pela tabela de Ross-Heidecke, valor residual preservado, e o custo de reedição sai da multiplicação. A tabela de dupla entrada, percentual de idade contra estado de conservação, é copiada de laudo em laudo, de planilha em planilha, quase nunca conferida.

Um post do Oficial de Justiça Avaliador chamou minha atenção para isso: as tabelas que circulam na internet têm erro na classe B, entre novo e regular. Fui conferir a conta, porque nos meus notebooks eu calculo pela fórmula, e a diferença é instrutiva.

## A conta, sem tabela

Ross trata só da idade. Com xp sendo a idade aparente dividida pela vida útil referencial, o coeficiente é a média entre a reta e a parábola de Kuentzle:

kr = xp(xp + 1)/2

Heidecke trata só do estado de conservação, numa escala de nove estados. Nova vale 0,00%; entre nova e regular, 0,32%; regular, 2,52%; e assim por diante, até sem valor, 100%. O coeficiente combinado é:

krh = kr + (1 − kr)·kh

Ele incide sobre a parcela depreciável. Com valor residual vr, a fração que resta do custo de reprodução é vr + (1 − vr)(1 − krh). É essa fração, multiplicada pelo custo de reprodução, que dá o custo de reedição da benfeitoria. Somando o terreno, com o fator de comercialização quando cabível, fecha o método evolutivo.

Repare no sinal, que é onde muita planilha se confunde: krh é a perda, um número positivo que se subtrai. Quem trabalha com coeficiente de depreciação escreve kd = −krh, negativo, e o fator multiplicador é 1 + kd. As duas escritas dizem a mesma coisa; misturar as duas na mesma planilha é que produz erro.

## Onde está o erro da coluna B

Na escala de Heidecke, a classe B vale 0,32%. Nas tabelas que circulam, a coluna B foi calculada com 0,032%, dez vezes menor. É um zero a mais depois da vírgula, o tipo de erro que sobrevive porque ninguém refaz a conta de uma tabela pronta.

Confira com dois pontos. A 2% da vida útil, kr = 1,02%. O valor correto da classe B é 1,02% + 0,9898 × 0,32% = 1,34%. A tabela com erro traz 1,05%, que é o que sai usando 0,032%. A 10% da vida útil, o correto é 5,80%; a tabela traz 5,53%.

A diferença máxima é de 0,29 ponto percentual, no início da vida útil, e diminui com a idade. Sobre um custo de reprodução de R$ 1 milhão, são cerca de R$ 2,9 mil de depreciação a menos, ou seja, benfeitoria superavaliada nesse valor, antes do residual. Não é o erro que derruba um laudo sozinho. O problema é outro: se a coluna B passou anos sendo copiada sem conferência, o que mais na planilha foi copiado sem conferência?

## Conferi os meus notebooks

Nos meus notebooks de avaliação, a escala entra como lista de frações: 0, 0,0032, 0,0252, 0,0809 e assim por diante. O 0,0032 é 0,32%, o valor certo. A tabela que o notebook gera por fórmula, portanto, não tem o erro da coluna B. O módulo Python que organizei a partir dele também não.

Isso não foi mérito de conferência, foi sorte de método: quem calcula pela fórmula não herda o erro da tabela. Quem cola a tabela pronta herda, e nem sabe.

## Um exemplo completo

Galpão padrão econômico, idade referencial de 60 anos e valor residual de 20%, idade aparente de 30 anos, estado de conservação necessitando de reparos simples, kh = 18,10%. Área equivalente de 2.575 m², CUB de R$ 1.101,36 e BDI de 18,35%.

O percentual de idade é 50%, kr = 37,50% e krh = 37,50% + 0,625 × 18,10% = 48,81%, sobre a parcela depreciável. A fração restante, já preservando o residual, é 0,20 + 0,80 × (1 − 0,4881) = 60,95%. O custo de reprodução é R$ 3.356.408,37 e o custo de reedição, R$ 2.045.730,90.

É o exemplo que uso para testar a ferramenta que acompanha esta nota. Ela calcula pela fórmula, mostra a curva de depreciação dos oito estados, gera a tabela na hora, com a coluna B certa, e roda no navegador, sem enviar nada para servidor nenhum.

## Abri as minhas planilhas antigas

Fui procurar no meu Drive as planilhas da época em que eu fazia avaliação pelo método evolutivo. As quatro com avaliação no nome, de 2019 a 2022, não são evolutivo de benfeitoria e nenhuma usa Ross-Heidecke. Duas são a mesma planilha de regressão comparativa, uma é comparativo de terrenos com saneamento por quartis, Chauvenet e faixa IBAPE, e a quarta é método involutivo de gleba, fluxo de caixa descontado com cenários.

Não foi tempo perdido. O evolutivo mora entre essas duas pernas: o terreno vem do comparativo, e o custo de reprodução pede a disciplina que a planilha involutiva tinha. Custo antigo atualizado por índice no tempo e compatibilizado entre estados pela razão dos CUBs, correção multiplicativa e não soma de percentuais. BDI composto pela fórmula do TCU, separado para mão de obra e materiais e ponderado pela participação de cada um, 40 e 60 no caso, fechando em 20,80%. CUB de outro estado sem compatibilizar, BDI aplicado sobre custo que já o embute, terreno sem fundamentação: cada um desses erros é maior que os 0,29 ponto da coluna B.

A ferramenta ganhou o fechamento explícito por isso: valor do terreno mais custo de reedição, fator de comercialização opcional multiplicando a soma, convenção declarada na tela. Quem aplica o fator só sobre uma parcela, que declare e fundamente.

## O que fica

Tabela pronta é instrumento auxiliar, não fonte. A fonte é a fórmula, a escala de Heidecke e a idade referencial com o residual do padrão construtivo. Idade aparente e estado de conservação são juízo de vistoria, e é esse juízo, fundamentado no laudo, que merece o tempo do avaliador, não a transcrição de uma tabela que ninguém conferiu.

Referências: post do Oficial de Justiça Avaliador sobre o erro da tabela, https://oficialavaliador.com.br/erros/tabrherro/; escala de Heidecke e idades referenciais como nos meus notebooks de avaliação, hoje no repositório avaliacao-de-imoveis.

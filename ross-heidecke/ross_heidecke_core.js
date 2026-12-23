/*
 * Depreciação Ross-Heidecke e custo de reedição (método evolutivo).
 *
 * Núcleo puro, sem dependências, para rodar no navegador e em teste
 * (Node). Frações em toda a conta; percentual só na apresentação.
 *
 * Fórmulas:
 *   xp  = idade aparente / vida útil referencial
 *   kr  = xp * (xp + 1) / 2                     (Ross, só idade)
 *   krh = kr + (1 - kr) * kh                    (Ross-Heidecke)
 *   fração restante = vr + (1 - vr) * (1 - krh) (preserva o residual)
 *
 * Atenção à classe B: kh = 0,0032 (0,32%). Tabelas que circulam na
 * internet trazem a coluna B calculada com 0,032%, dez vezes menor.
 * Aqui o valor é o da escala de Heidecke, conferido contra o notebook
 * e o módulo Python de Rafael (avaliacao-de-imoveis/python).
 */
"use strict";

const ESTADOS_HEIDECKE = [
  { letra: "a", rotulo: "Nova", kh: 0.0 },
  { letra: "b", rotulo: "Entre nova e regular", kh: 0.0032 },
  { letra: "c", rotulo: "Regular", kh: 0.0252 },
  { letra: "d", rotulo: "Entre regular e necessitando de reparos simples", kh: 0.0809 },
  { letra: "e", rotulo: "Necessitando de reparos simples", kh: 0.1810 },
  { letra: "f", rotulo: "Entre reparos simples e importantes", kh: 0.3320 },
  { letra: "g", rotulo: "Necessitando de reparos importantes", kh: 0.5260 },
  { letra: "h", rotulo: "Entre reparos importantes e sem valor", kh: 0.7520 },
  { letra: "i", rotulo: "Sem valor", kh: 1.0 },
];

/* Grupo, padrão, idade referencial (anos), valor residual (fração).
 * Mesma tabela do notebook de Rafael e de idade_ref.csv. */
const IDADE_REFERENCIAL = [
  ["BARRACO", "Padrão Rústico", 5, 0.0],
  ["BARRACO", "Padrão Simples", 10, 0.0],
  ["CASA", "Padrão Rústico", 60, 0.2],
  ["CASA", "Padrão Proletário", 60, 0.2],
  ["CASA", "Padrão Econômico", 70, 0.2],
  ["CASA", "Padrão Simples", 70, 0.2],
  ["CASA", "Padrão Médio", 70, 0.2],
  ["CASA", "Padrão Superior", 70, 0.2],
  ["CASA", "Padrão Fino", 60, 0.2],
  ["CASA", "Padrão Luxo", 60, 0.2],
  ["GALPÃO", "Padrão Econômico", 60, 0.2],
  ["GALPÃO", "Padrão Simples", 60, 0.2],
  ["GALPÃO", "Padrão Médio", 80, 0.2],
  ["GALPÃO", "Padrão Superior", 80, 0.2],
  ["COBERTURA", "Padrão Simples", 20, 0.1],
  ["COBERTURA", "Padrão Médio", 20, 0.1],
  ["COBERTURA", "Padrão Superior", 30, 0.1],
  ["ESCRITÓRIO", "Padrão Econômico", 70, 0.2],
  ["ESCRITÓRIO", "Padrão Simples", 70, 0.2],
  ["ESCRITÓRIO", "Padrão Médio", 60, 0.2],
  ["ESCRITÓRIO", "Padrão Superior", 60, 0.2],
  ["ESCRITÓRIO", "Padrão Fino", 50, 0.2],
  ["ESCRITÓRIO", "Padrão Luxo", 50, 0.2],
];

function coeficienteHeidecke(letra) {
  const estado = ESTADOS_HEIDECKE.find((e) => e.letra === String(letra).toLowerCase());
  if (!estado) throw new Error("Estado de conservação desconhecido: " + letra);
  return estado.kh;
}

function coeficienteRoss(xp) {
  if (!Number.isFinite(xp) || xp < 0) throw new Error("Percentual de idade deve ser finito e >= 0.");
  if (xp > 1) throw new Error("Idade acima da vida útil referencial (xp > 1). Reveja idade aparente ou vida útil.");
  return (xp * (xp + 1)) / 2;
}

function coeficienteRossHeidecke(xp, letra) {
  const kr = coeficienteRoss(xp);
  return kr + (1 - kr) * coeficienteHeidecke(letra);
}

/*
 * Cálculo completo.
 * entrada: { idadeAnos, vidaUtilAnos, estado, valorResidual,
 *            custoReproducao }  (valorResidual em fração, 0 a 1)
 */
function calcularDepreciacao(entrada) {
  const { idadeAnos, vidaUtilAnos, estado, valorResidual, custoReproducao } = entrada;
  if (!(idadeAnos >= 0)) throw new Error("Idade aparente não pode ser negativa.");
  if (!(vidaUtilAnos > 0)) throw new Error("Vida útil referencial deve ser positiva.");
  if (!(valorResidual >= 0 && valorResidual <= 1)) throw new Error("Valor residual deve estar entre 0% e 100%.");
  if (!(custoReproducao >= 0)) throw new Error("Custo de reprodução não pode ser negativo.");

  const xp = idadeAnos / vidaUtilAnos;
  const kr = coeficienteRoss(xp);
  const kh = coeficienteHeidecke(estado);
  const krh = kr + (1 - kr) * kh;
  const fracaoRestante = valorResidual + (1 - valorResidual) * (1 - krh);
  const custoReedicao = custoReproducao * fracaoRestante;
  return {
    percentualIdade: xp,
    coeficienteRoss: kr,
    coeficienteHeidecke: kh,
    coeficienteRossHeidecke: krh,
    /* Convenção de sinal: coeficiente de depreciação é negativo,
       fator multiplicador é 1 + coeficiente. */
    coeficienteDepreciacao: -krh,
    fatorDepreciacao: 1 - krh,
    fracaoValorRestante: fracaoRestante,
    custoReproducao,
    depreciacaoValor: custoReproducao - custoReedicao,
    custoReedicao,
  };
}

/* Tabela krh (%) por percentual de idade x estado a-h, gerada pela
 * fórmula, não copiada de tabela pronta. */
function tabelaRossHeidecke() {
  const linhas = [];
  for (let pct = 2; pct <= 100; pct += 2) {
    const xp = pct / 100;
    linhas.push({
      percentualIdade: pct,
      valores: ESTADOS_HEIDECKE.slice(0, 8).map((e) => coeficienteRossHeidecke(xp, e.letra)),
    });
  }
  return linhas;
}

/*
 * BDI ponderado, como na planilha involutiva de Rafael: composição
 * separada para mão de obra e materiais/equipamentos, ponderada pela
 * participação de cada um no custo direto. Frações, pesos somando 1.
 */
function bdiPonderado(bdiMaoDeObra, bdiMateriais, pesoMaoDeObra) {
  if (!(pesoMaoDeObra >= 0 && pesoMaoDeObra <= 1)) throw new Error("Peso da mão de obra deve estar entre 0 e 1.");
  return pesoMaoDeObra * bdiMaoDeObra + (1 - pesoMaoDeObra) * bdiMateriais;
}

/*
 * Atualização de custo antigo, como na mesma planilha: índice no tempo
 * (INCC) vezes compatibilização regional pela razão entre CUBs.
 * Correção multiplicativa: (1 + tempo)(1 + região) - 1, nunca a soma.
 */
function atualizarCusto(custo, indiceInicial, indiceFinal, cubReferencia, cubLocal) {
  if (!(indiceInicial > 0 && cubReferencia > 0)) throw new Error("Índice inicial e CUB de referência devem ser positivos.");
  const correcao = (indiceFinal / indiceInicial) * (cubLocal / cubReferencia) - 1;
  return { correcao, custoAtualizado: custo * (1 + correcao) };
}

/*
 * Fechamento do método evolutivo: terreno + benfeitoria depreciada,
 * com fator de comercialização opcional. Convenção declarada: o fator
 * multiplica a soma; quem o aplica só sobre uma parcela deve ajustar
 * antes e fundamentar no laudo. Sem fator, use 1.
 */
function calcularEvolutivo(entrada) {
  const { valorTerreno, fatorComercializacao } = entrada;
  if (!(valorTerreno >= 0)) throw new Error("Valor do terreno não pode ser negativo.");
  if (!(fatorComercializacao > 0)) throw new Error("Fator de comercialização deve ser positivo (1 quando não cabível).");
  const depreciacao = calcularDepreciacao(entrada);
  const soma = valorTerreno + depreciacao.custoReedicao;
  return { ...depreciacao, valorTerreno, fatorComercializacao, somaTerrenoBenfeitoria: soma, valorEvolutivo: soma * fatorComercializacao };
}

const RossHeidecke = {
  ESTADOS_HEIDECKE,
  IDADE_REFERENCIAL,
  coeficienteHeidecke,
  coeficienteRoss,
  coeficienteRossHeidecke,
  calcularDepreciacao,
  tabelaRossHeidecke,
  bdiPonderado,
  atualizarCusto,
  calcularEvolutivo,
};

if (typeof module !== "undefined" && module.exports) module.exports = RossHeidecke;
if (typeof window !== "undefined") window.RossHeidecke = RossHeidecke;

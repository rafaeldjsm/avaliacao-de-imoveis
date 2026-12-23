/* Teste do núcleo contra o exemplo do notebook de Rafael.
 * Executar: node teste_ferramenta.js
 * Galpão padrão econômico, idade aparente 30 de 60 anos, reparos
 * simples (e), área 2.575 m², CUB R$ 1.101,36, BDI 18,35%:
 * reprodução R$ 3.356.408,37, krh 48,81%, restante 60,95%,
 * reedição R$ 2.045.730,90. */
"use strict";
const assert = require("assert");
const RH = require("./ross_heidecke_core.js");

const custoReproducao = 2575 * 1101.36 * (1 + 0.1835);
const r = RH.calcularDepreciacao({
  idadeAnos: 30,
  vidaUtilAnos: 60,
  estado: "e",
  valorResidual: 0.2,
  custoReproducao,
});
assert.ok(Math.abs(r.custoReproducao - 3356408.37) < 0.01, r.custoReproducao);
assert.ok(Math.abs(r.coeficienteRoss - 0.375) < 1e-12);
assert.ok(Math.abs(r.coeficienteRossHeidecke - 0.4881) < 5e-5, r.coeficienteRossHeidecke);
assert.ok(Math.abs(r.fracaoValorRestante - 0.6095) < 5e-5);
assert.ok(Math.abs(r.custoReedicao - 2045730.90) < 0.05, r.custoReedicao);

/* Segundo output salvo no notebook: 75% da idade, reparos simples. */
assert.ok(Math.abs(RH.coeficienteRossHeidecke(0.75, "e") - 0.7185) < 5e-5);

/* Classe B: o ponto do artigo. kh = 0,32%, não 0,032%. */
assert.strictEqual(RH.coeficienteHeidecke("b"), 0.0032);
assert.ok(Math.abs(RH.coeficienteRossHeidecke(0.02, "b") - 0.013367) < 1e-6);
assert.ok(Math.abs(RH.coeficienteRossHeidecke(0.10, "b") - 0.058024) < 1e-6);

/* Extremos, tabela gerada e erro explícito acima da vida útil. */
assert.strictEqual(RH.coeficienteRossHeidecke(0, "a"), 0);
assert.strictEqual(RH.coeficienteRossHeidecke(1, "i"), 1);
const tabela = RH.tabelaRossHeidecke();
assert.strictEqual(tabela.length, 50);
assert.ok(tabela[49].valores.every((v) => v === 1));
assert.throws(() => RH.coeficienteRossHeidecke(1.2, "c"), /acima da vida/);

/* Planilha involutiva antiga, só método: BDI ponderado 40/60 e
 * atualização INCC x razão de CUBs, correção multiplicativa. */
assert.ok(Math.abs(RH.bdiPonderado(0.2968659758203802, 0.14869389976953218, 0.4) - 0.20796273018987138) < 1e-12);
const at = RH.atualizarCusto(100, 2372.7464, 2687.2458, 1615.86, 1631.83);
assert.ok(Math.abs(at.correcao - 0.1437398484546737) < 1e-12, at.correcao);

/* Fechamento evolutivo: terreno + reedição, fator declarado. */
const ev = RH.calcularEvolutivo({
  idadeAnos: 30, vidaUtilAnos: 60, estado: "e", valorResidual: 0.2,
  custoReproducao, valorTerreno: 1000000, fatorComercializacao: 1,
});
assert.ok(Math.abs(ev.valorEvolutivo - (1000000 + ev.custoReedicao)) < 1e-9);
assert.throws(() => RH.calcularEvolutivo({ idadeAnos: 1, vidaUtilAnos: 60, estado: "a", valorResidual: 0.2, custoReproducao: 1, valorTerreno: 0, fatorComercializacao: 0 }), /comercialização/);

console.log(
  "Ross-Heidecke OK: reprodução R$ " + r.custoReproducao.toFixed(2) +
  ", krh " + (r.coeficienteRossHeidecke * 100).toFixed(2) + "%" +
  ", restante " + (r.fracaoValorRestante * 100).toFixed(2) + "%" +
  ", reedição R$ " + r.custoReedicao.toFixed(2)
);
console.log("Teste da ferramenta passou.");

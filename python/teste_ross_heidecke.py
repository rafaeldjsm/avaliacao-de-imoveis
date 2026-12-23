"""Teste dos módulos novos com dados sintéticos (não usa código original).

Executar: ``python3 teste_avaliacao_orcamento.py`` nesta pasta.
O caso Ross-Heidecke confere contra os valores que constam dos outputs
salvos no notebook original (lidos, não executados): galpão padrão
econômico, idade aparente 30/60 anos, reparos simples, CUB R$ 1.101,36,
área 2.575 m², BDI 18,35% -> reprodução R$ 3.356.408,37, krh 48,81%,
fração restante 60,95%, reedição R$ 2.045.730,90.
"""


from __future__ import annotations

from ross_heidecke import (
    avaliar_metodo_evolutivo,
    coeficiente_ross_heidecke,
    tabela_idade_referencial,
    tabela_ross_heidecke,
)


def testar_ross_heidecke() -> None:
    resultado = avaliar_metodo_evolutivo(
        "galpao",  # sem acento/caixa de propósito
        "padrao economico",
        idade_aparente_anos=30,
        area_equivalente_m2=2575.0,
        custo_unitario_basico=1101.36,
        estado_conservacao="e",
        bdi=0.1835,
    )
    assert resultado.idade_referencial_anos == 60
    assert abs(resultado.custo_reproducao - 3_356_408.37) < 0.01
    assert abs(resultado.coeficiente_ross - 0.375) < 1e-12
    assert abs(resultado.coeficiente_ross_heidecke - 0.4881) < 5e-5
    assert abs(resultado.fracao_valor_restante - 0.6095) < 5e-5
    assert abs(resultado.custo_reedicao - 2_045_730.90) < 0.05
    # Segundo output salvo no notebook: 75% da idade, reparos simples -> 71,85%.
    assert abs(coeficiente_ross_heidecke(0.75, "Necessitando de reparos simples") - 0.7185) < 5e-5
    # Extremos e tabela vetorizada com colunas rotuladas por estado.
    assert coeficiente_ross_heidecke(0.0, "a") == 0.0
    assert coeficiente_ross_heidecke(1.0, "i") == 1.0
    tabela = tabela_ross_heidecke()
    assert tabela.shape == (50, 8) and list(tabela.columns) == list("abcdefgh")
    assert tabela.loc[1.0].eq(1.0).all()
    assert len(tabela_idade_referencial()) == 23
    try:
        coeficiente_ross_heidecke(1.2, "c")
    except ValueError:
        pass
    else:
        raise AssertionError("xp > 1 deveria ser erro sem limitar_idade")
    print(
        "Ross-Heidecke OK: reprodução R$ {:,.2f}, krh {:.2%}, "
        "restante {:.2%}, reedição R$ {:,.2f}".format(
            resultado.custo_reproducao,
            resultado.coeficiente_ross_heidecke,
            resultado.fracao_valor_restante,
            resultado.custo_reedicao,
        )
    )



if __name__ == "__main__":
    testar_ross_heidecke()
    print("Teste Ross-Heidecke passou.")

"""Depreciação Ross-Heidecke e método evolutivo (versão melhorada, 2026-12-22).

Origem: leitura de ``Avaliacao de Imoveis/Depreciacao_ross_heidecke.ipynb``
e de ``idade_ref.csv`` do repositório Engenharia de Rafael. O notebook
original não foi executado; as fórmulas e tabelas foram transcritas da
leitura das células. Este tema ficou fora do RegLin consolidado
(``../../reglin/`` e ``../../reglin-web/``) de propósito, por ser método
complementar; este módulo é o destino vivo dele.

Fórmulas (frações, não percentuais):

- Ross (só idade): ``kr = xp * (xp + 1) / 2``, com ``xp = idade / vida``.
- Ross-Heidecke: ``krh = kr + (1 - kr) * kh``, com ``kh`` da tabela de
  Heidecke (estado de conservação). ``krh`` incide sobre a parcela
  depreciável ``(1 - vr)`` do custo de reprodução.
- Fração restante do valor: ``vr + (1 - vr) * (1 - krh)``.

Correções declaradas em relação ao notebook (evidentes por leitura):

1. A tabela/heatmap final rotulava as colunas com ``1.0, 1.5, ..., 4.5``
   (``np.arange(1.0, 5.0, 0.5)``), que não correspondem a nada; aqui as
   colunas são os estados de Heidecke ``a`` a ``i``.
2. A variável ``dt`` do notebook é a fração *restante* do valor, não a
   depreciação total; aqui chama-se ``fracao_valor_restante``.
3. No markdown, ``k_rh = k_s + ...`` mistura ``k_s`` com ``k_r``; aqui a
   notação é única (``kr``, ``kh``, ``krh``).
4. Idade acima da referencial era só limitada pelo widget; aqui é erro
   explícito, salvo ``limitar_idade=True`` (trunca em ``xp = 1``).

Sem widgets, sem estado global: funções puras, vetorizadas onde faz
sentido. A tabela de idade referencial/valor residual é a do notebook
(23 combinações grupo × padrão), idêntica à de ``idade_ref.csv``.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "ESTADOS_HEIDECKE",
    "ResultadoEvolutivo",
    "tabela_idade_referencial",
    "coeficiente_ross",
    "coeficiente_ross_heidecke",
    "avaliar_metodo_evolutivo",
    "tabela_ross_heidecke",
]

# Estado de conservação (Heidecke): letra -> (rótulo, coeficiente kh).
ESTADOS_HEIDECKE: dict[str, tuple[str, float]] = {
    "a": ("Nova", 0.0000),
    "b": ("Entre nova e regular", 0.0032),
    "c": ("Regular", 0.0252),
    "d": ("Entre regular e necessitando de reparos simples", 0.0809),
    "e": ("Necessitando de reparos simples", 0.1810),
    "f": ("Entre reparos simples e importantes", 0.3320),
    "g": ("Necessitando de reparos importantes", 0.5260),
    "h": ("Entre reparos importantes e sem valor", 0.7520),
    "i": ("Sem valor", 1.0000),
}

# (grupo, padrão, idade referencial em anos, valor residual em fração)
_IDADE_REFERENCIAL: tuple[tuple[str, str, int, float], ...] = (
    ("BARRACO", "Padrão Rústico", 5, 0.0),
    ("BARRACO", "Padrão Simples", 10, 0.0),
    ("CASA", "Padrão Rústico", 60, 0.2),
    ("CASA", "Padrão Proletário", 60, 0.2),
    ("CASA", "Padrão Econômico", 70, 0.2),
    ("CASA", "Padrão Simples", 70, 0.2),
    ("CASA", "Padrão Médio", 70, 0.2),
    ("CASA", "Padrão Superior", 70, 0.2),
    ("CASA", "Padrão Fino", 60, 0.2),
    ("CASA", "Padrão Luxo", 60, 0.2),
    ("GALPÃO", "Padrão Econômico", 60, 0.2),
    ("GALPÃO", "Padrão Simples", 60, 0.2),
    ("GALPÃO", "Padrão Médio", 80, 0.2),
    ("GALPÃO", "Padrão Superior", 80, 0.2),
    ("COBERTURA", "Padrão Simples", 20, 0.1),
    ("COBERTURA", "Padrão Médio", 20, 0.1),
    ("COBERTURA", "Padrão Superior", 30, 0.1),
    ("ESCRITÓRIO", "Padrão Econômico", 70, 0.2),
    ("ESCRITÓRIO", "Padrão Simples", 70, 0.2),
    ("ESCRITÓRIO", "Padrão Médio", 60, 0.2),
    ("ESCRITÓRIO", "Padrão Superior", 60, 0.2),
    ("ESCRITÓRIO", "Padrão Fino", 50, 0.2),
    ("ESCRITÓRIO", "Padrão Luxo", 50, 0.2),
)


def _normalizar(texto: str) -> str:
    """Minúsculas sem acento, para casar rótulos digitados de qualquer jeito."""
    sem_acento = unicodedata.normalize("NFKD", str(texto))
    sem_acento = "".join(c for c in sem_acento if not unicodedata.combining(c))
    return " ".join(sem_acento.lower().split())


def tabela_idade_referencial() -> pd.DataFrame:
    """Tabela grupo × padrão com idade referencial (anos) e valor residual."""
    return pd.DataFrame(
        _IDADE_REFERENCIAL,
        columns=["grupo", "padrao", "idade_referencial_anos", "valor_residual"],
    )


def _coeficiente_heidecke(estado: str | float) -> float:
    """Resolve ``kh`` a partir da letra (a–i), do rótulo ou do valor direto."""
    if isinstance(estado, (int, float, np.floating)):
        kh = float(estado)
        if not 0.0 <= kh <= 1.0:
            raise ValueError(f"Coeficiente de Heidecke fora de [0, 1]: {kh}")
        return kh
    chave = _normalizar(estado)
    if chave in ESTADOS_HEIDECKE:
        return ESTADOS_HEIDECKE[chave][1]
    for _, (rotulo, kh) in ESTADOS_HEIDECKE.items():
        if _normalizar(rotulo) == chave:
            return kh
    raise ValueError(
        f"Estado de conservação desconhecido: {estado!r}. "
        f"Use a letra a–i ou um rótulo de ESTADOS_HEIDECKE."
    )


def coeficiente_ross(
    percentual_idade: float | np.ndarray,
    *,
    limitar_idade: bool = False,
) -> float | np.ndarray:
    """Coeficiente de Ross ``kr = xp(xp+1)/2`` para ``xp`` em [0, 1].

    Aceita escalar ou array (vetorizado). ``xp > 1`` é erro, salvo
    ``limitar_idade=True``, que trunca em 1 (depreciação física total da
    parcela depreciável).
    """
    xp = np.asarray(percentual_idade, dtype=float)
    if np.any(~np.isfinite(xp)) or np.any(xp < 0):
        raise ValueError("percentual_idade deve ser finito e >= 0.")
    if np.any(xp > 1):
        if not limitar_idade:
            raise ValueError(
                "percentual_idade > 1 (idade acima da referencial). "
                "Passe limitar_idade=True para truncar em 1."
            )
        xp = np.minimum(xp, 1.0)
    kr = xp * (xp + 1.0) / 2.0
    return float(kr) if kr.ndim == 0 else kr


def coeficiente_ross_heidecke(
    percentual_idade: float | np.ndarray,
    estado: str | float,
    *,
    limitar_idade: bool = False,
) -> float | np.ndarray:
    """Coeficiente Ross-Heidecke ``krh = kr + (1-kr)*kh`` (fração).

    ``estado``: letra a–i, rótulo da tabela de Heidecke ou ``kh`` direto.
    """
    kh = _coeficiente_heidecke(estado)
    kr = coeficiente_ross(percentual_idade, limitar_idade=limitar_idade)
    return kr + (1.0 - kr) * kh


@dataclass(frozen=True)
class ResultadoEvolutivo:
    """Saída de :func:`avaliar_metodo_evolutivo` (valores em R$, frações)."""

    grupo: str
    padrao: str
    idade_referencial_anos: int
    valor_residual: float
    percentual_idade: float
    coeficiente_ross: float
    coeficiente_heidecke: float
    coeficiente_ross_heidecke: float
    fracao_valor_restante: float
    custo_reproducao: float
    custo_reedicao: float


def avaliar_metodo_evolutivo(
    grupo: str,
    padrao: str,
    idade_aparente_anos: float,
    area_equivalente_m2: float,
    custo_unitario_basico: float,
    estado_conservacao: str | float,
    *,
    bdi: float = 0.0,
    limitar_idade: bool = False,
) -> ResultadoEvolutivo:
    """Custo de reedição pelo método evolutivo com depreciação Ross-Heidecke.

    ``custo_reproducao = area * CUB * (1 + BDI)`` e
    ``custo_reedicao = custo_reproducao * fracao_valor_restante``, onde a
    fração restante preserva o valor residual: ``vr + (1-vr)(1-krh)``.
    Grupo/padrão casam sem acento nem caixa (ex.: ``"galpao"``,
    ``"padrao economico"``).
    """
    if idade_aparente_anos < 0:
        raise ValueError("idade_aparente_anos não pode ser negativa.")
    if area_equivalente_m2 <= 0 or custo_unitario_basico <= 0:
        raise ValueError("Área e custo unitário básico devem ser positivos.")
    if bdi < 0:
        raise ValueError("BDI não pode ser negativo.")

    tabela = tabela_idade_referencial()
    mascara = (tabela["grupo"].map(_normalizar) == _normalizar(grupo)) & (
        tabela["padrao"].map(_normalizar) == _normalizar(padrao)
    )
    achados = tabela[mascara]
    if achados.empty:
        opcoes = "; ".join(
            f"{g}/{p}" for g, p in zip(tabela["grupo"], tabela["padrao"])
        )
        raise ValueError(f"Grupo/padrão não tabelado: {grupo!r}/{padrao!r}. Opções: {opcoes}")
    linha = achados.iloc[0]
    idade_ref = int(linha["idade_referencial_anos"])
    vr = float(linha["valor_residual"])

    xp = idade_aparente_anos / idade_ref
    kr = float(coeficiente_ross(xp, limitar_idade=limitar_idade))
    kh = _coeficiente_heidecke(estado_conservacao)
    krh = kr + (1.0 - kr) * kh
    fracao_restante = vr + (1.0 - vr) * (1.0 - krh)
    custo_reproducao = area_equivalente_m2 * custo_unitario_basico * (1.0 + bdi)
    return ResultadoEvolutivo(
        grupo=str(linha["grupo"]),
        padrao=str(linha["padrao"]),
        idade_referencial_anos=idade_ref,
        valor_residual=vr,
        percentual_idade=min(xp, 1.0) if limitar_idade else xp,
        coeficiente_ross=kr,
        coeficiente_heidecke=kh,
        coeficiente_ross_heidecke=krh,
        fracao_valor_restante=fracao_restante,
        custo_reproducao=custo_reproducao,
        custo_reedicao=custo_reproducao * fracao_restante,
    )


def tabela_ross_heidecke(
    percentuais_idade: np.ndarray | None = None,
    estados: list[str] | None = None,
) -> pd.DataFrame:
    """Tabela ``krh`` por percentual de idade (linhas) × estado (colunas).

    Default reproduz a grade do notebook: 2% a 100% de 2 em 2 pontos,
    estados ``a`` a ``h`` — mas com as colunas rotuladas pelo estado
    (correção 1 do cabeçalho). Vetorizado com broadcasting.
    """
    if percentuais_idade is None:
        percentuais_idade = np.arange(0.02, 1.0001, 0.02)
    if estados is None:
        estados = list("abcdefgh")
    xp = np.asarray(percentuais_idade, dtype=float)
    kh = np.array([_coeficiente_heidecke(e) for e in estados])
    kr = coeficiente_ross(xp)[:, None]  # (n_idades, 1)
    krh = kr + (1.0 - kr) * kh[None, :]
    return pd.DataFrame(
        krh,
        index=pd.Index(xp, name="percentual_idade"),
        columns=pd.Index(estados, name="estado_heidecke"),
    )

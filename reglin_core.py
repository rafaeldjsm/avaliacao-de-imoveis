"""Núcleo RegLin web: regressão de avaliação só com numpy/scipy.

Roda igual no navegador (Pyodide) e fora dele (teste local).
Sem pandas/statsmodels: diagnósticos implementados com álgebra
linear e scipy.stats, declarados no README.
"""
from __future__ import annotations

import csv
import io
import json
import math
import sys

import numpy as np
from scipy import stats

TIPOS = ("identidade", "log", "raiz", "inversa", "inversa quadrada")
ALFA = 0.05
NIVEL_IC = 0.80  # NBR 14653-2: IC de 80% da estimativa
CAMPO_ARBITRIO = 0.15
LIMITE_STUDENTIZADO = 2.5
N_BOOTSTRAP = 2000
SEMENTE = 42
TAMANHO_LOTE = 256


def transformar(v: np.ndarray, tipo: str) -> np.ndarray:
    """Aplica transformação candidata; exige positivo fora da identidade."""
    v = np.asarray(v, dtype=float)
    if tipo == "identidade":
        return v
    if np.any(v <= 0):
        raise ValueError(f"{tipo} exige valores positivos")
    if tipo == "log":
        return np.log(v)
    if tipo == "raiz":
        return np.sqrt(v)
    if tipo == "inversa":
        return 1.0 / v
    if tipo == "inversa quadrada":
        return 1.0 / v ** 2
    raise ValueError(tipo)


def inverter(v, tipo: str):
    """Desfaz a transformação, voltando à escala original."""
    v = np.asarray(v, dtype=float)
    if tipo == "identidade":
        return v
    if tipo == "log":
        return np.exp(v)
    if tipo == "raiz":
        return v ** 2
    if tipo == "inversa":
        return 1.0 / v
    if tipo == "inversa quadrada":
        return 1.0 / np.sqrt(v)
    raise ValueError(tipo)


def exemplo_csv() -> str:
    """Mesma amostra sintética do notebook (40 dados + avaliando)."""
    rng = np.random.default_rng(7)
    n = 40
    area = rng.uniform(60, 320, n)
    idade = rng.uniform(0, 35, n)
    padrao = rng.integers(1, 4, n)
    distancia = rng.uniform(0.5, 18, n)
    log_preco = (10.6 + 0.0042 * area - 0.011 * idade
                 + 0.16 * padrao - 0.028 * distancia
                 + rng.normal(0, 0.09, n))
    linhas = ["dado,preco,area,idade,padrao,distancia"]
    for i in range(n):
        linhas.append(
            f"{i + 1},{math.exp(log_preco[i]):.10f},{area[i]:.10f},"
            f"{idade[i]:.10f},{float(padrao[i]):.1f},{distancia[i]:.10f}")
    # Avaliando: identificador próprio, preço vazio, última linha.
    linhas.append("avaliando,,180,10,2,4")
    return "\n".join(linhas)


# Cabeçalhos reconhecidos como numeração/identificação do registro.
# É o costume da avaliação: cada dado tem número próprio, para o
# avaliador saber exatamente qual registro foi sinalizado/retirado
# no saneamento (outliers e influenciantes), sem depender da posição
# da linha na planilha.
CABECALHOS_ID = {
    "dado", "dados", "id", "registro", "n", "nº", "no", "num",
    "numero", "número", "#", "item", "amostra", "elemento",
}


def _normalizar_cabecalho(nome: str) -> str:
    return nome.strip().lower().replace(" ", "_")


def ler_csv(texto: str):
    """Lê o CSV em um dos dois formatos aceitos.

    Formato A, com numeração do registro (recomendado): a primeira
    coluna identifica cada dado (cabeçalho dado/id/registro/n/# ou
    valores não numéricos, ex. A1, A2), a segunda é o preço e as
    demais são as variáveis. O identificador é preservado tal como
    escrito e usado nos sinalizados, em Cook/resíduos e nos gráficos.

    Formato B, sem numeração: a primeira coluna é o preço e as
    demais são as variáveis; os dados são numerados 1..n na ordem
    de entrada, e isso é declarado no resultado.

    Nos dois formatos, a última linha é o avaliando, com o preço
    vazio. Aceita separador , ou ; e decimal com vírgula quando o
    separador é ;. Retorna (nome_y, nomes_x, y, X, x_avaliando,
    ids, id_avaliando, numeracao).
    """
    texto = texto.strip().lstrip("\ufeff")
    if not texto:
        raise ValueError("CSV vazio.")
    sep = ";" if texto.splitlines()[0].count(";") > \
        texto.splitlines()[0].count(",") else ","
    linhas = [l for l in csv.reader(io.StringIO(texto), delimiter=sep)
              if any(c.strip() for c in l)]
    cabecalho = [c.strip() for c in linhas[0]]
    if len(cabecalho) < 3:
        raise ValueError("CSV precisa de preço e ao menos 2 variáveis.")
    corpo = linhas[1:]
    if any(len(l) != len(cabecalho) for l in corpo):
        raise ValueError("Linhas com número de colunas diferente do cabeçalho.")
    if len(corpo) < 2:
        raise ValueError("CSV sem amostra e avaliando.")

    def numero(celula: str):
        celula = celula.strip()
        if celula == "":
            return None
        if sep == ";":
            celula = celula.replace(".", "").replace(",", ".") \
                if celula.count(",") == 1 and celula.count(".") >= 1 \
                else celula.replace(",", ".")
        return float(celula)

    def eh_numero(celula: str) -> bool:
        try:
            return numero(celula) is not None
        except ValueError:
            return False

    # Coluna de identificação: cabeçalho reconhecido ou primeira
    # coluna com valores não numéricos na amostra (ex. A1, A2...).
    # Sem isso, vale o formato antigo: primeira coluna é o preço.
    tem_id = _normalizar_cabecalho(cabecalho[0]) in CABECALHOS_ID or \
        any(not eh_numero(l[0]) for l in corpo[:-1])
    if tem_id:
        if len(cabecalho) < 4:
            raise ValueError(
                "Com coluna de identificação, o CSV precisa de "
                "identificador, preço e ao menos 2 variáveis.")
        ids = [l[0].strip() for l in corpo[:-1]]
        id_avaliando = corpo[-1][0].strip() or "avaliando"
        if any(not i for i in ids):
            raise ValueError("Identificador de dado vazio na amostra.")
        if len(set(ids)) != len(ids):
            raise ValueError(
                "Identificadores de dado repetidos: a numeração do "
                "registro precisa ser única para o saneamento.")
        nome_id = cabecalho[0]
        cabecalho = cabecalho[1:]
        corpo = [l[1:] for l in corpo]
        numeracao = {"origem": "coluna", "nome_coluna": nome_id}
    else:
        ids = [str(i + 1) for i in range(len(corpo) - 1)]
        id_avaliando = "avaliando"
        numeracao = {"origem": "ordem", "nome_coluna": None}

    try:
        dados = [[numero(c) for c in l] for l in corpo]
    except ValueError:
        raise ValueError(
            "Valor não numérico fora da coluna de identificação. "
            "Se a primeira coluna for a numeração do dado, use "
            "cabeçalho dado/id/registro; preço e variáveis devem "
            "ser números.") from None
    if dados[-1][0] is not None:
        raise ValueError(
            "A última linha deve ser o avaliando, com o preço vazio.")
    avaliando = dados[-1][1:]
    amostra = dados[:-1]
    if any(v is None for l in amostra for v in l) or \
            any(v is None for v in avaliando):
        raise ValueError("Valores vazios fora do preço do avaliando.")
    arr = np.array(amostra, dtype=float)
    if len(arr) < 8:
        raise ValueError("Amostra muito pequena (mínimo prático: 8 dados).")
    if len(cabecalho) - 1 > 8:
        raise ValueError(
            "Máximo de 8 variáveis nesta versão (busca exaustiva 5^(k+1)).")
    return cabecalho[0], cabecalho[1:], arr[:, 0], arr[:, 1:], \
        np.array(avaliando, dtype=float), ids, id_avaliando, numeracao


def _candidatas(matriz: np.ndarray):
    """Colunas transformadas (variáveis, tipos, n) e validade."""
    k, n = matriz.shape[1], matriz.shape[0]
    cand = np.zeros((k, len(TIPOS), n))
    valida = np.ones((k, len(TIPOS)), dtype=bool)
    for j in range(k):
        for t, tipo in enumerate(TIPOS):
            try:
                cand[j, t] = transformar(matriz[:, j], tipo)
            except ValueError:
                valida[j, t] = False
    return cand, valida


def _avaliar_lote(x_lote, y_lote, tipo_y, y_original):
    """MQO em lote via QR empilhado, com os dois R² vetorizados.

    R² da regressão: na escala transformada (linearização).
    R² da estimativa: entre preço real e estimado, escala original.
    Em avaliação não se usa PRESS como critério, inclusive pelo
    tamanho usual da amostra; a seleção é por R², com os dois
    critérios apresentados para discricionariedade do avaliador.
    """
    modelos, n, p = x_lote.shape
    escala = np.linalg.norm(x_lote, axis=1, keepdims=True)
    escala[escala == 0] = 1.0
    q, r = np.linalg.qr(x_lote / escala)
    diag_r = np.abs(np.diagonal(r, axis1=1, axis2=2))
    regular = diag_r.min(axis=1) > 1e-10 * diag_r.max(axis=1)
    proj = np.einsum("mni,mn->mi", q, y_lote)
    ajustado = np.einsum("mni,mi->mn", q, proj)
    residuo = y_lote - ajustado
    sse = np.einsum("mn,mn->m", residuo, residuo)
    centrado = y_lote - y_lote.mean(axis=1, keepdims=True)
    sst = np.einsum("mn,mn->m", centrado, centrado)
    r2 = 1 - sse / sst
    r2_ajustado = 1 - (1 - r2) * (n - 1) / (n - p)
    sst_original = float(((y_original - y_original.mean()) ** 2).sum())
    r2_estimativa = np.empty(modelos)
    for t, tipo in enumerate(TIPOS):
        mascara = tipo_y == t
        if mascara.any():
            estimado = inverter(ajustado[mascara], tipo)
            sse_original = np.einsum(
                "mn,mn->m", y_original - estimado, y_original - estimado)
            r2_estimativa[mascara] = 1 - sse_original / sst_original
    return regular, r2, r2_ajustado, r2_estimativa


def buscar(y: np.ndarray, x: np.ndarray):
    """Busca vetorizada de transformações; seleção por R².

    Retorna todos os modelos válidos com R² da estimativa (escala
    original) e R² da regressão (linearização).
    """
    n, k = x.shape
    cand_x, valida_x = _candidatas(x)
    cand_y, valida_y = _candidatas(y.reshape(-1, 1))
    cand_y, valida_y = cand_y[0], valida_y[0]
    n_tipos = len(TIPOS)
    total_x = n_tipos ** k
    digitos = (np.arange(total_x)[:, None]
               // n_tipos ** np.arange(k - 1, -1, -1)) % n_tipos
    valida_combo = valida_x[np.arange(k)[None, :], digitos].all(axis=1)
    melhores = []
    avaliadas = 0
    for inicio in range(0, total_x, TAMANHO_LOTE):
        fim = min(inicio + TAMANHO_LOTE, total_x)
        dig = digitos[inicio:fim]
        desenho = np.empty((fim - inicio, n, k + 1))
        desenho[:, :, 0] = 1.0
        for j in range(k):
            desenho[:, :, j + 1] = cand_x[j, dig[:, j], :]
        x_lote = np.repeat(desenho, n_tipos, axis=0)
        y_lote = np.tile(cand_y, (fim - inicio, 1))
        tipo_y = np.tile(np.arange(n_tipos), fim - inicio)
        valida = (np.repeat(valida_combo[inicio:fim], n_tipos)
                  & valida_y[tipo_y])
        regular, r2, r2a, r2e = _avaliar_lote(x_lote, y_lote, tipo_y, y)
        ok = valida & regular & np.isfinite(r2e) & np.isfinite(r2)
        avaliadas += int(ok.sum())
        for idx in np.flatnonzero(ok):
            ix, ty = divmod(int(idx), n_tipos)
            melhores.append({
                "tipo_y": TIPOS[ty],
                "tipos_x": [TIPOS[d] for d in dig[ix]],
                "r2_regressao": float(r2[idx]),
                "r2_ajustado": float(r2a[idx]),
                "r2_estimativa": float(r2e[idx]),
                "r2_estimativa_ajustado": float(
                    1 - (1 - r2e[idx]) * (len(y) - 1)
                    / (len(y) - x.shape[1] - 1)),
            })
    if not melhores:
        raise ValueError("Nenhuma combinação válida de transformações.")
    return melhores, avaliadas


def desenho(x: np.ndarray, tipos_x) -> np.ndarray:
    """Matriz de regressores transformada, com constante."""
    colunas = [np.ones(len(x))]
    for j, tipo in enumerate(tipos_x):
        colunas.append(transformar(x[:, j], tipo))
    return np.column_stack(colunas)


def ajustar(y, x, tipo_y, tipos_x):
    """MQO final com erros-padrão, t, p e diagnósticos (numpy/scipy)."""
    n, k = x.shape
    p = k + 1
    X = desenho(x, tipos_x)
    yt = transformar(y, tipo_y)
    q, r = np.linalg.qr(X)
    beta = np.linalg.solve(r, q.T @ yt)
    ajustado = X @ beta
    residuo = yt - ajustado
    gl = n - p
    s2 = float(residuo @ residuo) / gl
    xtx_inv = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(xtx_inv) * s2)
    tval = beta / se
    pval = 2 * stats.t.sf(np.abs(tval), gl)
    sst = float(((yt - yt.mean()) ** 2).sum())
    r2 = 1 - float(residuo @ residuo) / sst
    r2a = 1 - (1 - r2) * (n - 1) / gl
    f_stat = (r2 / k) / ((1 - r2) / gl) if r2 < 1 else math.inf
    f_p = float(stats.f.sf(f_stat, k, gl))
    alavancagem = np.einsum("ni,ni->n", q, q)
    # Studentizado externo e Cook, fórmulas fechadas.
    s2_sem_i = (gl * s2 - residuo ** 2 / (1 - alavancagem)) / (gl - 1)
    studentizado = residuo / np.sqrt(
        np.maximum(s2_sem_i, 0) * (1 - alavancagem))
    cook = (residuo ** 2 / (p * s2)) * (
        alavancagem / (1 - alavancagem) ** 2)
    dw = float(np.sum(np.diff(residuo) ** 2) / np.sum(residuo ** 2))
    # Breusch-Pagan: n*R² da regressão auxiliar de e² em X.
    e2 = residuo ** 2
    beta_aux, *_ = np.linalg.lstsq(X, e2, rcond=None)
    aux_ajustado = X @ beta_aux
    r2_aux = 1 - float(((e2 - aux_ajustado) ** 2).sum()) / \
        float(((e2 - e2.mean()) ** 2).sum())
    bp_p = float(stats.chi2.sf(n * r2_aux, k))
    # VIF por variável.
    vif = []
    for j in range(1, p):
        outras = np.delete(X, j, axis=1)
        b, *_ = np.linalg.lstsq(outras, X[:, j], rcond=None)
        r2j = 1 - float(((X[:, j] - outras @ b) ** 2).sum()) / \
            float(((X[:, j] - X[:, j].mean()) ** 2).sum())
        vif.append(float(1 / (1 - r2j)) if r2j < 1 - 1e-12 else math.inf)
    return {
        "beta": beta, "se": se, "t": tval, "p": pval, "s": math.sqrt(s2),
        "gl": gl, "xtx_inv": xtx_inv, "r2": r2, "r2_ajustado": r2a,
        "f": f_stat, "f_p": f_p, "residuo": residuo,
        # Erro padronizado do artigo/laudo: resíduo / erro-padrão da
        # regressão (s). É o do histograma de aderência à normal;
        # difere do studentizado externo, usado no saneamento.
        "padronizado": residuo / math.sqrt(s2),
        "alavancagem": alavancagem,
        "studentizado": studentizado, "cook": cook,
        "diagnosticos": {
            "r2_ajustado": r2a, "f": f_stat, "f_p_valor": f_p,
            "shapiro_p": float(stats.shapiro(residuo).pvalue),
            "durbin_watson": dw, "breusch_pagan_p": bp_p,
            "vif_maximo": max(vif), "cook_maximo": float(cook.max()),
            "studentizado_maximo": float(np.abs(studentizado).max()),
            "alavancagem_maxima": float(alavancagem.max()),
        },
        "vif": vif,
    }


def estimar(ajuste, avaliando, tipo_y, tipos_x):
    """Valor, IC 80%, predição 95% e campo de arbítrio ±15%.

    O intervalo de confiança de 80% exigido na fundamentação pela
    NBR 14653-2 é o da média estimada no ponto do avaliando:
    margem = t(0,90; gl) * s * sqrt(x0' (X'X)^-1 x0), sem o termo
    "+1" do intervalo de predição, que soma a variância de uma
    observação nova e por isso é bem mais largo. É essa a conta da
    Tabela 2 do artigo IBAPE-GO (IC 80%: R$ 1.901,49 a
    R$ 2.113,37, amplitude 10,57%); o intervalo de predição de 80%
    do mesmo artigo vai de R$ 1.705,41 a R$ 2.356,35.
    Amplitude percentual = (máximo - mínimo) / estimado.
    """
    x0 = desenho(avaliando.reshape(1, -1), tipos_x)[0]
    media = float(x0 @ ajuste["beta"])
    alavancagem_x0 = float(x0 @ ajuste["xtx_inv"] @ x0)
    valor = float(inverter(media, tipo_y))

    def intervalo(nivel, predicao):
        var = ajuste["s"] ** 2 * (
            (1 if predicao else 0) + alavancagem_x0)
        margem = float(stats.t.ppf(
            (1 + nivel) / 2, ajuste["gl"])) * math.sqrt(var)
        inferior = float(inverter(media - margem, tipo_y))
        superior = float(inverter(media + margem, tipo_y))
        if inferior > superior:  # inversa inverte a ordem
            inferior, superior = superior, inferior
        return inferior, superior

    ic_inferior, ic_superior = intervalo(NIVEL_IC, predicao=False)
    pred80_inferior, pred80_superior = intervalo(
        NIVEL_IC, predicao=True)
    inferior, superior = intervalo(1 - ALFA, predicao=True)
    return {
        "valor_estimado": valor,
        "ic80_inferior": ic_inferior,
        "ic80_superior": ic_superior,
        "ic80_amplitude_percentual": (
            100.0 * (ic_superior - ic_inferior) / valor
            if valor else math.nan),
        "intervalo_predicao80_inferior": pred80_inferior,
        "intervalo_predicao80_superior": pred80_superior,
        "intervalo_predicao80_amplitude_percentual": (
            100.0 * (pred80_superior - pred80_inferior) / valor
            if valor else math.nan),
        "intervalo_predicao_inferior": inferior,
        "intervalo_predicao_superior": superior,
        "campo_arbitrio_inferior": valor * (1 - CAMPO_ARBITRIO),
        "campo_arbitrio_superior": valor * (1 + CAMPO_ARBITRIO),
    }


def bootstrap(y, x, avaliando, tipo_y, tipos_x):
    """Bootstrap percentil de pares, semente fixa, como no notebook."""
    rng = np.random.default_rng(SEMENTE)
    n = len(y)
    valores = []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        try:
            ajuste = ajustar(y[idx], x[idx], tipo_y, tipos_x)
            valores.append(
                estimar(ajuste, avaliando, tipo_y, tipos_x)["valor_estimado"])
        except (ValueError, ZeroDivisionError, FloatingPointError,
                np.linalg.LinAlgError):
            continue
    valores = np.array([v for v in valores if math.isfinite(v)])
    return {
        "replicacoes_validas": int(len(valores)),
        "media_bootstrap": float(valores.mean()),
        "ic_percentil_inferior": float(np.quantile(valores, ALFA / 2)),
        "ic_percentil_superior": float(np.quantile(valores, 1 - ALFA / 2)),
    }


LIMITE_CORRELACAO = 0.8


def correlacoes(y, x, nome_y, nomes_x, tipo_y, tipos_x):
    """Matrizes de correlação e de correlação parcial do modelo.

    Etapa clássica da análise de multicolinearidade no método
    linear (Tabelas 3 e 4 do artigo IBAPE-GO do autor): correlação
    de Pearson entre preço e variáveis, nas escalas transformadas
    do modelo escolhido, e correlação parcial entre as variáveis
    controlando todas as demais. Não é autocorrelação temporal:
    é a relação líquida entre duas variáveis, descontado o efeito
    linear das outras, obtida da inversa da matriz de correlação,
    r_parcial_ij = -P_ij / sqrt(P_ii * P_jj), com P = R^-1.

    |r| acima de 0,8 entre explicativas é o limiar usual de alerta
    de multicolinearidade adotado no artigo.
    """
    colunas = [transformar(y, tipo_y)]
    rotulos = [f"{nome_y} ({tipo_y})"]
    for j, tipo in enumerate(tipos_x):
        colunas.append(transformar(x[:, j], tipo))
        rotulos.append(f"{nomes_x[j]} ({tipo})")
    matriz_dados = np.column_stack(colunas)
    corr = np.corrcoef(matriz_dados, rowvar=False)
    corr = np.clip(np.nan_to_num(corr, nan=0.0), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    # Parcial só entre explicativas, controlando as demais
    # explicativas. Incluir o preço no controle induziria correlação
    # espúria entre explicativas (efeito colisor) e falsearia o
    # diagnóstico de multicolinearidade; é a leitura das Tabelas 3
    # e 4 do artigo, em que nenhuma correlação passa de 0,8.
    # Inversa (pseudo-inversa se singular, ex. variável constante
    # ou combinação perfeita); parcial normalizada da inversa.
    inversa = np.linalg.pinv(corr[1:, 1:])
    diag = np.diag(inversa)
    denominador = np.sqrt(np.outer(diag, diag))
    with np.errstate(divide="ignore", invalid="ignore"):
        parcial = -inversa / denominador
    parcial = np.clip(np.nan_to_num(parcial, nan=0.0), -1.0, 1.0)
    np.fill_diagonal(parcial, 1.0)
    rotulos_parcial = rotulos[1:]

    def maior_fora_diagonal(matriz, rot, so_explicativas=False):
        m = np.abs(matriz.copy())
        np.fill_diagonal(m, 0.0)
        if so_explicativas:
            m[0, :] = 0.0
            m[:, 0] = 0.0
        i, j = np.unravel_index(int(np.argmax(m)), m.shape)
        return {"valor": float(matriz[i, j]), "abs": float(m[i, j]),
                "par": [rot[i], rot[j]]}

    return {
        "rotulos": rotulos,
        "rotulos_parcial": rotulos_parcial,
        "escala": "variáveis transformadas do modelo escolhido",
        "limite_alerta": LIMITE_CORRELACAO,
        "correlacao": [[float(v) for v in linha] for linha in corr],
        "parcial": [[float(v) for v in linha] for linha in parcial],
        "maior_correlacao_explicativas": maior_fora_diagonal(
            corr, rotulos, so_explicativas=True),
        "maior_parcial_explicativas": maior_fora_diagonal(
            parcial, rotulos_parcial),
        "maior_correlacao_geral": maior_fora_diagonal(corr, rotulos),
        "maior_parcial_geral": maior_fora_diagonal(
            parcial, rotulos_parcial),
    }


def _chave(modelo):
    return (modelo["tipo_y"], tuple(modelo["tipos_x"]))


def _fmt(valor, casas=3):
    """Número em pt-BR, com vírgula decimal."""
    return f"{valor:.{casas}f}".replace(".", ",")


def _fmt_percentual(valor, casas=2):
    """Percentual enxuto: 0%, 0,04%, 0,0005% (sem zeros à toa)."""
    texto = f"{valor:.{casas}f}".rstrip("0").rstrip(".")
    if texto in ("", "-0"):
        texto = "0"
    return texto.replace(".", ",") + "%"


def _fmt_reais(valor):
    texto = f"{valor:,.2f}"
    return "R$ " + texto.replace(",", "X").replace(".", ",").replace("X", ".")


def _classe_correlacao(r):
    """Escala de Dantas (2012): fraca até 0,30; média até 0,70;
    forte até 0,90; fortíssima acima de 0,90."""
    a = abs(r)
    if a >= 1.0:
        return "perfeita"
    if a > 0.90:
        return "fortíssima"
    if a > 0.70:
        return "forte"
    if a > 0.30:
        return "média"
    if a > 0:
        return "fraca"
    return "nula"


def analise_textual(modelo, ajuste, estimativa, nomes_x):
    """Bloco de texto da análise, pronto para colar no laudo.

    Segue a redação clássica dos softwares de avaliação: Ra² da
    estimativa (escala original) e da regressão (linearização),
    R = raiz do R² da estimativa (correlação entre valor real e estimado), significâncias dos regressores
    (constante primeiro, como na tabela de coeficientes), teste F,
    intervalo de predição de 80% e campo de arbítrio de 15%.
    Significância é o p-valor em percentual; regressor é dito
    significante quando a significância não passa de 10%, teto
    usual de fundamentação na NBR 14653-2.
    """
    r = math.sqrt(max(modelo["r2_estimativa"], 0.0))
    significancias = [100.0 * float(p) for p in ajuste["p"]]
    termos = ["constante"] + list(nomes_x)
    # Maior significância entre as variáveis (sem a constante,
    # que não é variável do modelo).
    i_max = 1 + int(np.argmax(significancias[1:]))
    variavel_max = termos[i_max].replace("_", " ").upper()
    if all(s <= 10.0 for s in significancias[1:]):
        leitura_regressores = (
            "o que indica que todos os regressores são significantes.")
    else:
        nao = [termos[i].replace("_", " ").upper()
               for i in range(1, len(termos))
               if significancias[i] > 10.0]
        leitura_regressores = (
            "o que indica regressor(es) não significante(s) a 10%: "
            + ", ".join(nao) + ".")
    sig_f = 100.0 * ajuste["f_p"]
    if sig_f < 1.0:
        leitura_f = "com significância boa e menor que 1%"
    elif sig_f <= 5.0:
        leitura_f = "com significância menor que 5%"
    elif sig_f <= 10.0:
        leitura_f = "com significância menor que 10%"
    else:
        leitura_f = "com significância acima de 10%"
    lista_sig = "[" + ", ".join(
        _fmt_percentual(s) for s in significancias) + "]"
    return "\n".join([
        "ANÁLISE DE DETERMINAÇÃO E CORRELAÇÃO",
        "O coeficiente de determinação da estimativa ajustado é "
        f"Ra²= {_fmt(modelo['r2_estimativa_ajustado'])}",
        "O coeficiente de determinação da regressão ajustado é "
        f"Ra²= {_fmt(modelo['r2_ajustado'])}",
        f"O coeficiente de correlação da regressão é R={_fmt(r)}, "
        f"correlação {_classe_correlacao(r)}.",
        "TESTE DE HIPÓTESE DOS REGRESSORES",
        f"As significâncias dos regressores são, respectivamente "
        f"{lista_sig}, {leitura_regressores}",
        f"A maior significância do modelo é "
        f"{_fmt_percentual(significancias[i_max])} do regressor da "
        f"variável: {variavel_max}",
        "TESTE DE HIPÓTESE DA REGRESSÃO",
        f"O valor de F de Fisher-Snedecor é F= {_fmt(ajuste['f'])} "
        f"{leitura_f}, Significância = "
        f"{_fmt_percentual(sig_f, casas=4)}",
        "VALORES MÍNIMO E MÁXIMO NO INTERVALO DE PREDIÇÃO DE 80%",
        "A amplitude do intervalo de predição é "
        f"{_fmt(estimativa['intervalo_predicao80_amplitude_percentual'], 2)}%",
        "O valor mínimo do intervalo de predição é "
        f"{_fmt_reais(estimativa['intervalo_predicao80_inferior'])}",
        "O valor máximo do intervalo de predição é "
        f"{_fmt_reais(estimativa['intervalo_predicao80_superior'])}",
        "VALORES MÍNIMO E MÁXIMO NO INTERVALO DE ARBÍTRIO DE 15%",
        "O valor mínimo do campo de arbítrio é "
        f"{_fmt_reais(estimativa['campo_arbitrio_inferior'])}",
        "O valor máximo do campo de arbítrio é "
        f"{_fmt_reais(estimativa['campo_arbitrio_superior'])}",
    ])


def analisar_csv(texto: str, escolha: str = "") -> str:
    """CSV -> JSON. Sem escolha, padrão: maior R² da estimativa.

    A tabela traz a união dos 10 maiores R² da estimativa (escala
    original) com os 10 maiores R² da regressão (linearização),
    para o avaliador escolher com discricionariedade. `escolha` é
    JSON {"tipo_y": ..., "tipos_x": [...]} do modelo clicado.
    """
    nome_y, nomes_x, y, x, avaliando, ids, id_avaliando, numeracao = \
        ler_csv(texto)
    modelos, avaliadas = buscar(y, x)
    por_estimativa = sorted(
        modelos, key=lambda m: m["r2_estimativa"], reverse=True)
    por_regressao = sorted(
        modelos, key=lambda m: m["r2_regressao"], reverse=True)
    tabela = {}
    for criterio, lista in (("estimativa", por_estimativa),
                            ("regressao", por_regressao)):
        for posicao, modelo in enumerate(lista[:10], start=1):
            item = tabela.setdefault(_chave(modelo), dict(modelo))
            item.setdefault("criterios", []).append(criterio)
            item[f"posicao_{criterio}"] = posicao
    for item in tabela.values():
        ajuste_item = ajustar(y, x, item["tipo_y"], item["tipos_x"])
        item["valor_estimado"] = estimar(
            ajuste_item, avaliando, item["tipo_y"],
            item["tipos_x"])["valor_estimado"]
    tabela = sorted(tabela.values(),
                    key=lambda m: m["r2_estimativa"], reverse=True)
    if escolha:
        pedida = json.loads(escolha)
        chave = (pedida["tipo_y"], tuple(pedida["tipos_x"]))
        melhor = next((m for m in modelos if _chave(m) == chave), None)
        if melhor is None:
            raise ValueError("Modelo escolhido não está entre os válidos.")
        criterio_padrao = False
    else:
        melhor = por_estimativa[0]
        criterio_padrao = True
    ajuste = ajustar(y, x, melhor["tipo_y"], melhor["tipos_x"])
    estimativa = estimar(ajuste, avaliando, melhor["tipo_y"],
                         melhor["tipos_x"])
    boot = bootstrap(y, x, avaliando, melhor["tipo_y"], melhor["tipos_x"])
    n, k = x.shape
    sinalizados = []
    limite_cook = 4 / n
    for i in range(n):
        motivos = []
        if abs(ajuste["studentizado"][i]) > LIMITE_STUDENTIZADO:
            motivos.append(
                f"|studentizado| = {abs(ajuste['studentizado'][i]):.2f} "
                f"> {LIMITE_STUDENTIZADO}")
        if ajuste["cook"][i] > limite_cook:
            motivos.append(
                f"Cook = {ajuste['cook'][i]:.3f} > 4/n = {limite_cook:.3f}")
        if motivos:
            sinalizados.append({
                "dado": ids[i],
                "studentizado": float(ajuste["studentizado"][i]),
                "cook": float(ajuste["cook"][i]),
                "alavancagem": float(ajuste["alavancagem"][i]),
                "motivo": "; ".join(motivos),
            })
    # Dados dos gráficos do avaliador, desenhados em SVG na página.
    estimado_original = inverter(
        transformar(y, melhor["tipo_y"]) - ajuste["residuo"],
        melhor["tipo_y"])
    ordem = np.argsort(ajuste["studentizado"])
    quantis = (np.arange(1, n + 1) - 0.5) / n
    graficos = {
        "real": [float(v) for v in y],
        "estimado": [float(v) for v in estimado_original],
        "residuo_studentizado": [
            float(v) for v in ajuste["studentizado"]],
        "residuo_padronizado": [
            float(v) for v in ajuste["padronizado"]],
        "cook": [float(v) for v in ajuste["cook"]],
        "limite_cook": limite_cook,
        "sinalizados": [s["dado"] for s in sinalizados],
        "qq_teorico": [float(v) for v in stats.norm.ppf(quantis)],
        "qq_observado": [
            float(ajuste["studentizado"][i]) for i in ordem],
        "dados": list(ids),
        "qq_dados": [ids[i] for i in ordem],
    }
    # Aderência à normal pela distribuição de frequência, como na
    # Tabela 3 do artigo IBAPE-GO: leitura visual/tabular porque a
    # amostra pequena dificulta os testes formais de normalidade.
    padronizado = ajuste["padronizado"]
    normalidade_frequencia = []
    for limite, faixa_normal in ((1.0, (63.0, 73.0)),
                                 (1.64, (85.0, 95.0)),
                                 (1.96, (95.0, 100.0))):
        observado = 100.0 * float(np.mean(np.abs(padronizado) <= limite))
        normalidade_frequencia.append({
            "intervalo": f"[-{limite:.2f};+{limite:.2f}]".replace(".", ","),
            "curva_normal_min": faixa_normal[0],
            "curva_normal_max": faixa_normal[1],
            "observado_percentual": observado,
            "dentro_da_faixa": bool(
                faixa_normal[0] <= observado <= faixa_normal[1]),
        })
    resultado = {
        "n": n, "k": k, "nome_y": nome_y, "nomes_x": nomes_x,
        "ids": list(ids), "id_avaliando": id_avaliando,
        "numeracao": numeracao,
        "micronumerosidade_ok": bool(n >= 3 * (k + 1)),
        "combinacoes_avaliadas": avaliadas,
        "modelo": melhor,
        "criterio_padrao": criterio_padrao,
        "tabela_modelos": tabela,
        "top_estimativa": por_estimativa[:10],
        "top_regressao": por_regressao[:10],
        "coeficientes": [
            {"termo": termo, "coeficiente": float(ajuste["beta"][i]),
             "erro_padrao": float(ajuste["se"][i]),
             "t": float(ajuste["t"][i]), "p_valor": float(ajuste["p"][i])}
            for i, termo in enumerate(["constante"] + nomes_x)],
        "diagnosticos": ajuste["diagnosticos"],
        "vif": {nomes_x[j]: ajuste["vif"][j] for j in range(k)},
        "sinalizados": sinalizados,
        "estimativa": estimativa,
        "analise_textual": analise_textual(
            melhor, ajuste, estimativa, nomes_x),
        "bootstrap": boot,
        "graficos": graficos,
        "normalidade_frequencia": normalidade_frequencia,
        "padronizado_media": float(padronizado.mean()),
        "padronizado_desvio": float(padronizado.std(ddof=1)),
        "correlacoes": correlacoes(
            y, x, nome_y, nomes_x, melhor["tipo_y"], melhor["tipos_x"]),
    }
    return json.dumps(resultado, ensure_ascii=False)

if __name__ == "__main__" and "pyodide" not in sys.modules:
    print(analisar_csv(exemplo_csv()))

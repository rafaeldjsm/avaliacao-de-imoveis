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

# As 7 transformações do notebook original, na ordem dos expoentes
# de Box-Cox: -2, -1, -0,5, 0 (log), 0,5, 1 e 2.
TIPOS = ("inversa quadrada", "inversa", "inversa raiz", "log",
         "raiz", "identidade", "quadrada")
EXPOENTES = {"inversa quadrada": -2.0, "inversa": -1.0,
             "inversa raiz": -0.5, "log": 0.0, "raiz": 0.5,
             "identidade": 1.0, "quadrada": 2.0}
ROTULOS_TRANSFORMACAO = {
    "inversa quadrada": "1/x²", "inversa": "1/x",
    "inversa raiz": "1/√x", "log": "ln(x)", "raiz": "√x",
    "identidade": "x", "quadrada": "x²",
}
# Teto de combinações do notebook: acima de 7^5 modelos, amostra
# determinística de combinações (semente 1985, como no original).
MAX_MODELOS = 16807
ALFA = 0.05
NIVEL_IC = 0.80  # NBR 14653-2: IC de 80% da estimativa
CAMPO_ARBITRIO = 0.15
LIMITE_STUDENTIZADO = 2.5
N_BOOTSTRAP = 2000
SEMENTE = 42
TAMANHO_LOTE = 256


def transformar(v: np.ndarray, tipo: str) -> np.ndarray:
    """Aplica uma das 7 transformações do notebook.

    Validade como no original: coluna com zero exclui expoentes
    -2, -1, -0,5 e log; coluna com negativo exclui -0,5, log e
    0,5. Identidade e quadrada valem para qualquer sinal; raiz
    admite zero.
    """
    v = np.asarray(v, dtype=float)
    if tipo == "identidade":
        return v
    if tipo == "quadrada":
        return v ** 2
    if tipo == "raiz":
        if np.any(v < 0):
            raise ValueError("raiz exige valores não negativos")
        return np.sqrt(v)
    if np.any(v <= 0):
        raise ValueError(f"{tipo} exige valores positivos")
    if tipo == "log":
        return np.log(v)
    if tipo == "inversa":
        return 1.0 / v
    if tipo == "inversa raiz":
        return 1.0 / np.sqrt(v)
    if tipo == "inversa quadrada":
        return 1.0 / v ** 2
    raise ValueError(tipo)


def inverter(v, tipo: str):
    """Desfaz a transformação, voltando à escala original.

    Quadrada: inversa é a raiz do valor ajustado, que só existe
    para ajustado não negativo (fora disso, NaN e o modelo é
    descartado na busca, como o erro de transformada inversa do
    notebook).
    """
    v = np.asarray(v, dtype=float)
    if tipo == "identidade":
        return v
    if tipo == "log":
        return np.exp(v)
    if tipo == "raiz":
        return v ** 2
    if tipo == "quadrada":
        with np.errstate(invalid="ignore"):
            return np.sqrt(v)
    if tipo == "inversa":
        return 1.0 / v
    if tipo == "inversa raiz":
        return 1.0 / v ** 2
    if tipo == "inversa quadrada":
        with np.errstate(invalid="ignore", divide="ignore"):
            return 1.0 / np.sqrt(v)
    raise ValueError(tipo)


def _derivada_transformacao(v: float, tipo: str) -> float:
    """d(transformada)/d(original) no ponto v, para elasticidades."""
    if tipo == "identidade":
        return 1.0
    if tipo == "quadrada":
        return 2.0 * v
    if tipo == "raiz":
        return 0.5 / math.sqrt(v) if v > 0 else math.nan
    if tipo == "log":
        return 1.0 / v
    if tipo == "inversa":
        return -1.0 / v ** 2
    if tipo == "inversa raiz":
        return -0.5 * v ** -1.5
    if tipo == "inversa quadrada":
        return -2.0 * v ** -3
    raise ValueError(tipo)


def _derivada_inversa(vt: float, tipo: str) -> float:
    """d(original)/d(transformada) no ponto transformado vt."""
    if tipo == "identidade":
        return 1.0
    if tipo == "log":
        return math.exp(vt)
    if tipo == "raiz":
        return 2.0 * vt
    if tipo == "quadrada":
        return 0.5 / math.sqrt(vt) if vt > 0 else math.nan
    if tipo == "inversa":
        return -1.0 / vt ** 2
    if tipo == "inversa raiz":
        return -2.0 / vt ** 3
    if tipo == "inversa quadrada":
        return -0.5 * vt ** -1.5 if vt > 0 else math.nan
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
            "Máximo de 8 variáveis nesta versão (7 transformações por variável).")
    return cabecalho[0], cabecalho[1:], arr[:, 0], arr[:, 1:], \
        np.array(avaliando, dtype=float), ids, id_avaliando, numeracao


def _candidatas(matriz: np.ndarray, tipos):
    """Colunas transformadas (variáveis, tipos, n) e validade."""
    k, n = matriz.shape[1], matriz.shape[0]
    cand = np.zeros((k, len(tipos), n))
    valida = np.ones((k, len(tipos)), dtype=bool)
    for j in range(k):
        for t, tipo in enumerate(tipos):
            try:
                cand[j, t] = transformar(matriz[:, j], tipo)
            except ValueError:
                valida[j, t] = False
    return cand, valida


def _avaliar_lote(x_lote, y_lote, tipo_y, y_original, x0_lote, tipos):
    """MQO em lote via QR empilhado, métricas do notebook vetorizadas.

    Além dos dois R², calcula por modelo: pior significância dos
    regressores (psig, sem a constante), significância do F,
    valor estimado do avaliando e amplitude do IC de 80% — as
    colunas com que o notebook ordena e filtra os modelos.
    R² da regressão: escala transformada. R² da estimativa:
    preço real contra estimado, escala original. Sem PRESS.
    """
    modelos, n, p = x_lote.shape
    gl = n - p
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
    r2_ajustado = 1 - (1 - r2) * (n - 1) / gl
    sst_original = float(((y_original - y_original.mean()) ** 2).sum())
    r2_estimativa = np.empty(modelos)
    # Coeficientes e erros-padrão em lote: beta = R^-1 Q'y,
    # desfazendo a escala das colunas.
    # Pseudo-inversa: modelo singular no lote não derruba os demais;
    # ele é descartado depois pelo critério de regularidade.
    r_inv = np.linalg.pinv(r)
    beta_esc = np.einsum("mij,mj->mi", r_inv, proj)
    beta = beta_esc / escala[:, 0, :]
    diag_xtx_inv = np.einsum("mij,mij->mi", r_inv, r_inv) / escala[:, 0, :] ** 2
    s2 = sse / gl
    se = np.sqrt(np.maximum(diag_xtx_inv, 0) * s2[:, None])
    with np.errstate(divide="ignore", invalid="ignore"):
        tval = beta / se
    pval = 2 * stats.t.sf(np.abs(tval), gl)
    psig = pval[:, 1:].max(axis=1) if p > 1 else np.ones(modelos)
    with np.errstate(divide="ignore", invalid="ignore"):
        f_stat = (r2 / (p - 1)) / ((1 - r2) / gl)
    sig_f = stats.f.sf(f_stat, p - 1, gl)
    # Valor do avaliando e IC de 80% da média, por modelo.
    media_x0 = np.einsum("mi,mi->m", x0_lote, beta)
    x0_esc = x0_lote / escala[:, 0, :]
    w = np.einsum("mji,mj->mi", r_inv, x0_esc)
    alav_x0 = np.einsum("mi,mi->m", w, w)
    margem = float(stats.t.ppf(0.90, gl)) * np.sqrt(
        np.maximum(s2 * alav_x0, 0))
    valor = np.empty(modelos)
    amp_ic = np.empty(modelos)
    for t, tipo in enumerate(tipos):
        mascara = tipo_y == t
        if not mascara.any():
            continue
        estimado = inverter(ajustado[mascara], tipo)
        sse_original = np.einsum(
            "mn,mn->m", y_original - estimado, y_original - estimado)
        r2_estimativa[mascara] = 1 - sse_original / sst_original
        valor[mascara] = inverter(media_x0[mascara], tipo)
        inferior = inverter(media_x0[mascara] - margem[mascara], tipo)
        superior = inverter(media_x0[mascara] + margem[mascara], tipo)
        amp_ic[mascara] = (np.abs(superior - inferior)
                           / np.abs(valor[mascara]))
    return {"regular": regular, "r2": r2, "r2_ajustado": r2_ajustado,
            "r2_estimativa": r2_estimativa, "psig": psig,
            "sig_f": sig_f, "valor": valor, "amp_ic": amp_ic}


def buscar(y: np.ndarray, x: np.ndarray, avaliando: np.ndarray,
           tipos=TIPOS):
    """Busca vetorizada das 7 transformações; seleção por R².

    Retorna todos os modelos válidos com R² da estimativa, R² da
    regressão, pior significância, significância do F, valor e
    amplitude do IC de 80%. Acima de MAX_MODELOS combinações,
    amostra determinística como no notebook (semente 1985),
    sempre incluindo o modelo sem transformação.
    """
    n, k = x.shape
    tipos = tuple(tipos)
    cand_x, valida_x = _candidatas(x, tipos)
    cand_y, valida_y = _candidatas(y.reshape(-1, 1), tipos)
    cand_y, valida_y = cand_y[0], valida_y[0]
    cand_av, valida_av = _candidatas(avaliando.reshape(1, -1), tipos)
    cand_av = cand_av[:, :, 0]
    # Validade no avaliando, por variável e tipo.
    valida_av_x = np.ones((k, len(tipos)), dtype=bool)
    for j in range(k):
        for t, tipo in enumerate(tipos):
            try:
                transformar(avaliando[j:j + 1], tipo)
            except ValueError:
                valida_av_x[j, t] = False
    n_tipos = len(tipos)
    total = n_tipos ** (k + 1)
    exaustiva = total <= MAX_MODELOS
    if exaustiva:
        combos = np.arange(total)
    else:
        rng = np.random.default_rng(1985)
        extras = []
        if "identidade" in tipos:
            extras = [sum(tipos.index("identidade") * n_tipos ** i
                          for i in range(k + 1))]
        combos = np.unique(np.concatenate(
            [rng.integers(0, total, MAX_MODELOS), extras]))
    digitos = (combos[:, None]
               // n_tipos ** np.arange(k, -1, -1)) % n_tipos
    dig_x, dig_y = digitos[:, :k], digitos[:, k]
    valida_combo = (valida_x[np.arange(k)[None, :], dig_x].all(axis=1)
                    & valida_av_x[np.arange(k)[None, :], dig_x].all(axis=1)
                    & valida_y[dig_y])
    modelos = []
    for inicio in range(0, len(combos), TAMANHO_LOTE):
        fim = min(inicio + TAMANHO_LOTE, len(combos))
        dig = dig_x[inicio:fim]
        desenho_lote = np.empty((fim - inicio, n, k + 1))
        desenho_lote[:, :, 0] = 1.0
        x0_lote = np.empty((fim - inicio, k + 1))
        x0_lote[:, 0] = 1.0
        for j in range(k):
            desenho_lote[:, :, j + 1] = cand_x[j, dig[:, j], :]
            x0_lote[:, j + 1] = cand_av[j, dig[:, j]]
        y_lote = cand_y[dig_y[inicio:fim]]
        tipo_y = dig_y[inicio:fim]
        met = _avaliar_lote(desenho_lote, y_lote, tipo_y, y,
                            x0_lote, tipos)
        ok = (valida_combo[inicio:fim] & met["regular"]
              & np.isfinite(met["r2_estimativa"])
              & np.isfinite(met["r2"]) & np.isfinite(met["valor"])
              & (met["valor"] > 0))
        for idx in np.flatnonzero(ok):
            modelos.append({
                "tipo_y": tipos[tipo_y[idx]],
                "tipos_x": [tipos[d] for d in dig[idx]],
                "r2_regressao": float(met["r2"][idx]),
                "r2_ajustado": float(met["r2_ajustado"][idx]),
                "r2_estimativa": float(met["r2_estimativa"][idx]),
                "r2_estimativa_ajustado": float(
                    1 - (1 - met["r2_estimativa"][idx]) * (n - 1)
                    / (n - k - 1)),
                "pior_significancia": float(met["psig"][idx]),
                "significancia_f": float(met["sig_f"][idx]),
                "valor_estimado": float(met["valor"][idx]),
                "amplitude_ic80": float(met["amp_ic"][idx]),
            })
    if not modelos:
        raise ValueError("Nenhuma combinação válida de transformações.")
    # Notas do notebook: soma dos postos (significância, R² da
    # estimativa, amplitude); menor nota, melhor combinação.
    def postos(chave, reverso=False):
        ordem = sorted(range(len(modelos)),
                       key=lambda i: modelos[i][chave],
                       reverse=reverso)
        nota = [0] * len(modelos)
        for posicao, i in enumerate(ordem, start=1):
            nota[i] = posicao
        return nota

    nota_sig = postos("pior_significancia")
    nota_r2 = postos("r2_estimativa", reverso=True)
    nota_amp = postos("amplitude_ic80")
    for i, modelo in enumerate(modelos):
        modelo["nota_combinada"] = nota_sig[i] + nota_r2[i] + nota_amp[i]
        # Filtro do notebook com os limites padrão dele.
        modelo["atende_criterios_notebook"] = bool(
            modelo["r2_estimativa"] >= 0.6
            and modelo["pior_significancia"] <= 0.1
            and modelo["amplitude_ic80"] <= 0.3)
    return modelos, len(modelos), exaustiva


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
        # Amplitudes por lado, como o relatorio de referencia apresenta
        # (minimo e maximo com o desvio percentual de cada um).
        "ic80_amplitude_inferior_percentual": (
            100.0 * (valor - ic_inferior) / valor
            if valor else math.nan),
        "ic80_amplitude_superior_percentual": (
            100.0 * (ic_superior - valor) / valor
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


def bootstrap(y, x, avaliando, tipo_y, tipos_x, nomes_x=None):
    """Bootstrap percentil de pares, semente fixa, como no notebook.

    Além do IC percentil de 95%, traz o que o notebook detalha:
    mediana e quartis da distribuição empírica, IC de 80%
    bootstrap com amplitude, distribuição do R² da estimativa e
    dos coeficientes (mediana e IC de 80% de cada um).
    """
    rng = np.random.default_rng(SEMENTE)
    n = len(y)
    X = desenho(x, tipos_x)
    yt = transformar(y, tipo_y)
    x0 = desenho(avaliando.reshape(1, -1), tipos_x)[0]
    sst = float(((y - y.mean()) ** 2).sum())
    valores, r2s, betas = [], [], []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        try:
            beta, *_ = np.linalg.lstsq(X[idx], yt[idx], rcond=None)
            valor = float(inverter(x0 @ beta, tipo_y))
            estimado = inverter(X @ beta, tipo_y)
            r2e = 1 - float(((y - estimado) ** 2).sum()) / sst
        except (ValueError, ZeroDivisionError, FloatingPointError,
                np.linalg.LinAlgError):
            continue
        if math.isfinite(valor) and math.isfinite(r2e):
            valores.append(valor)
            r2s.append(r2e)
            betas.append(beta)
    valores = np.array(valores)
    r2s = np.array(r2s)
    betas = np.array(betas)
    mediana = float(np.median(valores))
    ic80_inf = float(np.quantile(valores, 0.10))
    ic80_sup = float(np.quantile(valores, 0.90))
    termos = ["constante"] + list(nomes_x or
                                  [f"x{j + 1}" for j in range(x.shape[1])])
    return {
        "replicacoes_validas": int(len(valores)),
        "media_bootstrap": float(valores.mean()),
        "mediana_bootstrap": mediana,
        "quartil1_bootstrap": float(np.quantile(valores, 0.25)),
        "quartil3_bootstrap": float(np.quantile(valores, 0.75)),
        "ic80_inferior": ic80_inf,
        "ic80_superior": ic80_sup,
        "ic80_amplitude_percentual": 100.0 * (ic80_sup - ic80_inf) / mediana,
        "ic_percentil_inferior": float(np.quantile(valores, ALFA / 2)),
        "ic_percentil_superior": float(np.quantile(valores, 1 - ALFA / 2)),
        "r2_estimativa_mediana": float(np.median(r2s)),
        "r2_estimativa_ic80": [float(np.quantile(r2s, 0.10)),
                               float(np.quantile(r2s, 0.90))],
        "coeficientes": [
            {"termo": termos[j],
             "mediana": float(np.median(betas[:, j])),
             "ic80_inferior": float(np.quantile(betas[:, j], 0.10)),
             "ic80_superior": float(np.quantile(betas[:, j], 0.90))}
            for j in range(betas.shape[1])],
        "valores": [float(v) for v in valores],
    }


def testes_normalidade(residuo_padronizado):
    """Bateria de normalidade do notebook sobre resíduos padronizados.

    Qui-quadrado (método do notebook), Shapiro-Wilk,
    D'Agostino-Pearson, Anderson-Darling, Kolmogorov-Smirnov e
    Jarque-Bera, com leitura a 5%. Amostra pequena: leitura de
    apoio, não veredito — a frequência/histograma continua sendo
    a leitura principal, como na norma.
    """
    r = np.asarray(residuo_padronizado, dtype=float)
    n = len(r)

    def leitura(p):
        return ("semelhante a gaussiana (não rejeita H0)" if p > 0.05
                else "não se assemelha a gaussiana (rejeita H0)")

    testes = []
    # Qui-quadrado como no notebook: histograma automático contra
    # frequências esperadas da normal ajustada (média e desvio).
    try:
        f_obs, bins = np.histogram(r, bins="auto")
        cdf = stats.norm.cdf(bins, loc=r.mean(), scale=r.std(ddof=1))
        f_exp = np.diff(cdf) * n
        f_exp = f_exp * n / f_exp.sum()
        estat, p = stats.chisquare(f_obs, f_exp=f_exp)
        testes.append({"teste": "Qui-quadrado", "estatistica": float(estat),
                       "p_valor": float(p), "leitura": leitura(p)})
    except Exception:
        pass
    estat, p = stats.shapiro(r)
    testes.append({"teste": "Shapiro-Wilk", "estatistica": float(estat),
                   "p_valor": float(p), "leitura": leitura(p)})
    if n >= 8:
        estat, p = stats.normaltest(r)
        testes.append({"teste": "D'Agostino-Pearson",
                       "estatistica": float(estat), "p_valor": float(p),
                       "leitura": leitura(p)})
    ad = stats.anderson(r, dist="norm")
    # Índice 2 = nível de 5% na tabela do scipy.
    critico = float(ad.critical_values[2])
    testes.append({
        "teste": "Anderson-Darling", "estatistica": float(ad.statistic),
        "p_valor": None, "valor_critico_5": critico,
        "leitura": ("semelhante a gaussiana (não rejeita H0)"
                    if ad.statistic < critico else
                    "não se assemelha a gaussiana (rejeita H0)")})
    estat, p = stats.kstest(r, "norm")
    testes.append({"teste": "Kolmogorov-Smirnov",
                   "estatistica": float(estat), "p_valor": float(p),
                   "leitura": leitura(p)})
    estat, p = stats.jarque_bera(r)
    testes.append({"teste": "Jarque-Bera", "estatistica": float(estat),
                   "p_valor": float(p), "leitura": leitura(p)})
    return testes


def pca_variaveis(x, nomes_x):
    """PCA das explicativas padronizadas, como no notebook.

    Autovalores da matriz de correlação, variância explicada,
    cargas (loadings) e variáveis relevantes: |carga| >= 0,8 nas
    componentes que acumulam até 80% da variância.
    """
    desvio = x.std(axis=0, ddof=1)
    validas = desvio > 0
    if validas.sum() < 2:
        return None
    z = (x[:, validas] - x[:, validas].mean(axis=0)) / desvio[validas]
    corr = np.corrcoef(z, rowvar=False)
    autovalores, autovetores = np.linalg.eigh(corr)
    ordem = np.argsort(autovalores)[::-1]
    autovalores = np.maximum(autovalores[ordem], 0)
    autovetores = autovetores[:, ordem]
    variancia = autovalores / autovalores.sum()
    cargas = autovetores * np.sqrt(autovalores)
    acumulado = np.cumsum(variancia)
    n_comp = int(np.argmax(acumulado >= 0.8)) + 1
    nomes = [nomes_x[j] for j in range(len(nomes_x)) if validas[j]]
    relevantes = [nomes[i] for i in range(len(nomes))
                  if np.any(np.abs(cargas[i, :n_comp]) >= 0.8)]
    return {
        "variaveis": nomes,
        "autovalores": [float(v) for v in autovalores],
        "variancia_percentual": [100.0 * float(v) for v in variancia],
        "variancia_acumulada_percentual":
            [100.0 * float(v) for v in acumulado],
        "cargas": [[float(v) for v in linha] for linha in cargas],
        "componentes_ate_80": n_comp,
        "variaveis_relevantes": relevantes,
    }


def equacao_estimativa(nome_y, nomes_x, tipo_y, tipos_x, beta):
    """Equação do modelo escolhido, como o notebook monta."""
    def forma(nome, tipo):
        return {"identidade": nome, "quadrada": f"{nome}²",
                "raiz": f"√{nome}", "log": f"ln({nome})",
                "inversa": f"1/{nome}", "inversa raiz": f"1/√{nome}",
                "inversa quadrada": f"1/{nome}²"}[tipo]

    termos = [f"{beta[0]:.6g}"]
    for j, tipo in enumerate(tipos_x):
        sinal = "+" if beta[j + 1] >= 0 else "-"
        termos.append(f"{sinal} {abs(beta[j + 1]):.6g}·"
                      f"{forma(nomes_x[j], tipo)}")
    return f"{forma(nome_y, tipo_y)} = " + " ".join(termos)


def elasticidades(avaliando, nomes_x, tipo_y, tipos_x, beta, valor):
    """Elasticidade de cada variável no ponto do avaliando.

    Exigida na análise do modelo para o Grau III (coerência e
    elasticidades em torno do ponto de estimação). Derivada pela
    regra da cadeia das transformações escolhidas.
    """
    x0t = desenho(avaliando.reshape(1, -1), tipos_x)[0]
    media_t = float(x0t @ beta)
    dy_dyt = _derivada_inversa(media_t, tipo_y)
    saida = []
    for j, tipo in enumerate(tipos_x):
        derivada = dy_dyt * beta[j + 1] * _derivada_transformacao(
            float(avaliando[j]), tipo)
        saida.append({
            "variavel": nomes_x[j],
            "derivada": float(derivada),
            "elasticidade": float(derivada * avaliando[j] / valor)
            if valor else math.nan,
        })
    return saida


def _sinal_derivada_transformacao(tipo: str, v: float) -> int:
    """Sinal de d(transformada)/d(original), mesmo onde a
    derivada explode (1/√x em zero) ou zera (x² em zero)."""
    if tipo in ("identidade", "raiz", "log"):
        return 1
    if tipo in ("inversa", "inversa raiz", "inversa quadrada"):
        return -1
    if tipo == "quadrada":
        return (v > 0) - (v < 0)
    raise ValueError(tipo)


def _sinal_derivada_inversa(tipo: str, vt: float) -> int:
    """Sinal de d(original)/d(transformada) no ponto ajustado."""
    if tipo in ("identidade", "log", "quadrada", "inversa quadrada"):
        return 1
    if tipo in ("inversa", "inversa raiz"):
        return -1
    if tipo == "raiz":
        return (vt > 0) - (vt < 0)
    raise ValueError(tipo)


# Expectativas de sinal declaradas pelo avaliador, por variável:
# o que ele espera que aconteça com a dependente quando a
# variável, como codificada, aumenta. "sem expectativa" (ou
# ausência) não gera leitura nenhuma.
EXPECTATIVAS_SINAL = {
    "sobe": 1, "positivo": 1, "+": 1, 1: 1,
    "desce": -1, "negativo": -1, "-": -1, -1: -1,
    "sem expectativa": 0, "": 0, 0: 0, None: 0,
}
LIMITE_SIGNIFICANCIA_SINAL = 0.10


def alertas_sinal_coeficiente(avaliando, nomes_x, nome_y, tipo_y,
                              tipos_x, ajuste, valor,
                              expectativas=None):
    """Coerência do sinal de cada variável com a hipótese declarada.

    A comparação é pelo efeito marginal no avaliando,
    dy/dx pela regra da cadeia das transformações, nunca pelo
    sinal cru do coeficiente: com 1/x ou 1/√x na variável (ou
    na dependente), o sinal do beta é o contrário do efeito no
    preço. O sinal do efeito é montado pelos sinais das
    derivadas, para continuar definido onde a derivada explode
    (1/√x com avaliando em zero, dicotômica) ou zera.

    Estados: coerente; incoerente significante (p-valor do
    regressor até 10%, teto usual de fundamentação), alerta
    forte; incoerente não significante, alerta fraco, porque
    o sinal pode ser ruído; sem expectativa declarada, sem
    leitura. Nada aqui bloqueia a modelagem, altera a seleção
    por R² ou a estimativa: é sinalização para o avaliador
    conferir a hipótese sobre o comportamento da variável
    (Anexo A, A.1.4) antes de adotar o modelo. Ao trocar a
    dependente entre valor total e unitário, as expectativas
    precisam ser revistas pelo avaliador: área tende a elevar
    o total e reduzir o unitário, e a ferramenta não inverte
    declaração nenhuma sozinha.
    """
    expectativas = expectativas or {}
    elast = elasticidades(avaliando, nomes_x, tipo_y, tipos_x,
                          ajuste["beta"], valor)
    x0t = desenho(avaliando.reshape(1, -1), tipos_x)[0]
    media_t = float(x0t @ ajuste["beta"])
    sinal_y = _sinal_derivada_inversa(tipo_y, media_t)
    saida = []
    for j, nome in enumerate(nomes_x):
        bruto = expectativas.get(nome, "sem expectativa")
        esperado = EXPECTATIVAS_SINAL.get(
            bruto.strip().lower() if isinstance(bruto, str)
            else bruto, 0)
        beta = float(ajuste["beta"][j + 1])
        sinal_beta = (beta > 0) - (beta < 0)
        sinal_efeito = (sinal_beta * sinal_y
                        * _sinal_derivada_transformacao(
                            tipos_x[j], float(avaliando[j])))
        p_valor = float(ajuste["p"][j + 1])
        significante = p_valor <= LIMITE_SIGNIFICANCIA_SINAL
        rotulo_esperado = {1: "sobe", -1: "desce",
                           0: "sem expectativa"}[esperado]
        rotulo_observado = {1: "positivo", -1: "negativo",
                            0: "nulo"}[sinal_efeito]
        if esperado == 0:
            estado, nivel = "sem_expectativa", "nenhum"
            mensagem = (f"{nome}: sem expectativa declarada; "
                        f"efeito marginal no avaliando "
                        f"{rotulo_observado}.")
        elif sinal_efeito == esperado:
            estado, nivel = "coerente", "nenhum"
            mensagem = (f"{nome}: coerente com a hipótese "
                        f"(esperado: {nome_y} {rotulo_esperado} "
                        f"quando {nome} aumenta; efeito marginal "
                        f"no avaliando {rotulo_observado}).")
        elif significante:
            estado, nivel = "incoerente_significante", "forte"
            mensagem = (
                f"Alerta de sinal: {nome} — esperado que o "
                f"aumento de {nome} faça {nome_y} "
                f"{rotulo_esperado}, mas o efeito marginal no "
                f"avaliando é {rotulo_observado} e o regressor "
                f"é significante (p = {_fmt_percentual(100 * p_valor)}). "
                "Sinal contraintuitivo: confira a hipótese "
                "sobre o comportamento da variável, a "
                "codificação e a multicolinearidade antes de "
                "adotar o modelo. O alerta não bloqueia a "
                "modelagem nem altera a estimativa.")
        else:
            estado, nivel = "incoerente_nao_significante", "fraco"
            mensagem = (
                f"Alerta fraco de sinal: {nome} — esperado que "
                f"o aumento de {nome} faça {nome_y} "
                f"{rotulo_esperado}, mas o efeito marginal no "
                f"avaliando é {rotulo_observado}; o regressor "
                f"não é significante a 10% (p = "
                f"{_fmt_percentual(100 * p_valor)}), então o "
                "sinal pode ser ruído. Confira a hipótese; o "
                "alerta não bloqueia a modelagem.")
        saida.append({
            "variavel": nome,
            "expectativa": rotulo_esperado,
            "sinal_esperado": esperado,
            "sinal_observado": rotulo_observado,
            "coeficiente": beta,
            "transformacao": tipos_x[j],
            "efeito_marginal": elast[j]["derivada"],
            "elasticidade": elast[j]["elasticidade"],
            "p_valor": p_valor,
            "significante_10": bool(significante),
            "estado": estado,
            "nivel_alerta": nivel,
            "alerta": nivel != "nenhum",
            "mensagem": mensagem,
        })
    return saida


def boxcox_continuo(y, x, avaliando, nomes_x):
    """Box-Cox contínuo do notebook: melhor R² e menor amplitude.

    Otimiza os expoentes de todas as variáveis e do preço em
    [-2, 2] (L-BFGS-B, partida em 1). Só com valores positivos;
    com dummy/zero, declara indisponível em vez de forçar.
    """
    if np.any(y <= 0) or np.any(x <= 0) or np.any(avaliando <= 0):
        return {"disponivel": False,
                "motivo": "exige preço, variáveis e avaliando positivos"}
    from scipy import optimize

    def transformar_exp(v, lam):
        return np.log(v) if abs(lam) < 1e-10 else v ** lam

    def inverter_exp(v, lam):
        if abs(lam) < 1e-10:
            return np.exp(v)
        with np.errstate(invalid="ignore"):
            return v ** (1.0 / lam)

    def ajustar_exp(lams):
        X = np.column_stack(
            [np.ones(len(y))]
            + [transformar_exp(x[:, j], lams[j])
               for j in range(x.shape[1])])
        yt = transformar_exp(y, lams[-1])
        beta, *_ = np.linalg.lstsq(X, yt, rcond=None)
        return X, yt, beta

    def objetivo_r2(lams):
        try:
            X, yt, beta = ajustar_exp(lams)
            estimado = inverter_exp(X @ beta, lams[-1])
            if not np.all(np.isfinite(estimado)):
                return 1e6
            sst = float(((y - y.mean()) ** 2).sum())
            return float(((y - estimado) ** 2).sum()) / sst
        except Exception:
            return 1e6

    def objetivo_amp(lams):
        try:
            X, yt, beta = ajustar_exp(lams)
            residuo = yt - X @ beta
            gl = len(y) - X.shape[1]
            s = math.sqrt(float(residuo @ residuo) / gl)
            x0 = np.array([1.0] + [transformar_exp(avaliando[j], lams[j])
                                   for j in range(x.shape[1])])
            alav = float(x0 @ np.linalg.pinv(X.T @ X) @ x0)
            margem = float(stats.t.ppf(0.90, gl)) * s * math.sqrt(alav)
            media = float(x0 @ beta)
            valor = float(inverter_exp(media, lams[-1]))
            inferior = float(inverter_exp(media - margem, lams[-1]))
            superior = float(inverter_exp(media + margem, lams[-1]))
            if not all(map(math.isfinite, [valor, inferior, superior])):
                return 1e6
            return abs(superior - inferior) / abs(valor)
        except Exception:
            return 1e6

    saida = {"disponivel": True}
    for chave, objetivo in (("melhor_r2", objetivo_r2),
                            ("menor_amplitude", objetivo_amp)):
        resultado = optimize.minimize(
            objetivo, np.ones(x.shape[1] + 1), method="L-BFGS-B",
            bounds=[(-2.0, 2.0)] * (x.shape[1] + 1))
        lams = [float(v) for v in resultado.x]
        saida[chave] = {
            "expoentes": dict(zip(list(nomes_x) + ["preço"], lams)),
            "r2_estimativa": float(1 - objetivo_r2(lams)),
            "amplitude_ic80": float(objetivo_amp(lams)),
        }
    return saida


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


def declaracao_estimador(tipo_y):
    """Declara qual estimador de tendência central foi adotado.

    Com a dependente transformada, a retransformação direta
    preserva quantis e entrega a mediana condicional (sob erro
    simétrico na escala modelada); a média condicional exigiria
    correção. Sem transformação, sob resíduos simétricos, média
    e mediana coincidem. A NBR 14653-2 fala em estimativa de
    tendência central sem escolher entre média, mediana e moda:
    declarar o estimador é transparência estatística, não
    exigência literal da norma.
    """
    if tipo_y == "identidade":
        return ("Estimativa de tendência central do modelo sem "
                "transformação da dependente: sob a hipótese de "
                "resíduos simétricos, média e mediana condicionais "
                "coincidem. A NBR 14653-2 fala em estimativa de "
                "tendência central sem escolher entre média, "
                "mediana e moda; esta declaração é transparência "
                "estatística, não exigência literal da norma.")
    return ("Estimativa de tendência central correspondente à "
            "mediana condicional, obtida pela retransformação "
            "direta da variável dependente transformada "
            f"({tipo_y}). A NBR 14653-2 fala em estimativa de "
            "tendência central sem escolher entre média, mediana "
            "e moda; esta declaração é transparência estatística, "
            "não exigência literal da norma.")


def analise_textual(modelo, ajuste, estimativa, nomes_x,
                    r_estimativa=None, n=None, alertas_sinal=None,
                    justificativa_sinal=""):
    """Bloco de texto da análise, pronto para colar no laudo.

    Segue a redação clássica dos softwares de avaliação: Ra² da
    estimativa (escala original) e da regressão (linearização),
    R da estimativa (correlação entre valor real e estimado,
    como no notebook), significâncias dos regressores
    (constante primeiro, como na tabela de coeficientes), teste F,
    intervalo de predição de 80% e campo de arbítrio de 15%.
    Significância é o p-valor em percentual; regressor é dito
    significante quando a significância não passa de 10%, teto
    usual de fundamentação na NBR 14653-2.
    """
    r = (r_estimativa if r_estimativa is not None
         else math.sqrt(max(modelo["r2_estimativa"], 0.0)))

    def classe_r2(v):
        if v < 0.6:
            return ", valor muito baixo"
        if v < 0.8:
            return ", valor aceitável"
        if v < 0.9:
            return ", valor bom"
        return ", valor ótimo"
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
    # Hipóteses de sinal declaradas pelo avaliador: só entram no
    # texto quando alguma foi declarada, para o bloco clássico
    # ficar intacto nas rodadas sem declaração.
    declarados = [a for a in (alertas_sinal or [])
                  if a["sinal_esperado"] != 0]
    bloco_sinal = []
    if declarados:
        bloco_sinal = ["HIPÓTESES DE SINAL DOS COEFICIENTES"]
        for a in declarados:
            bloco_sinal.append(
                f"{a['variavel']}: esperado {a['expectativa']}; "
                f"efeito marginal no avaliando "
                f"{a['sinal_observado']}; significância "
                f"{_fmt_percentual(100 * a['p_valor'])}; "
                f"{a['estado'].replace('_', ' ')}.")
        incoerentes = [a for a in declarados if a["alerta"]]
        if incoerentes:
            bloco_sinal.append(
                "Divergência de sinal registrada, sem bloqueio "
                "da modelagem: "
                + (justificativa_sinal.strip()
                   or "sem justificativa registrada pelo "
                      "avaliador nesta rodada."))
        else:
            bloco_sinal.append(
                "Sinais coerentes com as hipóteses declaradas.")
    return "\n".join([
        "ANÁLISE DE DETERMINAÇÃO E CORRELAÇÃO",
        "O coeficiente de determinação da estimativa é "
        f"R²={_fmt(modelo['r2_estimativa'])}"
        f"{classe_r2(modelo['r2_estimativa'])}",
        "O coeficiente de determinação da regressão é "
        f"R²={_fmt(modelo['r2_regressao'])}"
        f"{classe_r2(modelo['r2_regressao'])}.",
        f"{ajuste['gl']} graus de liberdade do erro",
        f"{(n - 1) if n else ajuste['gl']} graus de liberdade "
        "da regressão",
        "O coeficiente de determinação da estimativa ajustado é "
        f"Ra²= {_fmt(modelo['r2_estimativa_ajustado'])}",
        "O coeficiente de determinação da regressão ajustado é "
        f"Ra²= {_fmt(modelo['r2_ajustado'])}",
        f"O coeficiente de correlação da estimativa é R={_fmt(r)}, "
        f"correlação {_classe_correlacao(r)}.",
        "Coeficiente de correlação da regressão (raiz do R² da "
        f"regressão) R={_fmt(math.sqrt(max(modelo['r2_regressao'], 0.0)))}; "
        "da estimativa pela raiz do R² da estimativa "
        f"R={_fmt(math.sqrt(max(modelo['r2_estimativa'], 0.0)))} "
        "(leitura dos relatórios clássicos; o R da estimativa "
        "acima é a correlação entre valor real e estimado).",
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
        *bloco_sinal,
        "VALOR ESTIMADO E INTERVALO DE CONFIANÇA DE 80%",
        "O valor estimado do imóvel pelo modelo é "
        f"{_fmt_reais(estimativa['valor_estimado'])}",
        declaracao_estimador(modelo["tipo_y"]),
        "O valor mínimo estimado no intervalo de confiança de 80% é "
        f"{_fmt_reais(estimativa['ic80_inferior'])}",
        "O valor máximo estimado no intervalo de confiança de 80% é "
        f"{_fmt_reais(estimativa['ic80_superior'])}",
        "A amplitude do intervalo de confiança da estimativa é "
        f"{_fmt(estimativa['ic80_amplitude_percentual'], 2)}%",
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


def trava_qualitativa(x, avaliando, nomes_x):
    """Trava de dicotômica e código alocado fora da amostra.

    Anexo A da NBR 14653-2:2011: nas variáveis dicotômicas são
    vedadas a extrapolação e a interpolação (A.5) e nos códigos
    alocados é vedada a extrapolação (A.6). Amostra só de ofertas
    com avaliando transação, ou avaliando num código intermediário
    inexistente na escala (2,5 numa escala 1/2/3), torna o modelo
    inservível para esse avaliando: não é extrapolação enquadrável
    na Tabela 1, é ausência da característica na amostra.

    Detecção, declarada porque a ferramenta não recebe o tipo de
    cada variável: dicotômica é a variável com valores amostrais
    apenas em {0, 1} (inclusive um único valor, caso em que a
    micronumerosidade nem detecta problema); código alocado é a
    variável com valores amostrais inteiros de 1 a 10, escala de
    naturais consecutivos a partir de 1 como manda o A.6. Posição
    da escala ausente na amostra não trava (o A.6 não exige dados
    em cada posição); trava o avaliando fracionário entre posições
    ou fora do intervalo da escala. Variável quantitativa discreta
    com a mesma cara (quartos, vagas) pode gerar falso positivo:
    o avaliador desativa a trava nas opções, e a desativação fica
    registrada no resultado e no relatório.
    """
    violacoes = []
    for j, nome in enumerate(nomes_x):
        valores = sorted(set(float(v) for v in x[:, j]))
        av = float(avaliando[j])
        if set(valores) <= {0.0, 1.0}:
            if all(abs(av - v) > 1e-9 for v in valores):
                violacoes.append({
                    "variavel": nome, "tipo": "dicotômica",
                    "valor_avaliando": av,
                    "valores_amostra": valores,
                    "fundamento": "Anexo A, A.5: vedadas a "
                    "extrapolação e a interpolação em variável "
                    "dicotômica"})
        elif all(v == int(v) for v in valores) and \
                1 <= valores[0] and valores[-1] <= 10:
            fracionario = abs(av - round(av)) > 1e-9
            if fracionario or av < valores[0] or av > valores[-1]:
                violacoes.append({
                    "variavel": nome, "tipo": "código alocado",
                    "valor_avaliando": av,
                    "valores_amostra": valores,
                    "fundamento": "Anexo A, A.6: vedada a "
                    "extrapolação em variável expressa por "
                    "código alocado"})
    return violacoes


def enquadramento_nbr(n, k, ajuste, estimativa, x, avaliando,
                      tipo_y, tipos_x, nomes_x, declarados=None,
                      trava=None):
    """Enquadramento NBR 14653-2:2011, Tabelas 1, 2 e 5 (regressão).

    Itens 1 (caracterização do avaliando) e 3 (identificação dos
    dados) não são calculáveis: vêm declarados pelo avaliador em
    `declarados` ({item1, item3} em 1..3; padrão II). Os demais são
    calculados: 2 quantidade de dados, 4 extrapolação (com a
    variação da estimativa na fronteira amostral), 5 significância
    dos regressores e 6 significância do modelo (F). Pontos por
    item: III=3, II=2, I=1, abaixo de I=0. Fundamentação (Tabela 2):
    III exige 16 pontos, itens 2, 4, 5 e 6 no III e demais ao menos
    no II; II exige 10 pontos, itens 2, 4, 5 e 6 ao menos no II e
    demais ao menos no I; I exige 6 pontos e todos ao menos no I.
    Precisão (Tabela 5): amplitude do IC de 80% até 30/40/50%.
    """
    declarados = declarados or {}
    def declarado(chave):
        try:
            return min(3, max(1, int(declarados.get(chave, 2))))
        except (TypeError, ValueError):
            return 2
    itens = []
    def item(numero, descricao, grau, detalhe):
        itens.append({"item": numero, "descricao": descricao,
                      "grau": grau, "pontos": grau,
                      "detalhe": detalhe})
    item(1, "Caracterização do imóvel avaliando", declarado("item1"),
         "declarado pelo avaliador")
    limites_n = {3: 6 * (k + 1), 2: 4 * (k + 1), 1: 3 * (k + 1)}
    grau2 = next((g for g in (3, 2, 1) if n >= limites_n[g]), 0)
    item(2, "Quantidade mínima de dados efetivamente utilizados",
         grau2, f"n = {n}, k = {k}; III exige {limites_n[3]}, "
         f"II exige {limites_n[2]}, I exige {limites_n[1]}")
    item(3, "Identificação dos dados de mercado", declarado("item3"),
         "declarado pelo avaliador")
    fora = [j for j in range(k)
            if avaliando[j] < x[:, j].min() or avaliando[j] > x[:, j].max()]
    if trava:
        # Dicotômica/código alocado fora da amostra não é
        # extrapolação da Tabela 1: item 4 sem grau, modelo
        # inservível para este avaliando (Anexo A, A.5/A.6).
        detalhe = "; ".join(
            f"{v['variavel']} ({v['tipo']}) com valor "
            f"{_fmt(v['valor_avaliando'], 2)} do avaliando fora do "
            f"conjunto amostral "
            f"{{{', '.join(_fmt(s, 2) for s in v['valores_amostra'])}}}"
            for v in trava)
        item(4, "Extrapolação", 0,
             detalhe + "; modelo inservível para este avaliando")
    elif not fora:
        item(4, "Extrapolação", 3,
             "avaliando dentro dos limites amostrais em todas as variáveis")
    else:
        valor = estimativa["valor_estimado"]
        variacoes, dentro_medidas = {}, True
        for j in fora:
            fronteira = np.array(avaliando, dtype=float)
            fronteira[j] = min(max(avaliando[j], x[:, j].min()),
                               x[:, j].max())
            v_f = estimar(ajuste, fronteira, tipo_y,
                          tipos_x)["valor_estimado"]
            variacoes[nomes_x[j]] = (100.0 * abs(valor - v_f) / abs(v_f)
                                     if v_f else float("inf"))
            if x[:, j].min() > 0 and not (
                    x[:, j].min() / 2 <= avaliando[j]
                    <= 2 * x[:, j].max()):
                dentro_medidas = False
        todas = np.array(avaliando, dtype=float)
        for j in fora:
            todas[j] = min(max(avaliando[j], x[:, j].min()),
                           x[:, j].max())
        v_t = estimar(ajuste, todas, tipo_y, tipos_x)["valor_estimado"]
        var_simultanea = (100.0 * abs(valor - v_t) / abs(v_t)
                          if v_t else float("inf"))
        detalhe = ("extrapola " + ", ".join(
            f"{nome} ({var:.2f}% na fronteira)".replace(".", ",")
            for nome, var in variacoes.items())
            + f"; simultânea {var_simultanea:.2f}%".replace(".", ","))
        if len(fora) == 1 and dentro_medidas and \
                max(variacoes.values()) <= 15:
            grau4 = 2
        elif dentro_medidas and max(variacoes.values()) <= 20 and \
                var_simultanea <= 20:
            grau4 = 1
        else:
            grau4 = 0
        item(4, "Extrapolação", grau4, detalhe)
    pior_p = float(np.max(ajuste["p"][1:])) if k else 1.0
    grau5 = 3 if pior_p <= 0.10 else 2 if pior_p <= 0.20 else \
        1 if pior_p <= 0.30 else 0
    item(5, "Significância dos regressores (teste t bicaudal)", grau5,
         f"pior significância {100 * pior_p:.2f}%".replace(".", ",")
         + "; III até 10%, II até 20%, I até 30%")
    f_p = float(ajuste["f_p"])
    grau6 = 3 if f_p <= 0.01 else 2 if f_p <= 0.02 else \
        1 if f_p <= 0.05 else 0
    item(6, "Significância do modelo (teste F)", grau6,
         f"significância de F {100 * f_p:.4f}%".replace(".", ",")
         + "; III até 1%, II até 2%, I até 5%")
    pontos = sum(i["pontos"] for i in itens)
    graus = {i["item"]: i["grau"] for i in itens}
    obrigatorios = [graus[i] for i in (2, 4, 5, 6)]
    demais = [graus[i] for i in (1, 3)]
    if pontos >= 16 and min(obrigatorios) == 3 and min(demais) >= 2:
        fundamentacao = "III"
    elif pontos >= 10 and min(obrigatorios) >= 2 and min(demais) >= 1:
        fundamentacao = "II"
    elif pontos >= 6 and min(graus.values()) >= 1:
        fundamentacao = "I"
    else:
        fundamentacao = "sem enquadramento"
    amplitude = estimativa["ic80_amplitude_percentual"]
    precisao = ("III" if amplitude <= 30 else "II" if amplitude <= 40
                else "I" if amplitude <= 50 else "sem enquadramento")
    return {"itens": itens, "pontos": pontos,
            "grau_fundamentacao": fundamentacao,
            "grau_precisao": precisao,
            "amplitude_ic80_percentual": amplitude}


def relatorio_texto(r):
    """Relatório da regressão em texto, pronto para o laudo.

    Reúne modelo, equação, estimativa e intervalos, análise textual,
    enquadramento NBR 14653-2, coeficientes, diagnósticos e dados
    sinalizados. É o mesmo conteúdo dos downloads em Word e PDF.
    """
    e, m, enq = r["estimativa"], r["modelo"], r["enquadramento"]
    linhas = [
        "RELATÓRIO DE REGRESSÃO LINEAR — MÉTODO COMPARATIVO DIRETO",
        "DE DADOS DE MERCADO COM INFERÊNCIA ESTATÍSTICA",
        "",
        f"Dados efetivamente utilizados: {r['n']} "
        f"(variáveis: {', '.join(r['nomes_x'])}; "
        f"variável dependente: {r['nome_y']}).",
    ]
    if r["excluidos"]:
        linhas.append("Dados retirados no saneamento, por decisão "
                      "registrada do avaliador: "
                      + ", ".join(r["excluidos"]) + ".")
    if r.get("trava_qualitativa"):
        linhas += ["", "TRAVA QUALITATIVA — MODELO INSERVÍVEL "
                   "PARA ESTE AVALIANDO"]
        for v in r["trava_qualitativa"]:
            linhas.append(
                f"A variável {v['variavel']} ({v['tipo']}) tem "
                f"valor {_fmt(v['valor_avaliando'], 2)} no "
                f"avaliando, fora do conjunto amostral "
                f"{{{', '.join(_fmt(s, 2) for s in v['valores_amostra'])}}}. "
                f"{v['fundamento']}. A estimativa abaixo não é "
                "apresentada: o modelo não serve para este "
                "avaliando, e o item 4 do enquadramento fica sem "
                "grau.")
    elif r.get("trava_desativada"):
        linhas += ["", "Trava qualitativa (dicotômica/código "
                   "alocado, Anexo A A.5/A.6) desativada pelo "
                   "avaliador nesta rodada, por decisão registrada."]
    linhas += [
        "",
        "MODELO ADOTADO",
        f"Transformações: {r['nome_y']} em {m['tipo_y']}; " + "; ".join(
            f"{nome} em {tipo}" for nome, tipo in
            zip(r["nomes_x"], m["tipos_x"])) + ".",
        f"Equação: {r['equacao']}",
    ]
    if r.get("trava_qualitativa"):
        linhas += [
            "",
            "ESTIMATIVA DO AVALIANDO",
            "Não apresentada: trava qualitativa ativa (ver acima). "
            "Os diagnósticos e o enquadramento a seguir descrevem "
            "o ajuste na amostra, sem valor para o avaliando.",
            "",
            "ENQUADRAMENTO — NBR 14653-2:2011 (TABELAS 1, 2 E 5)",
        ]
    else:
        linhas += [
        "",
        "ESTIMATIVA DO AVALIANDO",
        f"Valor estimado: {_fmt_reais(e['valor_estimado'])}",
        declaracao_estimador(m["tipo_y"]),
        f"Intervalo de confiança de 80%: {_fmt_reais(e['ic80_inferior'])} a "
        f"{_fmt_reais(e['ic80_superior'])} "
        f"(amplitude {_fmt_percentual(e['ic80_amplitude_percentual'])})",
        f"Intervalo de predição de 80%: "
        f"{_fmt_reais(e['intervalo_predicao80_inferior'])} a "
        f"{_fmt_reais(e['intervalo_predicao80_superior'])} "
        f"(amplitude {_fmt_percentual(e['intervalo_predicao80_amplitude_percentual'])})",
        f"Campo de arbítrio (±15%): {_fmt_reais(e['campo_arbitrio_inferior'])} "
        f"a {_fmt_reais(e['campo_arbitrio_superior'])}",
        f"Bootstrap (mediana e IC de 80%): "
        f"{_fmt_reais(r['bootstrap']['mediana_bootstrap'])}; "
        f"{_fmt_reais(r['bootstrap']['ic80_inferior'])} a "
        f"{_fmt_reais(r['bootstrap']['ic80_superior'])} "
        f"({r['bootstrap']['replicacoes_validas']} reamostras, "
        "semente fixa)",
        "",
        r["analise_textual"],
        "",
        "ENQUADRAMENTO — NBR 14653-2:2011 (TABELAS 1, 2 E 5)",
        ]
    romanos = {3: "III", 2: "II", 1: "I", 0: "abaixo de I"}
    for i in enq["itens"]:
        linhas.append(
            f"Item {i['item']} — {i['descricao']}: grau "
            f"{romanos[i['grau']]} ({i['pontos']} ponto(s)); "
            f"{i['detalhe']}.")
    linhas += [
        f"Pontuação total: {enq['pontos']} pontos.",
        f"Grau de fundamentação: {enq['grau_fundamentacao']}.",
        f"Grau de precisão: {enq['grau_precisao']} "
        f"(amplitude do IC de 80% de "
        f"{_fmt_percentual(enq['amplitude_ic80_percentual'])}).",
        "Os itens 1 e 3 são declarados pelo avaliador; os demais são "
        "calculados pela ferramenta.",
    ]
    declarados_sinal = [a for a in r.get("alertas_sinal", [])
                        if a["sinal_esperado"] != 0]
    if declarados_sinal:
        linhas += ["", "HIPÓTESES DE SINAL DOS COEFICIENTES "
                   "(efeito marginal no avaliando, não o sinal "
                   "cru do coeficiente)"]
        for a in declarados_sinal:
            linhas.append(
                f"{a['variavel']}: esperado {a['expectativa']}; "
                f"efeito marginal {a['sinal_observado']}; "
                f"coeficiente {_fmt(a['coeficiente'], 6)} em "
                f"{a['transformacao']}; significância "
                f"{_fmt_percentual(100 * a['p_valor'])}; "
                f"{a['estado'].replace('_', ' ')}.")
        if any(a["alerta"] for a in declarados_sinal):
            linhas.append(
                "Divergência de sinal registrada, sem bloqueio "
                "da modelagem nem alteração da estimativa: "
                + ((r.get("justificativa_sinal") or "").strip()
                   or "sem justificativa registrada pelo "
                      "avaliador nesta rodada."))
    linhas += [
        "",
        "COEFICIENTES",
    ]
    for c in r["coeficientes"]:
        linhas.append(
            f"{c['termo']}: coeficiente {_fmt(c['coeficiente'], 6)}; "
            f"erro padrão {_fmt(c['erro_padrao'], 6)}; "
            f"t {_fmt(c['t'], 3)}; significância "
            f"{_fmt_percentual(100 * c['p_valor'])}.")
    d = r["diagnosticos"]
    linhas += [
        "",
        "DIAGNÓSTICOS",
        f"R² da regressão ajustado: {_fmt(d['r2_ajustado'], 4)}; "
        f"F: {_fmt(d['f'], 3)}; Shapiro-Wilk (p): "
        f"{_fmt_percentual(100 * d['shapiro_p'])}; Durbin-Watson: "
        f"{_fmt(d['durbin_watson'], 3)}; Breusch-Pagan (p): "
        f"{_fmt_percentual(100 * d['breusch_pagan_p'])}; VIF máximo: "
        f"{_fmt(d['vif_maximo'], 3)}; Cook máximo: "
        f"{_fmt(d['cook_maximo'], 4)}.",
        "Normalidade por frequência: " + "; ".join(
            f"{f['intervalo']} com "
            f"{_fmt_percentual(f['observado_percentual'])} dos resíduos"
            for f in r["normalidade_frequencia"]) + ".",
    ]
    linhas += ["", "ESTATÍSTICAS DESCRITIVAS (dados utilizados)"]
    for dsc in r.get("descritivas", []):
        linhas.append(
            f"{dsc['variavel']} ({dsc['papel']}): mínimo "
            f"{_fmt(dsc['minimo'], 2)}; máximo {_fmt(dsc['maximo'], 2)}; "
            f"amplitude {_fmt(dsc['amplitude'], 2)}; média "
            f"{_fmt(dsc['media'], 2)}.")
    if r.get("anova"):
        a = r["anova"]
        linhas += ["", f"ANÁLISE DA VARIÂNCIA (escala: {a['escala']})"]
        for rotulo, chave in (("Explicada", "explicada"),
                              ("Não explicada", "nao_explicada"),
                              ("Total", "total")):
            parte = a[chave]
            qm = (_fmt(parte["quadrado_medio"], 6)
                  if parte["quadrado_medio"] is not None else "—")
            linhas.append(
                f"{rotulo}: soma de quadrados "
                f"{parte['soma_quadrados']:.6g}; graus de liberdade "
                f"{parte['graus_liberdade']}; quadrado médio {qm}.")
        linhas.append(
            f"F = {_fmt(a['f'], 3)}; significância do modelo "
            f"{_fmt_percentual(a['significancia_percentual'], 4)}.")
    if r.get("micronumerosidade"):
        micro = r["micronumerosidade"]
        linhas += ["", "MICRONUMEROSIDADE",
                   f"n = {micro['n']} dados, k = {micro['k']} variáveis; "
                   f"mínimo geral 3(k+1) = {micro['n_minimo_geral']}: "
                   f"{'atendida' if micro['atendida_geral'] else 'NÃO atendida'}."]
        for dic in micro["dicotomicas"]:
            contagens = ", ".join(
                f"{valor}: {qtd} dado(s)"
                for valor, qtd in dic["contagens"].items())
            linhas.append(
                f"Dicotômica {dic['variavel']}: {contagens}; menor "
                f"contagem {dic['menor_contagem']} (mínimo de "
                f"{dic['minimo_mesma_caracteristica']} dados de mesma "
                f"característica): "
                f"{'atendida' if dic['atendida'] else 'NÃO atendida'}.")
    if r.get("estimativa_fronteira") and not r.get("trava_qualitativa"):
        ef = r["estimativa_fronteira"]
        linhas += [
            "", "EXTRAPOLAÇÃO E VALOR NA FRONTEIRA AMOSTRAL",
            "O avaliando extrapola a faixa amostral; a estimativa "
            "principal é no ponto do avaliando. Com as variáveis "
            "truncadas nos limites da amostra, o valor seria "
            f"{_fmt_reais(ef['valor_estimado'])}, IC de 80% de "
            f"{_fmt_reais(ef['ic80_inferior'])} a "
            f"{_fmt_reais(ef['ic80_superior'])} (amplitude "
            f"{_fmt_percentual(ef['ic80_amplitude_percentual'])})."]
    if r["sinalizados"]:
        linhas += ["", "DADOS SINALIZADOS PARA SANEAMENTO "
                   "(decisão do avaliador, nada retirado "
                   "automaticamente)"]
        for s_ in r["sinalizados"]:
            linhas.append(f"Dado {s_['dado']}: {s_['motivo']}.")
    linhas += [
        "",
        "Ferramenta RegLin (código aberto, licença MIT). Os cálculos "
        "rodam no navegador do avaliador e não substituem o seu "
        "juízo nem a sua responsabilidade técnica.",
    ]
    return "\n".join(linhas)



def analisar_csv(texto: str, escolha: str = "",
                 opcoes: str = "") -> str:
    """CSV -> JSON. Sem escolha, padrão: maior R² da estimativa.

    A tabela traz a união dos 10 maiores R² da estimativa (escala
    original) com os 10 maiores R² da regressão (linearização),
    para o avaliador escolher com discricionariedade. `escolha` é
    JSON {"tipo_y": ..., "tipos_x": [...]} do modelo clicado.
    `opcoes` é JSON {"excluir": [ids], "tipos": [...]}, espelhando
    os checkboxes do notebook: dados retirados no saneamento e
    transformações permitidas. Nada é excluído sem o avaliador
    indicar o identificador.
    """
    nome_y, nomes_x, y, x, avaliando, ids, id_avaliando, numeracao = \
        ler_csv(texto)
    op = json.loads(opcoes) if opcoes else {}
    excluir = [str(v) for v in op.get("excluir", [])]
    tipos_permitidos = [t for t in op.get("tipos", TIPOS) if t in TIPOS]
    if not tipos_permitidos:
        raise ValueError("Selecione ao menos uma transformação.")
    total_dados = len(ids)
    excluidos_detalhe = [
        {"dado": ids[i], nome_y: float(y[i]),
         **{nomes_x[j]: float(x[i, j]) for j in range(x.shape[1])}}
        for i, ident in enumerate(ids) if ident in set(excluir)]
    if excluir:
        manter = [i for i, ident in enumerate(ids)
                  if ident not in set(excluir)]
        if len(manter) < 8:
            raise ValueError("Exclusões deixam menos de 8 dados.")
        y, x = y[manter], x[manter]
        ids = [ids[i] for i in manter]
    # Trava qualitativa (Anexo A, A.5/A.6) sobre a amostra
    # efetivamente utilizada, antes da busca: com dicotômica
    # constante (amostra só de ofertas) nenhum modelo é válido, e
    # o aviso tem de ser o da trava, não um erro genérico de busca.
    trava_desativada = bool(op.get("desativar_trava_qualitativa"))
    trava = [] if trava_desativada else trava_qualitativa(
        x, avaliando, nomes_x)
    try:
        modelos, avaliadas, busca_exaustiva = buscar(
            y, x, avaliando, tipos=tipos_permitidos)
    except ValueError:
        if not trava:
            raise
        return json.dumps({
            "modelo_inservivel": True,
            "trava_qualitativa": trava,
            "trava_desativada": False,
            "nome_y": nome_y, "nomes_x": nomes_x,
            "n": int(x.shape[0]),
        }, ensure_ascii=False)
    por_estimativa = sorted(
        modelos, key=lambda m: m["r2_estimativa"], reverse=True)
    por_regressao = sorted(
        modelos, key=lambda m: m["r2_regressao"], reverse=True)
    por_combinada = sorted(modelos, key=lambda m: m["nota_combinada"])
    por_significancia = sorted(
        modelos, key=lambda m: m["pior_significancia"])
    por_amplitude = sorted(modelos, key=lambda m: m["amplitude_ic80"])
    que_atendem = [m for m in por_combinada
                   if m["atende_criterios_notebook"]]
    tabela = {}
    for criterio, lista in (("estimativa", por_estimativa),
                            ("regressao", por_regressao),
                            ("combinada", por_combinada),
                            ("significancia", por_significancia),
                            ("amplitude", por_amplitude)):
        for posicao, modelo in enumerate(lista[:10], start=1):
            item = tabela.setdefault(_chave(modelo), dict(modelo))
            item.setdefault("criterios", []).append(criterio)
            item[f"posicao_{criterio}"] = posicao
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
    # Alerta de sinal: leitura posterior ao ajuste, sem tocar
    # na busca, na seleção por R² nem na estimativa. Expectativas
    # vêm declaradas pelo avaliador em opcoes; sem declaração,
    # nenhum alerta é emitido.
    expectativas_sinal = op.get("expectativas_sinal") or {}
    justificativa_sinal = str(op.get("justificativa_sinal") or "")
    alertas_sinal = alertas_sinal_coeficiente(
        avaliando, nomes_x, nome_y, melhor["tipo_y"],
        melhor["tipos_x"], ajuste, estimativa["valor_estimado"],
        expectativas_sinal)
    if any(a["sinal_esperado"] != 0 for a in alertas_sinal):
        # Contagem de sinais incoerentes em cada modelo da
        # tabela, para a escolha discricionária enxergar o
        # custo de coerência sem mudar critério nenhum.
        for item in tabela:
            try:
                ajuste_item = ajustar(y, x, item["tipo_y"],
                                      item["tipos_x"])
                alertas_item = alertas_sinal_coeficiente(
                    avaliando, nomes_x, nome_y, item["tipo_y"],
                    item["tipos_x"], ajuste_item,
                    item["valor_estimado"], expectativas_sinal)
                item["sinais_incoerentes"] = sum(
                    a["alerta"] for a in alertas_item)
                item["sinais_incoerentes_significantes"] = sum(
                    a["estado"] == "incoerente_significante"
                    for a in alertas_item)
            except Exception:
                item["sinais_incoerentes"] = None
                item["sinais_incoerentes_significantes"] = None
    boot = bootstrap(y, x, avaliando, melhor["tipo_y"],
                     melhor["tipos_x"], nomes_x)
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
        if ajuste["cook"][i] > 1:
            motivos.append("Cook > 1 (influência atípica, critério "
                           "do notebook)")
        if abs(ajuste["padronizado"][i]) > 2:
            motivos.append(
                f"|padronizado| = {abs(ajuste['padronizado'][i]):.2f} "
                "> 2 (outlier, critério do notebook)")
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
    # IC de 80% por dado (gráfico do notebook): estimado e banda
    # de cada dado da amostra e do avaliando, ordenados pelo
    # estimado.
    X_desenho = desenho(x, melhor["tipos_x"])
    x0 = desenho(avaliando.reshape(1, -1), melhor["tipos_x"])[0]
    X_todos = np.vstack([X_desenho, x0])
    medias_t = X_todos @ ajuste["beta"]
    alav_todos = np.einsum("ni,ij,nj->n", X_todos,
                           ajuste["xtx_inv"], X_todos)
    margem_t = float(stats.t.ppf(0.90, ajuste["gl"])) * ajuste["s"] \
        * np.sqrt(np.maximum(alav_todos, 0))
    est_todos = inverter(medias_t, melhor["tipo_y"])
    ic_inf_todos = inverter(medias_t - margem_t, melhor["tipo_y"])
    ic_sup_todos = inverter(medias_t + margem_t, melhor["tipo_y"])
    ic_inf_todos, ic_sup_todos = (np.minimum(ic_inf_todos, ic_sup_todos),
                                  np.maximum(ic_inf_todos, ic_sup_todos))
    ordem_ic = np.argsort(est_todos)
    graficos["ic80"] = {
        "dados": [list(ids) + [id_avaliando]][0],
        "ordem": [int(i) for i in ordem_ic],
        "estimado": [float(v) for v in est_todos],
        "inferior": [float(v) for v in ic_inf_todos],
        "superior": [float(v) for v in ic_sup_todos],
        "observado": [float(v) for v in y] + [None],
        "eh_avaliando": [False] * n + [True],
    }
    graficos["alavancagem"] = [float(v) for v in ajuste["alavancagem"]]
    # curvas_elasticidade e montada adiante, com as demais
    # saidas de fundamentacao; ver graficos["elasticidade"].
    graficos["pairplot"] = {
        "rotulos": [nome_y] + list(nomes_x),
        "series": [[float(v) for v in y]]
        + [[float(v) for v in x[:, j]] for j in range(k)],
        "dados": list(ids),
    }
    # Tabela de resíduos por dado, como o notebook imprime:
    # relativo na escala linearizada, padronizado, studentizado,
    # Cook e alavancagem, com os critérios de outlier dele.
    yt = transformar(y, melhor["tipo_y"])
    residuo_relativo = ajuste["residuo"] / yt
    residuos = [{
        "dado": ids[i],
        "observado": float(y[i]),
        "estimado": float(estimado_original[i]),
        # Escala linearizada, como a tabela de residuos do
        # relatorio de referencia (observado, estimado e residuo em
        # 1/y, ln(y) etc., conforme a transformacao do preco).
        "observado_transformado": float(yt[i]),
        "estimado_transformado": float(yt[i] - ajuste["residuo"][i]),
        "residuo_transformado": float(ajuste["residuo"][i]),
        "residuo_relativo_percentual": float(100 * residuo_relativo[i]),
        "padronizado": float(ajuste["padronizado"][i]),
        "studentizado": float(ajuste["studentizado"][i]),
        "cook": float(ajuste["cook"][i]),
        "alavancagem": float(ajuste["alavancagem"][i]),
        "outlier_padronizado": bool(abs(ajuste["padronizado"][i]) > 2),
        "influente_cook1": bool(ajuste["cook"][i] > 1),
    } for i in range(n)]
    n_outliers = sum(r["outlier_padronizado"] for r in residuos)
    maiores_cook = sorted(residuos, key=lambda r: r["cook"],
                          reverse=True)[:3]
    r_estimativa = float(np.corrcoef(y, estimado_original)[0, 1])
    # Modelo linear básico sem transformação, análise inicial do
    # notebook para decidir a retirada de outliers.
    try:
        ajuste_linear = ajustar(y, x, "identidade",
                                ["identidade"] * k)
        est_linear = estimar(ajuste_linear, avaliando, "identidade",
                             ["identidade"] * k)
        modelo_linear = {
            "r2_regressao": float(ajuste_linear["r2"]),
            "pior_significancia": float(ajuste_linear["p"][1:].max()),
            "significancia_f": float(ajuste_linear["f_p"]),
            "valor_estimado": est_linear["valor_estimado"],
            "ic80_inferior": est_linear["ic80_inferior"],
            "ic80_superior": est_linear["ic80_superior"],
            "ic80_amplitude_percentual":
                est_linear["ic80_amplitude_percentual"],
        }
    except Exception:
        modelo_linear = None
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
            "curva_normal_percentual": 100.0 * float(
                stats.norm.cdf(limite) - stats.norm.cdf(-limite)),
            "curva_normal_min": faixa_normal[0],
            "curva_normal_max": faixa_normal[1],
            "observado_percentual": observado,
            "dentro_da_faixa": bool(
                faixa_normal[0] <= observado <= faixa_normal[1]),
        })
    # --- Saidas classicas de fundamentacao (conferencia com o
    # relatorio de referencia de avaliacao em 23/12/2026):
    # descritivas, ANOVA, micronumerosidade dicotomica, fronteira
    # amostral, elasticidade no ponto medio e tabela da amostra.
    descritivas = []
    for nome, coluna, papel in (
            [(nomes_x[j], x[:, j], "explicativa") for j in range(k)]
            + [(nome_y, y, "dependente")]):
        descritivas.append({
            "variavel": nome, "papel": papel,
            "minimo": float(coluna.min()),
            "maximo": float(coluna.max()),
            "amplitude": float(coluna.max() - coluna.min()),
            "media": float(coluna.mean())})
    sq_nao_explicada = float(ajuste["residuo"] @ ajuste["residuo"])
    sq_total = float(((yt - yt.mean()) ** 2).sum())
    sq_explicada = sq_total - sq_nao_explicada
    anova = {
        "escala": f"{nome_y} em {melhor['tipo_y']}",
        "explicada": {"soma_quadrados": sq_explicada,
                      "graus_liberdade": int(k),
                      "quadrado_medio": sq_explicada / k if k else None},
        "nao_explicada": {
            "soma_quadrados": sq_nao_explicada,
            "graus_liberdade": int(ajuste["gl"]),
            "quadrado_medio": sq_nao_explicada / ajuste["gl"]},
        "total": {"soma_quadrados": sq_total,
                  "graus_liberdade": int(n - 1),
                  "quadrado_medio": None},
        "f": float(ajuste["f"]),
        "significancia_percentual": 100.0 * float(ajuste["f_p"]),
    }
    dicotomicas = []
    for j in range(k):
        valores = sorted(set(float(v) for v in x[:, j]))
        if valores and set(valores) <= {0.0, 1.0}:
            contagens = {str(int(v)): int(np.sum(x[:, j] == v))
                         for v in valores}
            menor = min(contagens.values())
            dicotomicas.append({
                "variavel": nomes_x[j], "contagens": contagens,
                "menor_contagem": menor,
                "minimo_mesma_caracteristica": 3,
                "atendida": bool(menor >= 3)})
    micronumerosidade = {
        "n": n, "k": k, "n_minimo_geral": 3 * (k + 1),
        "atendida_geral": bool(n >= 3 * (k + 1)),
        "dicotomicas": dicotomicas,
        "atendida": bool(n >= 3 * (k + 1)
                         and all(d["atendida"] for d in dicotomicas)),
    }
    # Extrapolacao detalhada e valor na fronteira amostral. A
    # estimativa principal continua no ponto do avaliando; o
    # valor de fronteira (variaveis truncadas nos limites da
    # amostra) e apresentado a parte porque e ele que o
    # relatorio de referencia mostra como estimativa quando ha
    # extrapolacao (conferido no avaliando 1 do exemplo dele:
    # area 350 truncada em 360, valor e IC80 da fronteira).
    fronteira = np.minimum(np.maximum(avaliando, x.min(axis=0)),
                           x.max(axis=0))
    extrapolacao_detalhada = []
    for j in range(k):
        fora = bool(avaliando[j] < x[:, j].min()
                    or avaliando[j] > x[:, j].max())
        if fora:
            ponto = np.array(avaliando, dtype=float)
            ponto[j] = fronteira[j]
            valor_fronteira_j = estimar(
                ajuste, ponto, melhor["tipo_y"],
                melhor["tipos_x"])["valor_estimado"]
            desvio = (100.0 * (avaliando[j] - fronteira[j])
                      / fronteira[j] if fronteira[j] else math.nan)
            desvio_valor = (
                100.0 * (estimativa["valor_estimado"] - valor_fronteira_j)
                / valor_fronteira_j if valor_fronteira_j else math.nan)
        else:
            valor_fronteira_j = estimativa["valor_estimado"]
            desvio = 0.0
            desvio_valor = 0.0
        extrapolacao_detalhada.append({
            "variavel": nomes_x[j], "avaliando": float(avaliando[j]),
            "minimo_amostra": float(x[:, j].min()),
            "maximo_amostra": float(x[:, j].max()),
            "fora_da_amostra": fora,
            "fronteira": float(fronteira[j]),
            "desvio_percentual": float(desvio),
            "valor_fronteira": float(valor_fronteira_j),
            "desvio_valor_percentual": float(desvio_valor)})
    estimativa_fronteira = None
    if np.any(fronteira != avaliando):
        estimativa_fronteira = estimar(
            ajuste, fronteira, melhor["tipo_y"], melhor["tipos_x"])
        estimativa_fronteira["avaliando_fronteira"] = [
            float(v) for v in fronteira]
    # Elasticidade no ponto medio (medias amostrais) e curvas da
    # estimativa variando uma variavel de cada vez, demais nas
    # medias: leitura de coerencia do modelo (Grau III), como os
    # graficos de elasticidade do relatorio de referencia.
    ponto_medio = x.mean(axis=0)
    valor_ponto_medio = estimar(
        ajuste, ponto_medio, melhor["tipo_y"],
        melhor["tipos_x"])["valor_estimado"]
    elasticidades_ponto_medio = elasticidades(
        ponto_medio, nomes_x, melhor["tipo_y"], melhor["tipos_x"],
        ajuste["beta"], valor_ponto_medio)
    curvas_elasticidade = []
    for j in range(k):
        grade = np.linspace(x[:, j].min(), x[:, j].max(), 21)
        pontos = []
        for v in grade:
            ponto = np.array(ponto_medio, dtype=float)
            ponto[j] = v
            try:
                valor_curva = estimar(
                    ajuste, ponto, melhor["tipo_y"],
                    melhor["tipos_x"])["valor_estimado"]
            except (ValueError, ZeroDivisionError):
                valor_curva = math.nan
            pontos.append({"x": float(v), "y": float(valor_curva)})
        curvas_elasticidade.append(
            {"variavel": nomes_x[j], "pontos": pontos})
    amostra = [{
        "dado": ids[i], nome_y: float(y[i]),
        **{nomes_x[j]: float(x[i, j]) for j in range(k)}}
        for i in range(n)]
    resultado = {
        "n": n, "k": k, "nome_y": nome_y, "nomes_x": nomes_x,
        "total_dados": total_dados,
        "total_variaveis_utilizadas": k + 1,
        "descritivas": descritivas,
        "anova": anova,
        "micronumerosidade": micronumerosidade,
        "estimativa_fronteira": estimativa_fronteira,
        "elasticidades_ponto_medio": elasticidades_ponto_medio,
        "valor_ponto_medio": float(valor_ponto_medio),
        "amostra": amostra,
        "excluidos_detalhe": excluidos_detalhe,
        "r_regressao": float(math.sqrt(max(melhor["r2_regressao"], 0.0))),
        "r_estimativa_raiz_r2": float(
            math.sqrt(max(melhor["r2_estimativa"], 0.0))),
        "ids": list(ids), "id_avaliando": id_avaliando,
        "numeracao": numeracao,
        "micronumerosidade_ok": bool(n >= 3 * (k + 1)),
        "combinacoes_avaliadas": avaliadas,
        "busca_exaustiva": busca_exaustiva,
        "tipos_permitidos": tipos_permitidos,
        "excluidos": excluir,
        "transformacoes_disponiveis": [
            {"tipo": t, "rotulo": ROTULOS_TRANSFORMACAO[t],
             "expoente": EXPOENTES[t]} for t in TIPOS],
        "modelo": melhor,
        "criterio_padrao": criterio_padrao,
        "tabela_modelos": tabela,
        "top_estimativa": por_estimativa[:10],
        "top_regressao": por_regressao[:10],
        "top_combinada": por_combinada[:10],
        "top_significancia": por_significancia[:10],
        "top_amplitude": por_amplitude[:10],
        "modelos_que_atendem_criterios": len(que_atendem),
        "top_que_atendem_criterios": que_atendem[:10],
        "equacao": equacao_estimativa(
            nome_y, nomes_x, melhor["tipo_y"], melhor["tipos_x"],
            ajuste["beta"]),
        "graus_liberdade_erro": int(ajuste["gl"]),
        "graus_liberdade_regressao": int(n - 1),
        "r_estimativa": r_estimativa,
        "modelo_linear_basico": modelo_linear,
        "coeficientes": [
            {"termo": termo, "coeficiente": float(ajuste["beta"][i]),
             "erro_padrao": float(ajuste["se"][i]),
             "t": float(ajuste["t"][i]), "p_valor": float(ajuste["p"][i]),
             "ic80_inferior": float(
                 ajuste["beta"][i]
                 - stats.t.ppf(0.90, ajuste["gl"]) * ajuste["se"][i]),
             "ic80_superior": float(
                 ajuste["beta"][i]
                 + stats.t.ppf(0.90, ajuste["gl"]) * ajuste["se"][i])}
            for i, termo in enumerate(["constante"] + nomes_x)],
        "diagnosticos": ajuste["diagnosticos"],
        "vif": {nomes_x[j]: ajuste["vif"][j] for j in range(k)},
        "sinalizados": sinalizados,
        "estimativa": estimativa,
        "declaracao_estimador": declaracao_estimador(
            melhor["tipo_y"]),
        "alertas_sinal": alertas_sinal,
        "justificativa_sinal": justificativa_sinal,
        "analise_textual": analise_textual(
            melhor, ajuste, estimativa, nomes_x, r_estimativa, n,
            alertas_sinal, justificativa_sinal),
        "modelo_inservivel": bool(trava),
        "trava_qualitativa": trava,
        "trava_desativada": trava_desativada,
        "enquadramento": enquadramento_nbr(
            n, k, ajuste, estimativa, x, avaliando,
            melhor["tipo_y"], melhor["tipos_x"], nomes_x,
            op.get("enquadramento"), trava=trava),
        "residuos": residuos,
        "outliers_padronizado": {
            "quantidade": int(n_outliers),
            "percentual": 100.0 * n_outliers / n,
            "dados": [r["dado"] for r in residuos
                      if r["outlier_padronizado"]],
            "acima_de_5_porcento": bool(n_outliers / n > 0.05),
        },
        "maiores_cook": maiores_cook,
        "testes_normalidade": testes_normalidade(padronizado),
        "normalidade_aderente_frequencia": bool(all(
            f["dentro_da_faixa"] for f in normalidade_frequencia)),
        "pca": pca_variaveis(x, nomes_x),
        "elasticidades": elasticidades(
            avaliando, nomes_x, melhor["tipo_y"], melhor["tipos_x"],
            ajuste["beta"], estimativa["valor_estimado"]),
        "extrapolacao": extrapolacao_detalhada,
        "boxcox_continuo": boxcox_continuo(y, x, avaliando, nomes_x),
        "bootstrap": boot,
        "graficos": graficos,
        "normalidade_frequencia": normalidade_frequencia,
        "padronizado_media": float(padronizado.mean()),
        "padronizado_desvio": float(padronizado.std(ddof=1)),
        "correlacoes": correlacoes(
            y, x, nome_y, nomes_x, melhor["tipo_y"], melhor["tipos_x"]),
    }
    graficos["elasticidade_ponto_medio"] = curvas_elasticidade
    resultado["relatorio_texto"] = relatorio_texto(resultado)

    def limpar(obj):
        # JSON estrito para o navegador: NaN/Infinity viram null.
        if isinstance(obj, float):
            return obj if math.isfinite(obj) else None
        if isinstance(obj, dict):
            return {k: limpar(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [limpar(v) for v in obj]
        return obj

    return json.dumps(limpar(resultado), ensure_ascii=False)

if __name__ == "__main__" and "pyodide" not in sys.modules:
    print(analisar_csv(exemplo_csv()))

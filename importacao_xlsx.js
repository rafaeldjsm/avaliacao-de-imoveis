/* Importação .xlsx do RegLin: tudo roda no navegador.
   A planilha não é enviada nem armazenada fora do computador do avaliador.
   Este arquivo só converte a aba escolhida para o CSV que o núcleo
   estatístico já aceita; nenhuma regra estatística é alterada. */
(function (global) {
  'use strict';

  const CABECALHOS_ID = new Set(['dado', 'dados', 'id', 'registro', 'n', 'nº', 'no',
    'num', 'numero', '#', 'item', 'amostra', 'elemento']);
  const CABECALHOS_PRECO = ['preco', 'valor', 'valor unitario', 'unitario',
    'preco unitario', 'valor total', 'preco total'];

  function normalizarCabecalho(valor) {
    return String(valor == null ? '' : valor).trim().toLowerCase()
      .normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/\s+/g, ' ');
  }

  function sugerirMapeamento(cabecalhos) {
    const norm = cabecalhos.map(normalizarCabecalho);
    let id = norm.findIndex(h => CABECALHOS_ID.has(h));
    let preco = norm.findIndex(h => CABECALHOS_PRECO.includes(h));
    if (preco < 0) preco = id === 0 && cabecalhos.length > 1 ? 1 : 0;
    if (id === preco) id = -1;
    const variaveis = cabecalhos.map((_, i) => i)
      .filter(i => i !== id && i !== preco && String(cabecalhos[i]).trim() !== '');
    return { id, preco, variaveis };
  }

  function numeroBR(valor) {
    if (typeof valor === 'number') return Number.isFinite(valor) ? valor : null;
    if (typeof valor !== 'string') return null;
    let texto = valor.trim().replace(/^R\$\s*/i, '').replace(/\s+/g, '');
    if (!texto) return null;
    if (texto.includes(',')) texto = texto.replace(/\./g, '').replace(',', '.');
    if (!/^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$/.test(texto)) return null;
    const numero = Number(texto);
    return Number.isFinite(numero) ? numero : null;
  }

  function vazio(valor) {
    return valor == null || (typeof valor === 'string' && valor.trim() === '');
  }

  function escaparCsv(valor) {
    const texto = String(valor);
    return /[",\n;]/.test(texto) ? '"' + texto.replace(/"/g, '""') + '"' : texto;
  }

  /* linhas: matriz da aba, já sem a linha de cabeçalho.
     linhaInicial: número da primeira linha de dados na planilha (1-based),
     para os erros apontarem a linha exata do Excel. */
  function validarEConverter(cabecalhos, linhas, mapeamento, linhaInicial) {
    const erros = [];
    const validas = [];
    const { id, preco, variaveis } = mapeamento;
    if (preco < 0) erros.push({ linha: linhaInicial - 1, mensagem: 'Selecione a coluna do preço.' });
    if (!variaveis.length) erros.push({ linha: linhaInicial - 1, mensagem: 'Selecione ao menos uma variável explicativa.' });
    if (variaveis.length > 8) erros.push({ linha: linhaInicial - 1, mensagem: 'No máximo 8 variáveis explicativas nesta versão.' });
    if (erros.length) return { erros, csv: '', validas: 0, total: 0 };

    const uteis = [];
    linhas.forEach((linha, i) => {
      if (linha && linha.some(c => !vazio(c))) uteis.push({ linha, numero: linhaInicial + i });
    });
    if (uteis.length < 2) {
      erros.push({ linha: linhaInicial, mensagem: 'A aba precisa de dados de mercado e do avaliando na última linha.' });
      return { erros, csv: '', validas: 0, total: uteis.length };
    }

    const idsVistos = new Map();
    uteis.forEach(({ linha, numero }, indice) => {
      const ultima = indice === uteis.length - 1;
      const problemas = [];
      let identificador = '';
      if (id >= 0) {
        identificador = vazio(linha[id]) ? '' : String(linha[id]).trim();
        if (!identificador) problemas.push('identificador vazio');
        else if (idsVistos.has(identificador)) {
          problemas.push('identificador duplicado (também na linha ' + idsVistos.get(identificador) + ')');
        } else idsVistos.set(identificador, numero);
      }
      const precoBruto = linha[preco];
      let precoNumero = null;
      if (ultima) {
        if (!vazio(precoBruto)) problemas.push('a última linha é o avaliando e o preço deve estar vazio');
      } else if (vazio(precoBruto)) {
        problemas.push('preço vazio (só o avaliando, na última linha, fica sem preço)');
      } else {
        precoNumero = numeroBR(precoBruto);
        if (precoNumero === null) problemas.push('preço não numérico: ' + JSON.stringify(String(precoBruto)));
      }
      const valores = [];
      variaveis.forEach(coluna => {
        const bruto = linha[coluna];
        if (vazio(bruto)) problemas.push('variável ' + cabecalhos[coluna] + ' vazia');
        else {
          const numero = numeroBR(bruto);
          if (numero === null) problemas.push('variável ' + cabecalhos[coluna] +
            ' não numérica: ' + JSON.stringify(String(bruto)));
          else valores.push(numero);
        }
      });
      if (problemas.length) {
        erros.push({ linha: numero, id: identificador, avaliando: ultima,
          mensagem: problemas.join('; ') });
      } else {
        validas.push({ identificador, precoNumero, valores, ultima });
      }
    });

    const cabecalhoCsv = [id >= 0 ? cabecalhos[id] : null, cabecalhos[preco],
      ...variaveis.map(c => cabecalhos[c])].filter(v => v !== null);
    const linhasCsv = [cabecalhoCsv.map(escaparCsv).join(',')];
    validas.forEach(r => {
      const campos = [];
      if (id >= 0) campos.push(escaparCsv(r.identificador));
      campos.push(r.ultima ? '' : String(r.precoNumero));
      r.valores.forEach(v => campos.push(String(v)));
      linhasCsv.push(campos.join(','));
    });
    return { erros, csv: linhasCsv.join('\n'), validas: validas.length, total: uteis.length };
  }

  const api = { normalizarCabecalho, sugerirMapeamento, numeroBR, validarEConverter };

  function iniciarImportacaoXlsx(opcoes) {
    const doc = opcoes.document;
    const painel = doc.getElementById('importacao-xlsx');
    if (!painel || !global.XLSX) return;
    const esc = v => String(v).replace(/[&<>"']/g,
      c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
    let pasta = null;
    let resultado = null;

    function abaAtual() {
      const nome = doc.getElementById('xlsx-aba').value;
      const matriz = global.XLSX.utils.sheet_to_json(pasta.Sheets[nome],
        { header: 1, raw: true, defval: null, blankrows: true });
      const indiceCabecalho = matriz.findIndex(l => l && l.some(c => !vazio(c)));
      if (indiceCabecalho < 0) return null;
      return {
        cabecalhos: matriz[indiceCabecalho].map(c => vazio(c) ? '' : String(c).trim()),
        linhas: matriz.slice(indiceCabecalho + 1),
        linhaInicial: indiceCabecalho + 2
      };
    }

    function mapeamentoAtual() {
      return {
        id: Number(doc.getElementById('xlsx-col-id').value),
        preco: Number(doc.getElementById('xlsx-col-preco').value),
        variaveis: [...painel.querySelectorAll('.xlsx-var:checked')].map(c => Number(c.value))
      };
    }

    function desenharMapeamento() {
      const aba = abaAtual();
      if (!aba) { opcoes.status('A aba escolhida está vazia.'); return; }
      const sugestao = sugerirMapeamento(aba.cabecalhos);
      const opcoesColunas = (selecionada, permitirNenhuma) =>
        (permitirNenhuma ? '<option value="-1"' + (selecionada < 0 ? ' selected' : '') +
          '>sem coluna de identificação (numerar 1..n)</option>' : '') +
        aba.cabecalhos.map((h, i) => h === '' ? '' :
          '<option value="' + i + '"' + (i === selecionada ? ' selected' : '') + '>' +
          esc(h) + '</option>').join('');
      doc.getElementById('xlsx-col-id').innerHTML = opcoesColunas(sugestao.id, true);
      doc.getElementById('xlsx-col-preco').innerHTML = opcoesColunas(sugestao.preco, false);
      doc.getElementById('xlsx-variaveis').innerHTML = aba.cabecalhos.map((h, i) => h === '' ? '' :
        '<label><input type="checkbox" class="xlsx-var" value="' + i + '"' +
        (sugestao.variaveis.includes(i) ? ' checked' : '') + '> ' + esc(h) + '</label>').join(' ');
      painel.querySelectorAll('select, .xlsx-var').forEach(el =>
        el.addEventListener('change', validar));
      validar();
    }

    function validar() {
      const aba = abaAtual();
      if (!aba) return;
      resultado = validarEConverter(aba.cabecalhos, aba.linhas,
        mapeamentoAtual(), aba.linhaInicial);
      const relatorio = doc.getElementById('xlsx-relatorio');
      const excluir = doc.getElementById('xlsx-excluir-invalidas');
      const erroAvaliando = resultado.erros.some(e => e.avaliando);
      if (!resultado.erros.length) {
        relatorio.innerHTML = '<p><strong>Conferência:</strong> ' + resultado.validas +
          ' linhas válidas, nenhuma linha inválida. A numeração dos registros é preservada.</p>';
      } else {
        relatorio.innerHTML = '<p><strong>Linhas inválidas (' + resultado.erros.length +
          '):</strong></p><ul>' + resultado.erros.map(e =>
            '<li>Linha ' + e.linha + (e.id ? ' (registro ' + esc(e.id) + ')' : '') +
            ': ' + esc(e.mensagem) + '</li>').join('') + '</ul>' +
          (erroAvaliando ? '<p>Corrija a linha do avaliando na planilha e importe de novo.</p>' : '');
      }
      doc.getElementById('xlsx-usar').disabled =
        erroAvaliando || (resultado.erros.length > 0 && !excluir.checked) ||
        resultado.validas < 2;
      painel.dataset.pendente = '1';
    }

    doc.getElementById('xlsx-excluir-invalidas').addEventListener('change', validar);
    doc.getElementById('xlsx-aba').addEventListener('change', desenharMapeamento);
    doc.getElementById('xlsx-usar').addEventListener('click', () => {
      if (!resultado) return;
      opcoes.aplicar(resultado.csv);
      painel.dataset.pendente = '';
      opcoes.status('Planilha importada no navegador: ' + resultado.validas +
        ' linhas (' + (resultado.validas - 1) + ' dados + avaliando)' +
        (resultado.erros.length ? ', ' + resultado.erros.length +
          ' linha(s) inválida(s) excluída(s) por sua decisão' : '') +
        '. Confira os dados e clique em Calcular.');
    });

    opcoes.aoEscolherArquivo(async arquivo => {
      if (!/\.xlsx$/i.test(arquivo.name)) return false;
      try {
        pasta = global.XLSX.read(await arquivo.arrayBuffer(), { type: 'array' });
      } catch (e) {
        opcoes.status('Não foi possível ler a planilha .xlsx: ' + e.message);
        return true;
      }
      painel.hidden = false;
      doc.getElementById('xlsx-aba').innerHTML = pasta.SheetNames.map(nome =>
        '<option value="' + esc(nome) + '">' + esc(nome) + '</option>').join('');
      desenharMapeamento();
      opcoes.status('Planilha lida no seu navegador, sem envio a servidor. ' +
        'Confira a aba e o mapeamento das colunas antes de usar os dados.');
      return true;
    });
  }

  api.iniciarImportacaoXlsx = iniciarImportacaoXlsx;
  global.RegLinXlsx = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);

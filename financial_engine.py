# ---------- Módulo: monthly_selector ----------
# Integra com funções já presentes em /mnt/data/L6_collaboration_financial_analysis.py
# (obter_dados_historicos, calcular_indicadores_tecnicos, extrair_fundamentos, gerar_plano_acao, decidir_recomendacao, formatar_parecer_markdown)

import math
import pandas as pd
import numpy as np
import datetime as dt
from pathlib import Path

# Se você colocou as funções no arquivo, importe; se estiver rodando tudo no mesmo notebook, ignore.
# from L6_collaboration_financial_analysis import obter_dados_historicos, calcular_indicadores_tecnicos, extrair_fundamentos, gerar_plano_acao

# ------------- Instalar dependências (rode manualmente no Colab antes de executar) -------------
# !pip install crewai==0.28.8 crewai_tools==0.1.6 langchain_community==0.0.29 yfinance pandas numpy ta plotly --quiet

# ------------- Imports -------------
import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import yfinance as yf
import datetime as dt

# indicadores técnicos
import ta

# CrewAI e LangChain (se não usar, o fallback local será usado)
try:
    from crewai import Agent, Task, Crew, Process
    from crewai_tools import ScrapeWebsiteTool, SerperDevTool
    from langchain_openai import ChatOpenAI
    CREW_AVAILABLE = True
except Exception as e:
    CREW_AVAILABLE = False
    print("CrewAI não disponível no ambiente (fallback local será usado). Erro:", e)

# ------------- Funções de dados -------------
def obter_dados_historicos(ticker: str, periodo='1y', intervalo='1d') -> pd.DataFrame:
    """
    Baixa preços históricos via yfinance. Para B3 use sufixo .SA (ex: PETR4.SA).
    """
    tk = yf.Ticker(ticker)
    df = tk.history(period=periodo, interval=intervalo)
    if df is None or df.empty:
        raise ValueError(f"Nenhum dado retornado para {ticker}")
    df.index = pd.to_datetime(df.index).tz_convert('America/Sao_Paulo') if df.index.tzinfo is not None else pd.to_datetime(df.index).tz_localize('UTC').tz_convert('America/Sao_Paulo')
    return df

def calcular_indicadores_tecnicos(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adiciona MA50, MA200, RSI, MACD, retorno e volatilidade 30 dias.
    """
    df = df.copy()
    df['ma50'] = df['Close'].rolling(window=50, min_periods=10).mean()
    df['ma200'] = df['Close'].rolling(window=200, min_periods=20).mean()
    df['rsi'] = ta.momentum.rsi(df['Close'], window=14)
    macd = ta.trend.MACD(df['Close'])
    df['macd'] = macd.macd()
    df['macd_signal'] = macd.macd_signal()
    df['retorno'] = df['Close'].pct_change()
    df['volatility_30d'] = df['retorno'].rolling(window=30).std() * np.sqrt(252)
    return df

def extrair_fundamentos(ticker: str) -> dict:
    """
    Usa yfinance como proxy para capturar dados fundamentais básicos.
    Para produção, substituir por API oficial/B3/Economatica.
    """
    tk = yf.Ticker(ticker)
    info = {}
    try:
        info_raw = tk.info
    except Exception:
        info_raw = {}
    info['shortName'] = info_raw.get('shortName')
    info['sector'] = info_raw.get('sector')
    info['industry'] = info_raw.get('industry')
    info['marketCap'] = info_raw.get('marketCap')
    info['trailingPE'] = info_raw.get('trailingPE')
    info['forwardPE'] = info_raw.get('forwardPE')
    info['priceToBook'] = info_raw.get('priceToBook')
    info['dividendYield'] = info_raw.get('dividendYield')
    info['debtToEquity'] = info_raw.get('debtToEquity')
    # balanços (pode ser DataFrame)
    try:
        info['balance_sheet'] = tk.balance_sheet
        info['income_statement'] = tk.financials
        info['cashflow'] = tk.cashflow
    except Exception:
        info['balance_sheet'] = None
    return info

# ------------- Funções utilitárias para tradução técnica -> cliente -------------
def interpretar_tecnica(df: pd.DataFrame) -> dict:
    """
    Interpreta sinais técnicos e devolve dicionário com sinais simplificados.
    Regras simples (ajustáveis):
      - tendência: preço vs MA50 e MA200
      - momentum: MACD positivo e RSI range
    """
    out = {}
    last = df.dropna().iloc[-1]
    # tendência
    price = last['Close']
    ma50 = last.get('ma50', np.nan)
    ma200 = last.get('ma200', np.nan)
    if not np.isnan(ma50) and not np.isnan(ma200):
        if price > ma50 > ma200:
            out['tendencia'] = 'alta'
        elif price < ma50 < ma200:
            out['tendencia'] = 'baixa'
        else:
            out['tendencia'] = 'lateral'
    else:
        out['tendencia'] = 'indefinida'
    # rsi
    rsi = last.get('rsi', np.nan)
    out['rsi'] = float(rsi) if not np.isnan(rsi) else None
    # macd
    macd = last.get('macd', np.nan)
    macd_signal = last.get('macd_signal', np.nan)
    out['macd'] = float(macd) if not np.isnan(macd) else None
    out['macd_signal'] = float(macd_signal) if not np.isnan(macd_signal) else None
    # volatilidade
    vol30 = last.get('volatility_30d', np.nan)
    out['vol30'] = float(vol30) if not np.isnan(vol30) else None
    # preços
    out['price'] = float(price)
    out['ma50'] = float(ma50) if not np.isnan(ma50) else None
    out['ma200'] = float(ma200) if not np.isnan(ma200) else None  # safeguard
    return out

def gerar_plano_acao(tecnica: dict, fundamentos: dict, capital: float = None) -> dict:
    """
    Gera sugestão de entrada, stop e target com base em técnica + volatilidade.
    Regras simples:
     - entrada: suporte (aprox ma50 ou 2% abaixo do preço)
     - stop: 3-5% abaixo da entrada ou baseado em volatilidade
     - alvo: 5-10% acima entrada (ajustável)
    """
    price = tecnica['price']
    ma50 = tecnica.get('ma50') or price
    vol30 = tecnica.get('vol30') or 0.2
    # entrada: se preço estiver acima de MA50, recomendar aguardar recuo até MA50
    if tecnica['tendencia'] == 'alta':
        entrada = round(ma50 * 1.00, 4)
    else:
        entrada = round(price * 0.98, 4)
    # stop: usar volatilidade para dimensionar
    stop = round(entrada * (1 - max(0.03, min(0.08, vol30))), 4)
    # target:
    target = round(entrada * (1 + (0.05 if tecnica['tendencia'] == 'alta' else 0.03)), 4)
    # tamanho posição (simples): 1% do capital por operação de risco padrão, se capital for dado
    size = None
    if capital:
        # risk per trade 1% of capital, distance = entrada - stop
        risk_per_trade = 0.01 * capital
        distance = abs(entrada - stop)
        if distance > 0:
            size = int(risk_per_trade / distance)
    return {"entrada": entrada, "stop": stop, "target": target, "size": size}

def decidir_recomendacao(tecnica: dict, fundamentos: dict) -> str:
    """
    Decide COMPRAR/MANTER/VENDER com base em heurísticas combinadas.
    - alta + MACD positivo + RSI moderado -> COMPRAR
    - alta + RSI muito alto (>75) -> MANTER (esperar correção)
    - baixa persistente + fundamentos fracos -> VENDER
    - caso contrário -> MANTER
    """
    tendencia = tecnica.get('tendencia')
    rsi = tecnica.get('rsi') or 50
    macd = tecnica.get('macd') or 0
    pe = fundamentos.get('trailingPE') or fundamentos.get('forwardPE') or None

    if tendencia == 'alta' and macd > 0 and rsi < 72:
        return "COMPRAR"
    if tendencia == 'alta' and rsi >= 72:
        return "MANTER"
    if tendencia == 'baixa' and (pe is None or (pe is not None and (pe > 30 or pe < 0))):
        return "VENDER"
    # fallback
    return "MANTER"

def formatar_parecer_markdown(ticker: str, tecnica: dict, fundamentos: dict, plano: dict, recomendacao: str) -> str:
    """
    Monta o texto final em Markdown amigável para o cliente.
    """
    # resumo executivo curto
    resumo = f"**Recomendação:** **{recomendacao}**\n\n"
    resumo += f"**Ativo:** {ticker} — Preço atual: R$ {tecnica['price']:.2f}\n\n"
    # interpretação curta
    tendencia_text = {
        "alta": "tendência de alta",
        "baixa": "tendência de baixa",
        "lateral": "movimento lateral",
        "indefinida": "indefinida"
    }
    resumo += f"- Tendência técnica: {tendencia_text.get(tecnica['tendencia'], tecnica['tendencia'])}.\n"
    if tecnica.get('rsi') is not None:
        if tecnica['rsi'] > 70:
            resumo += f"- Momentum: RSI elevado ({tecnica['rsi']:.0f}) — há risco de correção de curto prazo.\n"
        elif tecnica['rsi'] < 30:
            resumo += f"- Momentum: RSI baixo ({tecnica['rsi']:.0f}) — possível sobrevenda.\n"
        else:
            resumo += f"- Momentum: RSI neutro ({tecnica['rsi']:.0f}).\n"
    if tecnica.get('macd') is not None and tecnica.get('macd_signal') is not None:
        macd_signal = "positivo" if tecnica['macd'] > tecnica['macd_signal'] else "negativo"
        resumo += f"- MACD {macd_signal} (sinal técnico de momento).\n"
    # fundamentos resumidos
    resumo += "\n**Fundamentos (resumo):**\n"
    if fundamentos.get('dividendYield'):
        resumo += f"- Dividend yield: {fundamentos['dividendYield']:.2%}.\n"
    if fundamentos.get('trailingPE'):
        resumo += f"- P/L (trailing): {fundamentos['trailingPE']:.1f}.\n"
    resumo += f"- Market cap aproximado: {fundamentos.get('marketCap')}\n"
    # plano de ação
    resumo += "\n**Plano de Ação sugerido:**\n"
    resumo += f"- Entrada sugerida: R$ {plano['entrada']:.4f}\n"
    resumo += f"- Stop-loss sugerido: R$ {plano['stop']:.4f}\n"
    resumo += f"- Alvo (take-profit): R$ {plano['target']:.4f}\n"
    if plano.get('size') is not None:
        resumo += f"- Tamanho de posição estimado (unidades): {plano['size']}\n"
    resumo += "\n**Observações de risco:**\n"
    resumo += "- Use stops e dimensionamento adequado. Considere diversificação.\n"
    resumo += "- Riscos exógenos (política, commodity) podem impactar o papel.\n"
    return resumo

# ------------- CrewAI: agentes com prompt melhorado (opcional) -------------
def montar_crew():
    """
    Monta agentes CrewAI com prompts otimizados para gerar resposta 'cliente-friendly'.
    Retorna objeto Crew (ou None se CrewAI não disponível).
    """
    if not CREW_AVAILABLE:
        return None
    # ferramentas
    search_tool = SerperDevTool()
    scrape_tool = ScrapeWebsiteTool()

    # prompt base que exige formato final
    client_prompt = (
        "Você é um assistente financeiro sênior que entrega um parecer objetivo ao cliente final.\n"
        "Formato obrigatório da resposta (entre 200 e 600 palavras):\n"
        "1) RECOMENDAÇÃO: COMPRAR / VENDER / MANTER (em destaque)\n"
        "2) RESUMO EXECUTIVO (máx 4 linhas)\n"
        "3) INTERPRETAÇÃO SIMPLES dos indicadores técnicos (evite tabelas)\n"
        "4) RESUMO FUNDAMENTALISTA com impacto no preço\n"
        "5) PLANO DE AÇÃO: entrada, stop, alvo, tamanho de posição\n"
        "6) OBSERVAÇÕES DE RISCO\n"
        "Use linguagem clara, sem jargões técnicos não explicados, e seja sucinto."
    )

    analista_dados = Agent(
        role="Analista de Dados (técnico)",
        goal=("Baixe e processe dados técnicos, calcule MA50, MA200, RSI, MACD, volatilidade e entregue um resumo "
              "interpretable por um humano."),
        backstory="Analista técnico experiente, traduz números em sinais práticos.",
        verbose=False,
        allow_delegation=True,
        tools=[scrape_tool, search_tool]
    )

    analista_fund = Agent(
        role="Analista Fundamentalista",
        goal=("Reúna métricas fundamentais e avalie saúde financeira, valuation e riscos estruturais."),
        backstory="Analista de balanços, busca sinais de sustentabilidade e valuation.",
        verbose=False,
        allow_delegation=True,
        tools=[scrape_tool, search_tool]
    )

    estrategista = Agent(
        role="Estratégista (cliente-friendly)",
        goal=(client_prompt),
        backstory="Transforma inputs técnicos e fundamentais em um parecer prático com recomendação e plano de ação.",
        verbose=False,
        allow_delegation=True,
        tools=[scrape_tool, search_tool]
    )

    crew = Crew(
        agents=[analista_dados, analista_fund, estrategista],
        tasks=[],  # tarefas dinâmicas via kickoff inputs
        manager_llm=ChatOpenAI(model="gpt-3.5-turbo", temperature=0.2),
        process=Process.hierarchical,
        verbose=False
    )
    return crew

# ------------- Função principal de execução -------------
def executar_analise(stock_selection: str = 'PETR4.SA', initial_capital: float = None,
                     risk_tolerance: str = 'Médio', horizon: str = 'Médio Prazo'):
    """
    Faz todo o pipeline: dados -> indicadores -> fundamentos -> crew (ou fallback)
    Retorna: (parecer_markdown, df_indicadores, fundamentos)
    """
    # 1) baixar dados
    df_raw = obter_dados_historicos(stock_selection, periodo='1y', intervalo='1d')
    df = calcular_indicadores_tecnicos(df_raw)

    # 2) fundamentos
    fundamentos = extrair_fundamentos(stock_selection)

    # 3) interpretação técnica local (rápida)
    tecnica = interpretar_tecnica(df)

    # 4) tentar CrewAI (se disponível) para um parecer mais "humano"
    parecer_text = None
    if CREW_AVAILABLE:
        crew = montar_crew()
        try:
            # inputs organizados para o kickoff
            inputs = {
                'stock_selection': stock_selection,
                'technical_snapshot': df.tail(60).to_dict(orient='list'),
                'fundamentals_snapshot': {k: (str(type(v)) if isinstance(v, (pd.DataFrame, dict)) else v) for k,v in fundamentos.items()},
                'initial_capital': str(initial_capital) if initial_capital else None,
                'risk_tolerance': risk_tolerance,
                'horizon': horizon
            }
            # cooldown: se quiser limitar tokens/respostas, ajuste manager llm
            result = crew.kickoff(inputs=inputs)
            # espera textual; o agent estrategista deve seguir o prompt e retornar markdown
            parecer_text = result
        except Exception as e:
            print("Aviso: falha na execução CrewAI. Usando fallback local. Erro:", e)
            parecer_text = None

    # 5) se CrewAI não retornou, usar fallback local
    if not parecer_text:
        recom = decidir_recomendacao(tecnica, fundamentos)
        plano = gerar_plano_acao(tecnica, fundamentos, capital=initial_capital)
        parecer_text = formatar_parecer_markdown(stock_selection, tecnica, fundamentos, plano, recom)

    # retorno
    return parecer_text, df, fundamentos

# Exemplo de universo (você pode ler de um arquivo ou manter uma lista)
DEFAULT_UNIVERSE = [
    "PETR4.SA","VALE3.SA","ITUB4.SA","BBDC4.SA","ABEV3.SA","BBAS3.SA","B3SA3.SA","LREN3.SA"
]

def score_tecnico_from_df(df):
    """Retorna pontuação técnica 0-100 (simples heurística)."""
    last = df.dropna().iloc[-1]
    score = 50.0

    price = last['Close']
    ma50 = last.get('ma50', np.nan)
    ma200 = last.get('ma200', np.nan)
    macd = last.get('macd', 0)
    macd_signal = last.get('macd_signal', 0)
    rsi = last.get('rsi', 50)
    vol30 = last.get('volatility_30d', 0.25)
    avgvol = df['Volume'].tail(30).mean()

    # tendência
    if not np.isnan(ma50) and not np.isnan(ma200):
        if price > ma50 > ma200:
            score += 18
        elif price < ma50 < ma200:
            score -= 18
        else:
            score += 0

    # MACD
    if macd > macd_signal:
        score += 10
    else:
        score -= 6

    # RSI penalidade (sobrecompra)
    if rsi > 75:
        score -= 12
    elif rsi < 25:
        score += 6
    else:
        score += 0

    # volatilidade penaliza
    if vol30 > 0.6:
        score -= 10
    elif vol30 < 0.2:
        score += 6

    # liquidez técnica (mais volume = mais score)
    if avgvol > 1e6:
        score += 6
    elif avgvol < 1e5:
        score -= 6

    return max(0, min(100, score))

def score_fundamental_from_info(info):
    """Retorna pontuação fundamental 0-100 (heurística)."""
    score = 50.0
    pe = info.get('trailingPE') or info.get('forwardPE') or None
    pb = info.get('priceToBook') or None
    dy = info.get('dividendYield') or 0
    debt_eq = info.get('debtToEquity') or None

    # P/E
    if pe is None:
        score -= 6
    else:
        if 5 <= pe <= 20:
            score += 12
        elif pe < 5:
            score += 6
        elif pe > 40:
            score -= 12

    # P/VP
    if pb:
        if pb < 1.5:
            score += 8
        elif pb > 3:
            score -= 6

    # dividendos
    if dy and dy > 0.02:
        score += min(8, dy*100)  # ex: 4% -> +4 (cap)
    # dívida
    if debt_eq and debt_eq < 1:
        score += 6
    elif debt_eq and debt_eq > 3:
        score -= 8

    return max(0, min(100, score))

def score_risco_liquidez(df):
    """Pontuação para risco e liquidez 0-100."""
    last = df.dropna().iloc[-1]
    vol30 = last.get('volatility_30d', 0.25)
    avgvol = df['Volume'].tail(30).mean()
    score = 50.0
    # volatilidade
    if vol30 > 0.6:
        score -= 15
    elif vol30 < 0.2:
        score += 10
    # liquidez
    if avgvol > 1e6:
        score += 10
    elif avgvol < 5e4:
        score -= 12
    return max(0, min(100, score))

def compute_combined_score(df, info):
    st = score_tecnico_from_df(df)
    sf = score_fundamental_from_info(info)
    sr = score_risco_liquidez(df)
    combined = 0.40*st + 0.35*sf + 0.25*sr
    return {
        "score_tecnico": round(st,1),
        "score_fund": round(sf,1),
        "score_risco": round(sr,1),
        "score_combined": round(combined,2)
    }

def monthly_selector(universe=DEFAULT_UNIVERSE, top_n=5, capital=10000, output_dir="/mnt/data"):
    """
    Executa seleção mensal.
    - universe: lista de tickers
    - top_n: quantas ações selecionar para aporte
    - capital: valor total disponível (R$)
    - output_dir: onde salvar CSV/relatório
    Retorna DataFrame com ranking e salva CSV em /mnt/data/monthly_reco_YYYYMMDD.csv
    """
    results = []
    failures = []
    today = dt.datetime.now().strftime("%Y%m%d")
    for ticker in universe:
        try:
            df = obter_dados_historicos(ticker, periodo='1y', intervalo='1d')
            df = calcular_indicadores_tecnicos(df)
            info = extrair_fundamentos(ticker)
            scores = compute_combined_score(df, info)

            # recomendação heurística (ajustável)
            sc = scores['score_combined']
            if sc >= 70:
                reco = "COMPRAR"
            elif sc >= 50:
                reco = "MANTER"
            elif sc >= 35:
                reco = "ESPERAR"
            else:
                reco = "VENDER"

            # plano de ação sugerido (entrada/stop/target)
            tecnica = interpretar_tecnica(df)
            plano = gerar_plano_acao(tecnica, info, capital=capital)

            avgvol = df['Volume'].tail(30).mean()
            last_price = df['Close'].dropna().iloc[-1]

            results.append({
                "ticker": ticker,
                "last_price": round(last_price,4),
                "avg_volume_30d": int(avgvol),
                "score_tecnico": scores['score_tecnico'],
                "score_fund": scores['score_fund'],
                "score_risco": scores['score_risco'],
                "score_combined": scores['score_combined'],
                "recommendation": reco,
                "entrada": plano['entrada'],
                "stop": plano['stop'],
                "target": plano['target'],
                "position_units": plano.get('size'),
            })
        except Exception as e:
            failures.append((ticker, str(e)))

    df_res = pd.DataFrame(results).sort_values(by='score_combined', ascending=False).reset_index(drop=True)

    # alocação simples proporcional aos scores dos top_n
    top_df = df_res.head(top_n).copy()
    if top_df.shape[0] > 0:
        total_score = top_df['score_combined'].sum()
        allocs = []
        for _, row in top_df.iterrows():
            weight = row['score_combined'] / total_score if total_score>0 else 1/top_df.shape[0]
            allocation_value = round(capital * weight, 2)
            units = None
            if row['last_price']>0:
                units = int(allocation_value / row['last_price'])
            allocs.append((allocation_value, units))
        top_df['allocation_value'] = [a for a,u in allocs]
        top_df['allocation_units'] = [u for a,u in allocs]
    else:
        top_df['allocation_value'] = []
        top_df['allocation_units'] = []

    # salvar CSV
    outpath = Path(output_dir) / f"monthly_reco_{today}.csv"
    top_df.to_csv(outpath, index=False)
    print(f"Relatório salvo em: {outpath}")

    # salvar relatório markdown resumido
    md_lines = []
    md_lines.append(f"# Recomendações mensais — {today}")
    md_lines.append(f"Capital disponível: R$ {capital:,.2f}")
    md_lines.append("")
    for idx, r in top_df.iterrows():
        md_lines.append(f"## {r['ticker']} — Score {r['score_combined']}")
        md_lines.append(f"- Recomendação: **{r['recommendation']}**")
        md_lines.append(f"- Preço atual: R$ {r['last_price']}")
        md_lines.append(f"- Entrada: R$ {r['entrada']}  — Stop: R$ {r['stop']}  — Alvo: R$ {r['target']}")
        md_lines.append(f"- Alocação sugerida: R$ {r['allocation_value']} (~{r['allocation_units']} unidades)")
        md_lines.append("")

    md_path = Path(output_dir) / f"monthly_reco_{today}.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print(f"Relatório markdown salvo em: {md_path}")
    if failures:
        print("Alguns tickers falharam:", failures)
    return top_df, outpath, md_path

#Exemplo de uso:
top_df, csv_path, md_path = monthly_selector(DEFAULT_UNIVERSE, top_n=3, capital=10000, output_dir="")
print(top_df.head())

# -------------------------------------------------
# Salve este bloco e execute no seu Colab / Jupyter

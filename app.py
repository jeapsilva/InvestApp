import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from financial_engine import (
    obter_dados_historicos,
    calcular_indicadores_tecnicos,
    extrair_fundamentos,
    interpretar_tecnica,
    gerar_plano_acao,
    decidir_recomendacao,
    formatar_parecer_markdown,
    monthly_selector,
)

st.set_page_config(page_title="IA Investimentos Brasil", layout="wide")

# ---------------------------
# Sidebar
# ---------------------------
st.sidebar.title("⚙️ Configurações")

capital = st.sidebar.number_input(
    "Capital disponível para aporte mensal (R$):",
    min_value=100.0,
    value=5000.0,
    step=100.0
)

tickers_input = st.sidebar.text_area(
    "Lista de ações (uma por linha):",
    "PETR4.SA\nVALE3.SA\nITUB4.SA\nBBDC4.SA\nABEV3.SA",
    height=200
)

top_n = st.sidebar.number_input("Número de ações para recomendar:", 1, 10, 3)

executar = st.sidebar.button("🚀 Gerar análise")

st.title("📈 IA – Seleção Mensal de Ações da B3")
st.markdown("Recomendador automático de aportes mensais usando análise técnica + fundamentalista + risco.")

# ---------------------------
# Execução
# ---------------------------
if executar:
    universe = [t.strip() for t in tickers_input.split("\n") if t.strip()]

    with st.spinner("Analisando ações... isso pode levar alguns segundos ⏳"):
        df_res, csv_path, md_path = monthly_selector(
            universe=universe,
            top_n=top_n,
            capital=capital,
            output_dir="."
        )

    st.success("Análise concluída! ⭐")

    # Resultado principal
    st.subheader("🏆 Top recomendações do mês")

    st.dataframe(df_res)

    # Download do CSV
    st.download_button(
        "📥 Baixar CSV",
        df_res.to_csv(index=False),
        file_name="recomendacoes_mensais.csv",
        mime="text/csv"
    )

    # Mostrar detalhes de cada ação
    st.subheader("📊 Detalhamento por ação")

    for _, row in df_res.iterrows():
        ticker = row["ticker"]
        st.markdown(f"## {ticker} — Score {row['score_combined']}")

        # Gráfico
        df_hist = obter_dados_historicos(ticker)
        df_hist = calcular_indicadores_tecnicos(df_hist)

        fig = go.Figure()
        fig.add_trace(go.Candlestick(
            x=df_hist.index,
            open=df_hist['Open'], high=df_hist['High'],
            low=df_hist['Low'], close=df_hist['Close'],
            name="Preço"
        ))
        fig.add_trace(go.Scatter(
            x=df_hist.index,
            y=df_hist["ma50"],
            name="MA50"
        ))
        fig.add_trace(go.Scatter(
            x=df_hist.index,
            y=df_hist["ma200"],
            name="MA200"
        ))

        st.plotly_chart(fig, use_container_width=True)

        st.markdown(f"**Recomendação:** {row['recommendation']}")
        st.markdown(f"- Entrada: **R$ {row['entrada']}**")
        st.markdown(f"- Stop: **R$ {row['stop']}**")
        st.markdown(f"- Alvo: **R$ {row['target']}**")
        st.markdown("---")

else:
    st.info("Configure as ações na barra lateral e clique em **Gerar análise**.")


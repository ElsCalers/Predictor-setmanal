import streamlit as st
import pandas as pd
import traceback

from src.data_loader import (
    download_data,
    load_data
)

from src.train_model import train
from src.predict import predict


# ===================================================
# CONFIGURACIÓ
# ===================================================

st.set_page_config(
    page_title="Els Calers",
    layout="wide"
)

st.title("Predictor setmanal basat en RF")

menu = st.sidebar.radio(
    "Menú",
    [
        "Adquisició",
        "Entrenament",
        "Predicció"
    ]
)

# ===================================================
# ADQUISICIÓ
# ===================================================

if menu == "Adquisició":

    st.header("Descàrrega de dades")

    ticker = st.text_input(
        "Ticker",
        "AAPL"
    )

    start = st.date_input(
        "Inici",
        value=pd.to_datetime("2021-01-01")
    )

    end = st.date_input(
        "Fi",
        value=pd.Timestamp.today()
    )

    if st.button("Descarregar"):

        try:

            with st.spinner(
                "Descarregant dades..."
            ):

                df = download_data(
                    ticker,
                    str(start),
                    str(end)
                )

            st.success(
                f"{len(df)} registres descarregats i arxivats a Google Cloud"
            )

            st.dataframe(
                df.tail(20)
            )

        except Exception as e:

            st.error(
                f"Error: {str(e)}"
            )

# ===================================================
# ENTRENAMENT
# ===================================================

elif menu == "Entrenament":

    st.header(
        "Entrenar model"
    )

    ticker = st.text_input(
        "Ticker",
        "AAPL"
    )

    if st.button(
        "Entrenar"
    ):

        try:

            with st.spinner(
                "Carregant dades..."
            ):

                df = load_data(
                    ticker
                )

            with st.spinner(
                "Entrenant model..."
            ):

                result = train(
                    df,
                    ticker
                )
    
                st.success(
                    f"Model {ticker.upper()} entrenat i arxivat a Google Cloud"
                )
    
                col1, col2, col3, col4 = st.columns(4)
    
                with col1:
                    st.metric(
                        "Accuracy",
                        f"{result['accuracy']:.3f}"
                    )
    
                with col2:
                    st.metric(
                        "Precision",
                        f"{result['precision']:.3f}"
                    )
    
                with col3:
                    st.metric(
                        "Recall",
                        f"{result['recall']:.3f}"
                    )
    
                with col4:
                    st.metric(
                        "F1",
                        f"{result['f1']:.3f}"
                    )
    
                st.subheader(
                    "Rellevància de les variables"
                )
    
                importance_df = pd.DataFrame(
                    result["feature_importance"].items(),
                    columns=[
                        "Feature",
                        "Importance"
                    ]
                )
                
                importance_df = importance_df.sort_values(
                    "Importance",
                    ascending=False
                )
                
                st.dataframe(
                    importance_df,
                    use_container_width=True
                )

        except Exception as e:

            st.error(
                f"Error: {str(e)}"
            )

# ===================================================
# PREDICCIÓ
# ===================================================

elif menu == "Predicció":

    st.header(
        "Generar prediccions"
    )

    ticker = st.text_input(
        "Ticker",
        "AAPL"
    )

    if st.button(
        "Generar"
    ):

        try:

            with st.spinner(
                "Generant prediccions..."
            ):

                df = load_data(
                    ticker
                )

                result = predict(
                    df,
                    ticker
                )

            st.dataframe(
                result.tail(20)
            )

            latest = result.iloc[-1]

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Probabilitat de pujada",
                    f"{latest['prob_up']:.2%}"
                )

            with col2:

                st.metric(
                    "Probabilitat de baixada",
                    f"{latest['prob_down']:.2%}"
                )

            if int(latest["signal"]) == 1:

                st.success(
                    "📈 COMPRAR"
                )

            else:

                st.error(
                    "📉 VENDRE"
                )

        except Exception as e:

            st.error(
                f"Error: {str(e)}"
            )
            st.code(
                traceback.format_exc()
            )

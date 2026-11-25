import pickle
from io import StringIO

import pandas as pd
import streamlit as st

from google.cloud import storage
from google.oauth2.service_account import Credentials


# =====================================================
# CLIENTE GCS
# =====================================================

def get_bucket():

    credentials = Credentials.from_service_account_info(
        dict(
            st.secrets["GCS_SERVICE_ACCOUNT"]
        )
    )

    client = storage.Client(
        credentials=credentials,
        project=st.secrets[
            "GCS_SERVICE_ACCOUNT"
        ]["project_id"]
    )

    return client.bucket(
        st.secrets["GCS_BUCKET"]
    )


# =====================================================
# DATAFRAMES
# =====================================================

def save_dataframe(
    df,
    filename
):

    bucket = get_bucket()

    blob = bucket.blob(
        f"data/{filename}"
    )

    blob.upload_from_string(
        df.to_csv(),
        content_type="text/csv"
    )


def load_dataframe(
    filename
):

    bucket = get_bucket()

    blob = bucket.blob(
        f"data/{filename}"
    )

    csv_content = blob.download_as_text()

    return pd.read_csv(
        StringIO(csv_content),
        index_col=0,
        parse_dates=True
    )


# =====================================================
# MODELOS
# =====================================================

def save_model(
    model,
    filename
):

    bucket = get_bucket()

    blob = bucket.blob(
        f"models/{filename}"
    )

    model_bytes = pickle.dumps(
        model
    )

    blob.upload_from_string(
        model_bytes,
        content_type="application/octet-stream"
    )


def load_model(
    filename
):

    bucket = get_bucket()

    blob = bucket.blob(
        f"models/{filename}"
    )

    model_bytes = blob.download_as_bytes()

    return pickle.loads(
        model_bytes
    )


# =====================================================
# UTILIDAD
# =====================================================

def file_exists(
    folder,
    filename
):

    bucket = get_bucket()

    blob = bucket.blob(
        f"{folder}/{filename}"
    )

    return blob.exists()

import io
import pickle

import pandas as pd
import streamlit as st

from google.oauth2.service_account import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import (
    MediaIoBaseUpload,
    MediaIoBaseDownload
)

# =====================================================
# DRIVE
# =====================================================

SCOPES = [
    "https://www.googleapis.com/auth/drive"
]


def get_drive():

    credentials = Credentials.from_service_account_info(
        dict(
            st.secrets["GOOGLE_SERVICE_ACCOUNT"]
        ),
        scopes=SCOPES
    )

    return build(
        "drive",
        "v3",
        credentials=credentials
    )


# =====================================================
# UTILIDADES
# =====================================================

def find_file(filename):

    service = get_drive()

    folder_id = st.secrets[
        "GOOGLE_DRIVE_FOLDER_ID"
    ]

    query = (
        f"name='{filename}' "
        f"and '{folder_id}' in parents "
        f"and trashed=false"
    )

    result = service.files().list(
        q=query,
        fields="files(id,name)"
    ).execute()

    files = result.get(
        "files",
        []
    )

    if files:
        return files[0]["id"]

    return None


# =====================================================
# DATAFRAME
# =====================================================

def save_dataframe(df, filename):

    service = get_drive()

    folder_id = st.secrets[
        "GOOGLE_DRIVE_FOLDER_ID"
    ]

    csv_content = df.to_csv()

    file_id = find_file(
        filename
    )

    media = MediaIoBaseUpload(
        io.BytesIO(
            csv_content.encode()
        ),
        mimetype="text/csv"
    )

    if file_id:

        service.files().update(
            fileId=file_id,
            media_body=media
        ).execute()

    else:

        metadata = {
            "name": filename,
            "parents": [folder_id]
        }

        service.files().create(
            body=metadata,
            media_body=media
        ).execute()


def load_dataframe(filename):

    service = get_drive()

    file_id = find_file(
        filename
    )

    if file_id is None:

        raise FileNotFoundError(
            filename
        )

    request = service.files().get_media(
        fileId=file_id
    )

    file_buffer = io.BytesIO()

    downloader = MediaIoBaseDownload(
        file_buffer,
        request
    )

    done = False

    while not done:

        _, done = downloader.next_chunk()

    file_buffer.seek(0)

    return pd.read_csv(
        file_buffer,
        index_col=0,
        parse_dates=True
    )


# =====================================================
# MODELOS
# =====================================================

def save_model(model, filename):

    service = get_drive()

    folder_id = st.secrets[
        "GOOGLE_DRIVE_FOLDER_ID"
    ]

    model_bytes = pickle.dumps(
        model
    )

    file_id = find_file(
        filename
    )

    media = MediaIoBaseUpload(
        io.BytesIO(model_bytes),
        mimetype="application/octet-stream"
    )

    if file_id:

        service.files().update(
            fileId=file_id,
            media_body=media
        ).execute()

    else:

        metadata = {
            "name": filename,
            "parents": [folder_id]
        }

        service.files().create(
            body=metadata,
            media_body=media
        ).execute()


def load_model(filename):

    service = get_drive()

    file_id = find_file(
        filename
    )

    if file_id is None:

        raise FileNotFoundError(
            filename
        )

    request = service.files().get_media(
        fileId=file_id
    )

    file_buffer = io.BytesIO()

    downloader = MediaIoBaseDownload(
        file_buffer,
        request
    )

    done = False

    while not done:

        _, done = downloader.next_chunk()

    file_buffer.seek(0)

    return pickle.load(
        file_buffer
    )

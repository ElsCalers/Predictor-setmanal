import json
import pickle
import tempfile

from io import StringIO, BytesIO

import pandas as pd
import streamlit as st

from pydrive2.auth import GoogleAuth
from pydrive2.drive import GoogleDrive
from google.oauth2.service_account import Credentials


# =====================================================
# CONFIGURACIÓN
# =====================================================

DATA_FOLDER = "data"
MODELS_FOLDER = "modelsRFweekly"


# =====================================================
# DRIVE
# =====================================================

def get_drive():

    service_account_info = json.loads(
        st.secrets["GOOGLE_SERVICE_ACCOUNT"]
    )

    scopes = [
        "https://www.googleapis.com/auth/drive"
    ]

    credentials = Credentials.from_service_account_info(
        service_account_info,
        scopes=scopes
    )

    gauth = GoogleAuth()

    gauth.credentials = credentials

    return GoogleDrive(gauth)


# =====================================================
# CARPETAS
# =====================================================

def get_or_create_folder(
    drive,
    folder_name,
    parent_id
):

    query = (
        f"'{parent_id}' in parents "
        f"and title='{folder_name}' "
        f"and mimeType='application/vnd.google-apps.folder' "
        f"and trashed=false"
    )

    folders = drive.ListFile(
        {"q": query}
    ).GetList()

    if folders:

        return folders[0]["id"]

    folder = drive.CreateFile({
        "title": folder_name,
        "mimeType":
        "application/vnd.google-apps.folder",
        "parents": [
            {"id": parent_id}
        ]
    })

    folder.Upload()

    return folder["id"]


def get_storage_folders():

    drive = get_drive()

    root_folder_id = st.secrets[
        "GOOGLE_DRIVE_FOLDER_ID"
    ]

    data_folder_id = get_or_create_folder(
        drive,
        DATA_FOLDER,
        root_folder_id
    )

    models_folder_id = get_or_create_folder(
        drive,
        MODELS_FOLDER,
        root_folder_id
    )

    return (
        drive,
        data_folder_id,
        models_folder_id
    )


# =====================================================
# UTILIDADES
# =====================================================

def find_file(
    drive,
    folder_id,
    filename
):

    query = (
        f"'{folder_id}' in parents "
        f"and title='{filename}' "
        f"and trashed=false"
    )

    files = drive.ListFile(
        {"q": query}
    ).GetList()

    if files:

        return files[0]

    return None


# =====================================================
# DATAFRAMES
# =====================================================

def save_dataframe(
    df,
    filename
):

    drive, data_folder_id, _ = (
        get_storage_folders()
    )

    csv_content = df.to_csv()

    existing = find_file(
        drive,
        data_folder_id,
        filename
    )

    if existing:

        existing.SetContentString(
            csv_content
        )

        existing.Upload()

    else:

        file = drive.CreateFile({
            "title": filename,
            "parents": [
                {"id": data_folder_id}
            ]
        })

        file.SetContentString(
            csv_content
        )

        file.Upload()


def load_dataframe(
    filename
):

    drive, data_folder_id, _ = (
        get_storage_folders()
    )

    file = find_file(
        drive,
        data_folder_id,
        filename
    )

    if file is None:

        raise FileNotFoundError(
            filename
        )

    content = file.GetContentString()

    return pd.read_csv(
        StringIO(content),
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

    drive, _, models_folder_id = (
        get_storage_folders()
    )

    model_bytes = pickle.dumps(
        model
    )

    existing = find_file(
        drive,
        models_folder_id,
        filename
    )

    with tempfile.NamedTemporaryFile(
        delete=False
    ) as tmp:

        tmp.write(
            model_bytes
        )

        tmp.flush()

        if existing:

            existing.SetContentFile(
                tmp.name
            )

            existing.Upload()

        else:

            file = drive.CreateFile({
                "title": filename,
                "parents": [
                    {
                        "id":
                        models_folder_id
                    }
                ]
            })

            file.SetContentFile(
                tmp.name
            )

            file.Upload()


def load_model(
    filename
):

    drive, _, models_folder_id = (
        get_storage_folders()
    )

    file = find_file(
        drive,
        models_folder_id,
        filename
    )

    if file is None:

        raise FileNotFoundError(
            filename
        )

    with tempfile.NamedTemporaryFile(
        delete=False
    ) as tmp:

        file.GetContentFile(
            tmp.name
        )

        tmp.flush()

        with open(
            tmp.name,
            "rb"
        ) as f:

            return pickle.load(f)

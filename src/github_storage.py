import base64
import pickle
import requests
from io import StringIO

import pandas as pd
import streamlit as st

from github import Github
from github.GithubException import UnknownObjectException


def get_repo():

    token = st.secrets["GITHUB_TOKEN"]
    repo_name = st.secrets["GITHUB_REPO"]

    github = Github(token)

    return github.get_repo(repo_name)


# ==================================================
# DATAFRAMES
# ==================================================

def save_dataframe(df, filename):

    repo = get_repo()

    path = f"data/{filename}"

    csv_content = df.to_csv()

    try:

        existing = repo.get_contents(path)

        repo.update_file(
            path=path,
            message=f"Update {filename}",
            content=csv_content,
            sha=existing.sha
        )

    except UnknownObjectException:

        repo.create_file(
            path=path,
            message=f"Create {filename}",
            content=csv_content
        )


def load_dataframe(filename):

    repo = get_repo()

    path = f"data/{filename}"

    file = repo.get_contents(path)

    csv_content = file.decoded_content.decode("utf-8")

    return pd.read_csv(
        StringIO(csv_content),
        index_col=0,
        parse_dates=True
    )


# ==================================================
# MODELOS
# ==================================================

def save_model(model, filename):

    repo = get_repo()

    path = f"models/{filename}"

    model_bytes = pickle.dumps(model)

    content = base64.b64encode(
        model_bytes
    ).decode("ascii")

    try:

        existing = repo.get_contents(path)

        repo.update_file(
            path=path,
            message=f"Update {filename}",
            content=content,
            sha=existing.sha
        )

    except Exception:

        repo.create_file(
            path=path,
            message=f"Create {filename}",
            content=content
        )

def load_model(filename):

    repo = get_repo()

    path = f"models/{filename}"

    file = repo.get_contents(path)

    response = requests.get(
        file.download_url
    )

    response.raise_for_status()

    encoded_model = response.text

    model_bytes = base64.b64decode(
        encoded_model
    )

    return pickle.loads(
        model_bytes
    )





from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report
)

from src.feature_engineering import (
    add_features,
    FEATURES
)

from src.gcs_storage import (
    save_model
)


def train(df, ticker):

    ticker = ticker.upper()

    df = add_features(df)

    X = df[FEATURES]
    y = df["target"]

    target_distribution = (
        y.value_counts(normalize=True)
        .sort_index()
        .to_dict()
    )

    split = int(len(df) * 0.8)

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]

    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    model = RandomForestClassifier(
        n_estimators=1000,
        max_depth=12,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_train,
        y_train
    )

    pred = model.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        pred
    )
    
    balanced_accuracy = balanced_accuracy_score(
        y_test,
        pred
    )
    
    precision_macro = precision_score(
        y_test,
        pred,
        average="macro",
        zero_division=0
    )
    
    recall_macro = recall_score(
        y_test,
        pred,
        average="macro",
        zero_division=0
    )
    
    f1_macro = f1_score(
        y_test,
        pred,
        average="macro",
        zero_division=0
    )
    
    conf_matrix = confusion_matrix(
        y_test,
        pred
    )
    
    class_report = classification_report(
        y_test,
        pred,
        target_names=[
            "BAJA",
            "NEUTRAL",
            "SUBE"
        ],
        output_dict=True
    )

    feature_importance = dict(
        sorted(
            zip(
                FEATURES,
                model.feature_importances_
            ),
            key=lambda x: x[1],
            reverse=True
        )
    )


    save_model(
        model,
        f"{ticker}.pkl"
    )

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision": precision_macro,
        "recall": recall_macro,
        "f1": f1_macro,
        "confusion_matrix": conf_matrix.tolist(),
        "classification_report": class_report,
        "target_distribution": target_distribution,
        "feature_importance": feature: importance
        }
    }


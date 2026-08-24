"""
preprocess.py
-------------
Loads the NSL-KDD intrusion detection dataset, cleans it, encodes categorical
features, scales numerical features, and encodes the target label.

The NSL-KDD dataset has 41 features + 1 class label + 1 difficulty score.
Download links (place files in the data/ folder):
    KDDTrain+.txt  -> https://www.unb.ca/cic/datasets/nsl.html
    KDDTest+.txt   -> https://www.unb.ca/cic/datasets/nsl.html
(Also mirrored on Kaggle as "NSL-KDD" — search that name if the UNB link is slow.)
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Column names (NSL-KDD has no header row in the raw .txt files)
# ---------------------------------------------------------------------------
COLUMN_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted",
    "num_root", "num_file_creations", "num_shells", "num_access_files",
    "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty"
]

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]

# Mapping from the ~40 fine-grained NSL-KDD attack names to 5 broad categories.
# Anything not listed defaults to "normal" being handled separately.
ATTACK_CATEGORY_MAP = {
    "normal": "normal",
    # DoS
    "back": "dos", "land": "dos", "neptune": "dos", "pod": "dos",
    "smurf": "dos", "teardrop": "dos", "apache2": "dos", "udpstorm": "dos",
    "processtable": "dos", "mailbomb": "dos",
    # Probe
    "satan": "probe", "ipsweep": "probe", "nmap": "probe", "portsweep": "probe",
    "mscan": "probe", "saint": "probe",
    # R2L (remote to local)
    "guess_passwd": "r2l", "ftp_write": "r2l", "imap": "r2l", "phf": "r2l",
    "multihop": "r2l", "warezmaster": "r2l", "warezclient": "r2l",
    "spy": "r2l", "xlock": "r2l", "xsnoop": "r2l", "snmpguess": "r2l",
    "snmpgetattack": "r2l", "httptunnel": "r2l", "sendmail": "r2l",
    "named": "r2l",
    # U2R (user to root)
    "buffer_overflow": "u2r", "loadmodule": "u2r", "rootkit": "u2r",
    "perl": "u2r", "sqlattack": "u2r", "xterm": "u2r", "ps": "u2r",
}


def load_raw(train_path: str, test_path: str):
    """Read the raw NSL-KDD text files into pandas DataFrames."""
    train_df = pd.read_csv(train_path, names=COLUMN_NAMES)
    test_df = pd.read_csv(test_path, names=COLUMN_NAMES)
    return train_df, test_df


def add_attack_category(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse the fine-grained 'label' column into 5 broad categories."""
    df = df.copy()
    df["label"] = df["label"].str.strip()
    df["attack_category"] = df["label"].map(ATTACK_CATEGORY_MAP).fillna("r2l")
    return df


def preprocess(
    train_path: str,
    test_path: str,
    save_dir: str = "models",
    binary: bool = True,
):
    """
    Full preprocessing pipeline.

    Parameters
    ----------
    binary : bool
        If True -> target is 0 (normal) / 1 (attack).
        If False -> target is multiclass: normal, dos, probe, r2l, u2r.

    Returns
    -------
    X_train, X_test, y_train, y_test, num_classes
    """
    os.makedirs(save_dir, exist_ok=True)

    train_df, test_df = load_raw(train_path, test_path)
    train_df = add_attack_category(train_df)
    test_df = add_attack_category(test_df)

    # Drop the difficulty column, it's not a real feature
    train_df = train_df.drop(columns=["difficulty"])
    test_df = test_df.drop(columns=["difficulty"])

    # ---- Encode categorical feature columns ----
    encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        combined = pd.concat([train_df[col], test_df[col]], axis=0)
        le.fit(combined)
        train_df[col] = le.transform(train_df[col])
        # unseen categories in test set -> map to a fallback value
        test_df[col] = test_df[col].apply(
            lambda x: x if x in le.classes_ else le.classes_[0]
        )
        test_df[col] = le.transform(test_df[col])
        encoders[col] = le

    # ---- Build target labels ----
    if binary:
        y_train_raw = (train_df["label"] != "normal").astype(int)
        y_test_raw = (test_df["label"] != "normal").astype(int)
        num_classes = 2
        label_encoder = None
    else:
        label_encoder = LabelEncoder()
        label_encoder.fit(train_df["attack_category"])
        y_train_raw = label_encoder.transform(train_df["attack_category"])
        y_test_raw = label_encoder.transform(
            test_df["attack_category"].apply(
                lambda x: x if x in label_encoder.classes_ else "normal"
            )
        )
        num_classes = len(label_encoder.classes_)

    # ---- Feature matrix ----
    drop_cols = ["label", "attack_category"]
    X_train = train_df.drop(columns=drop_cols).values.astype(np.float32)
    X_test = test_df.drop(columns=drop_cols).values.astype(np.float32)

    # ---- Scale features ----
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # ---- Persist encoders/scaler so predict.py can reuse them ----
    joblib.dump(scaler, os.path.join(save_dir, "scaler.pkl"))
    joblib.dump(encoders, os.path.join(save_dir, "categorical_encoders.pkl"))
    if label_encoder is not None:
        joblib.dump(label_encoder, os.path.join(save_dir, "label_encoder.pkl"))

    feature_columns = [c for c in train_df.columns if c not in drop_cols]
    joblib.dump(feature_columns, os.path.join(save_dir, "feature_columns.pkl"))

    return X_train, X_test, y_train_raw.values, y_test_raw.values, num_classes

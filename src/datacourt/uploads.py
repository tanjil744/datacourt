"""Validated in-memory model and CSV inputs. Never loads pickle or executes uploaded code."""

import base64
import binascii
import csv
import hashlib
import io
import warnings
from zipfile import ZipFile

import numpy as np
import skops.io as sio
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_is_fitted

from datacourt.cases import Case

MAX_MODEL_BYTES = 10 * 1024 * 1024
MAX_CSV_BYTES = 2 * 1024 * 1024
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
CLASSIFIERS = (LogisticRegression, DecisionTreeClassifier, RandomForestClassifier)
# Explicitly reviewed sklearn Cython tree state, required by tree/forest models.
# Never turn a file's entire unknown-type list into an automatic trust grant.
TRUSTED_INTERNAL_TYPES = {"sklearn.tree._tree.Tree"}


def read_csv(text, target):
    if not isinstance(text, str) or len(text.encode("utf-8")) > MAX_CSV_BYTES:
        raise ValueError("Each CSV must be UTF-8 text no larger than 2 MB")
    try:
        reader = csv.reader(io.StringIO(text.lstrip("\ufeff")), strict=True)
        headers = next(reader)
        if not headers or len(headers) > 101 or any(not name.strip() for name in headers):
            raise ValueError("CSV needs named columns and at most 100 numeric features")
        if len(set(headers)) != len(headers) or target not in headers:
            raise ValueError("CSV columns must be unique and include the selected target")
        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(headers) or len(rows) >= 10000:
                raise ValueError("CSV rows must match the header; the limit is 10,000 rows per split")
            rows.append([float(value) for value in row])
        if not rows:
            raise ValueError("CSV must contain data records")
        values = np.asarray(rows, dtype=float)
        index = headers.index(target)
        features = tuple(name for name in headers if name != target)
        return features, np.delete(values, index, axis=1), values[:, index]
    except (StopIteration, csv.Error, OverflowError) as error:
        raise ValueError("CSV must have a header and consistent numeric records") from error
    except ValueError as error:
        raise ValueError(f"Invalid CSV: {error}") from error


def load_model(encoded, name):
    if not isinstance(name, str) or not name.lower().endswith(".skops") or len(name) > 200:
        raise ValueError("Choose a .skops model file (pickle, joblib and Python files are not accepted)")
    try:
        if not isinstance(encoded, str) or len(encoded) > MAX_MODEL_BYTES * 4 // 3 + 4:
            raise ValueError("Model must be no larger than 10 MB")
        blob = base64.b64decode(encoded, validate=True)
        if not blob or len(blob) > MAX_MODEL_BYTES:
            raise ValueError("Model must be non-empty and no larger than 10 MB")
        with ZipFile(io.BytesIO(blob)) as archive:
            entries = archive.infolist()
            if len(entries) > 20000 or sum(item.file_size for item in entries) > 64 * 1024 * 1024:
                raise ValueError("Expanded model exceeds the 64 MB inspection limit")
        unknown = sio.get_untrusted_types(data=blob)
        if set(unknown) - TRUSTED_INTERNAL_TYPES:
            raise ValueError("The model contains unsupported or unknown types; export a supported built-in classifier")
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            estimator = sio.loads(blob, trusted=sorted(TRUSTED_INTERNAL_TYPES))
        final = estimator
        if type(estimator) is Pipeline:
            if len(estimator.steps) != 2 or type(estimator.steps[0][1]) is not StandardScaler:
                raise ValueError("Supported pipelines contain StandardScaler followed by a supported classifier")
            final = estimator.steps[-1][1]
        if type(final) not in CLASSIFIERS:
            raise ValueError("Upload LogisticRegression, DecisionTreeClassifier or RandomForestClassifier")
        if getattr(final, "n_estimators", 1) > 1000 or (getattr(final, "max_iter", 1) or 1) > 10000:
            raise ValueError("This local demo supports at most 1,000 trees or 10,000 training iterations")
        check_is_fitted(estimator)
        if not np.array_equal(estimator.classes_, [0, 1]):
            raise ValueError("The fitted model must use the two class labels 0 and 1")
        return estimator, hashlib.sha256(blob).hexdigest()
    except (ValueError, binascii.Error) as error:
        raise ValueError(str(error)) from error
    except InconsistentVersionWarning as error:
        raise ValueError("Export the model using the same scikit-learn version as this DataCourt installation") from error
    except Exception as error:
        raise ValueError("Cannot read this model. Export a fitted supported classifier with skops.io.dump") from error


def prepare_upload(config):
    allowed = {"model_name", "model_base64", "train_csv", "test_csv", "target",
               "unavailable_features", "seed", "retrain"}
    if not isinstance(config, dict) or set(config) - allowed:
        raise ValueError("Invalid upload configuration")
    seed, target = config.get("seed", 42), config.get("target")
    if type(seed) is not int or not 0 <= seed <= 4294967295:
        raise ValueError("Seed must be a whole number from 0 to 4294967295")
    if not isinstance(target, str) or not target or len(target) > 200:
        raise ValueError("Enter the exact target-column name")
    unavailable = config.get("unavailable_features", [])
    if not isinstance(unavailable, list) or not all(isinstance(item, str) for item in unavailable):
        raise ValueError("Unavailable features must be a list of column names")
    if type(config.get("retrain", False)) is not bool:
        raise ValueError("Choose evaluation only or refit experiments")
    train_features, x_train, y_train = read_csv(config.get("train_csv"), target)
    test_features, x_test, y_test = read_csv(config.get("test_csv"), target)
    if train_features != test_features:
        raise ValueError("Train and test CSVs must have the same feature names in the same order")
    case = Case("your-data", seed, x_train, x_test, y_train, y_test,
                train_features, tuple(dict.fromkeys(unavailable)))
    estimator, digest = load_model(config.get("model_base64"), config.get("model_name"))
    if getattr(estimator, "n_features_in_", None) != len(case.features):
        raise ValueError("The model's expected feature count does not match the CSVs")
    names = getattr(estimator, "feature_names_in_", None)
    if names is not None and list(names) != list(case.features):
        raise ValueError("CSV feature names/order do not match the model's training schema")
    metadata = {"model_type": type(estimator).__name__, "sha256": digest,
                "training_rows": len(y_train), "test_rows": len(y_test), "features": list(case.features),
                "target": target, "training_provenance": "user_declared_not_verified",
                "mode": "refit_experiments" if config.get("retrain", False) else "evaluation_only"}
    return case, estimator, metadata

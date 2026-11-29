
import sqlite3
from contextlib import closing
from pathlib import Path

import mlflow
import yaml
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "mlflow.db"
DESTINATION = ROOT / "mlflow_portable.db"
ARTIFACTS = ROOT / "registry_artifacts"
MODEL_NAME = "Surat_Bus_Delay_Predictor_Final"


def restore_registry():
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)

    if DESTINATION.exists():
        raise FileExistsError(
            "Portable database already exists. Back it up before recreating."
        )

    exports = {}

    # Validate exported artifacts before creating the database.
    for version in (1, 2):
        folder = ARTIFACTS / f"v{version}"

        for filename in (
            "MLmodel",
            "model.pkl",
            "conda.yaml",
            "python_env.yaml",
            "requirements.txt"
        ):
            artifact = folder / filename

            if not artifact.is_file() or artifact.stat().st_size == 0:
                raise FileNotFoundError(
                    f"Missing or empty artifact: {artifact}"
                )

        metadata = yaml.safe_load(
            (folder / "MLmodel").read_text(encoding="utf-8")
        )

        if not isinstance(metadata, dict):
            raise ValueError(f"Invalid MLmodel metadata: {folder}")

        for key in ("model_id", "run_id"):
            value = metadata.get(key)

            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"Missing or invalid {key} in {folder}"
                )

        exports[version] = (folder, metadata)

    try:
        # Copy the original database without modifying it.
        with closing(
            sqlite3.connect(SOURCE.as_uri() + "?mode=ro", uri=True)
        ) as source:
            with closing(sqlite3.connect(DESTINATION)) as destination:
                source.backup(destination)

        # Update portable database paths.
        with closing(sqlite3.connect(DESTINATION)) as conn:
            conn.row_factory = sqlite3.Row

            with conn:
                rows = conn.execute(
                    """
                    SELECT version, source, run_id
                    FROM model_versions
                    WHERE name = ? AND workspace = ?
                    ORDER BY version
                    """,
                    (MODEL_NAME, "default")
                ).fetchall()

                if [row["version"] for row in rows] != [1, 2]:
                    raise RuntimeError(
                        "Expected registry versions 1 and 2"
                    )

                for row in rows:
                    version = row["version"]
                    folder, metadata = exports[version]

                    model_id = metadata["model_id"]

                    if row["source"] != f"models:/{model_id}":
                        raise RuntimeError("Model ID mismatch")

                    if row["run_id"] != metadata["run_id"]:
                        raise RuntimeError("Run ID mismatch")

                    artifact_uri = folder.resolve().as_uri()

                    updated = conn.execute(
                        """
                        UPDATE logged_models
                        SET artifact_location = ?
                        WHERE model_id = ? AND source_run_id = ?
                        """,
                        (artifact_uri, model_id, row["run_id"])
                    )

                    if updated.rowcount != 1:
                        raise RuntimeError("Logged model not found")

                    updated = conn.execute(
                        """
                        UPDATE model_versions
                        SET storage_location = ?
                        WHERE name = ? AND version = ? AND workspace = ?
                        """,
                        (artifact_uri, MODEL_NAME, version, "default")
                    )

                    if updated.rowcount != 1:
                        raise RuntimeError("Registry update failed")

                    print(f"Restored version {version}: {artifact_uri}")

                integrity = conn.execute(
                    "PRAGMA integrity_check"
                ).fetchone()[0]

                if integrity != "ok":
                    raise RuntimeError(
                        "Database integrity check failed"
                    )

        # Verify restored models through MLflow.
        tracking_uri = "sqlite:///" + DESTINATION.as_posix()
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_registry_uri(tracking_uri)

        client = MlflowClient()

        champion = client.get_model_version_by_alias(
            MODEL_NAME, "champion"
        )

        if str(champion.version) != "2":
            raise RuntimeError("Unexpected champion version")

        for version in (1, 2):
            mlflow.pyfunc.load_model(
                f"models:/{MODEL_NAME}/{version}"
            )
            print(f"Version {version} loaded successfully")

        mlflow.pyfunc.load_model(
            f"models:/{MODEL_NAME}@champion"
        )

        print("Champion loaded successfully")
        print("Champion version:", champion.version)
        print("Portable database:", DESTINATION)
        print("Original database preserved")
        print("REGISTRY RESTORATION SUCCESSFUL")

    except Exception:
        print("Restoration failed. Original database preserved.")

        # Remove incomplete portable database and SQLite sidecar files.
        for suffix in ("", "-wal", "-shm", "-journal"):
            incomplete_file = Path(str(DESTINATION) + suffix)

            try:
                incomplete_file.unlink(missing_ok=True)
            except OSError as cleanup_error:
                print(
                    f"Could not remove {incomplete_file}: "
                    f"{cleanup_error}"
                )

        raise


if __name__ == "__main__":
    restore_registry()

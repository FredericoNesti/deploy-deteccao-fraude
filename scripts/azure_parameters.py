"""Gera parâmetros ARM sem interpolar conteúdo não confiável no shell."""

import argparse
import hashlib
import json
import os
from pathlib import Path


def parameters(release, environment):
    names = {
        "appName": "AZURE_CONTAINER_APP_NAME",
        "location": "AZURE_LOCATION",
        "environmentId": "AZURE_CONTAINERAPPS_ENVIRONMENT_ID",
        "identityId": "AZURE_RUNTIME_IDENTITY_ID",
        "identityClientId": "AZURE_RUNTIME_CLIENT_ID",
        "image": "IMAGE",
        "acrServer": "ACR_SERVER",
        "storageAccountUrl": "MODEL_STORAGE_ACCOUNT_URL",
        "storageContainer": "MODEL_STORAGE_CONTAINER",
        "commit": "GITHUB_SHA",
    }
    values = {name: environment[key] for name, key in names.items()}
    values.update(
        manifestBlob=release["manifest_blob"], manifestSha256=release["manifest_sha256"]
    )
    values["defaultModelName"] = release.get("default_model_name") or environment.get(
        "DEFAULT_MODEL_NAME", ""
    )
    fingerprint = hashlib.sha256(
        json.dumps(values, sort_keys=True).encode()
    ).hexdigest()[:12]
    values["revisionSuffix"] = f"sha-{values['commit'][:8]}-{fingerprint}"
    return {
        "$schema": "https://schema.management.azure.com/schemas/2019-04-01/deploymentParameters.json#",
        "contentVersion": "1.0.0.0",
        "parameters": {key: {"value": value} for key, value in values.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(
            parameters(json.loads(args.release_file.read_text()), os.environ), indent=2
        )
    )

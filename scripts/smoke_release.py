"""Verifica a release realmente atendida, evitando aceitar uma revisão antiga saudável."""

import argparse
import json
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def request(url, commit, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = Request(url, data=data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=15) as response:
        if response.headers.get("X-Release-Commit") != commit:
            raise ValueError("URL ainda está servindo outra release.")
        return json.load(response)


def check(url, commit, manifest, payload, default_model=None):
    ready = request(f"{url}/health/ready", commit)
    expected = manifest["models"]
    if ready["status"] != "ready" or set(ready["loaded_models"]) != set(expected):
        raise ValueError("Readiness não confirma todos os aliases aprovados.")
    models = request(f"{url}/v1/models", commit)["models"]
    by_name = {model["model_name"]: model for model in models}
    for name, reference in expected.items():
        metadata = by_name[name]
        if (
            metadata["model_version"] != reference["model_version"]
            or metadata["model_sha256"] != reference["files"][metadata["model_file"]]
        ):
            raise ValueError(f"Versão ou checksum diferente no modelo {name}.")
        result = request(
            f"{url}/v1/predict",
            commit,
            {
                "model_name": name,
                "transaction": payload["transaction"],
                "threshold": metadata["threshold"],
            },
        )
        if (
            result["model_name"] != name
            or result["model_version"] != metadata["model_version"]
            or not 0 <= result["fraud_probability"] <= 1
            or result["prediction"] not in (0, 1)
        ):
            raise ValueError(f"Resposta de inferência inconsistente para {name}.")
    if default_model:
        default = request(
            f"{url}/v1/predict", commit, {"transaction": payload["transaction"]}
        )
        if default["model_name"] != default_model:
            raise ValueError(
                "A revisão não está usando o joblib padrão escolhido no deploy."
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--default-model")
    args = parser.parse_args()
    error = None
    for attempt in range(60):
        try:
            check(
                args.url.rstrip("/"),
                args.commit,
                json.loads(args.manifest.read_text()),
                json.loads(args.payload.read_text()),
                args.default_model,
            )
            print(
                f"Release {args.commit} pronta; todos os modelos responderam: {args.url}"
            )
            break
        except (HTTPError, URLError, TimeoutError, ValueError, KeyError) as exc:
            error = exc
            print(f"Tentativa {attempt + 1}/60: {exc}", flush=True)
            if attempt == 59:
                raise SystemExit(f"Smoke test falhou: {error}") from exc
            time.sleep(10)

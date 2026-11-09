"""The model provider: compile the model, then serve it to one end client.

    uv run provider.py compile   # compile the model on Belfort
    uv run provider.py serve     # mint a client token and start a GPU deploy
    uv run provider.py serve --dev   # testing only: the gateway chooses the seed

Both are safe to run again: a model already compiled from the same MLIR is
reused, not compiled again.
"""

import hashlib
import sys
from datetime import timedelta
from pathlib import Path

import belfort_ml
from mnist import load_model, test_images

NAME = "quickstart_mnist"
# client.py on this machine reads the token from here; it exists while serve
# runs.
TOKEN_FILE = Path(".client-token")


def compiled_model(provider: belfort_ml.Provider) -> belfort_ml.Model:
    images, _ = test_images()
    # The last 512 test images; client.py sends the first ones.
    calibration = list(images[-512:].split(1))
    artifacts = belfort_ml.compile(
        load_model(), calibration[0], NAME, "./build", calibration_inputs=calibration
    )
    return provider.models.get(
        name=NAME, create_from=artifacts, timeout=1800, use_composite_relu=False
    )


def hand_over(token: str, seed: str | None = None) -> None:
    """Write the token, and a developer-mode seed where client.py looks for it."""
    TOKEN_FILE.touch(mode=0o600)
    TOKEN_FILE.write_text(token)
    export = f"  export BELFORT_CLIENT_TOKEN={token}\n"
    if seed is not None:
        digest = hashlib.sha256(token.encode()).hexdigest()[:12]
        seed_file = Path(f".secret-seed-{digest}")
        seed_file.touch(mode=0o600)
        seed_file.write_text(seed)
        export += f"  export BELFORT_CLIENT_SECRET_SEED={seed}\n"
    print(
        f"\nStart client.py now. On this machine it reads the token from"
        f" {TOKEN_FILE}.\nOn another machine, run this before client.py:\n{export}",
        flush=True,
    )


def serve(model: belfort_ml.Model, dev: bool = False) -> None:
    TOKEN_FILE.unlink(missing_ok=True)  # a killed earlier run may have left one
    try:
        token = None if dev else model.create_client(label="quickstart")
        if token is not None:
            hand_over(token.token)
            # The GPU bills from here, so start it only once the client's keys
            # are in.
            model.wait_for_keys(token)
            print("Keys uploaded. Starting the deploy; Ctrl-C stops it.", flush=True)
        with model.deploy(
            key_set=token,
            max_lifetime=timedelta(minutes=30),
            timeout=1800,
            dev_mode=dev,
        ) as deploy:
            if dev:
                # The gateway supplies the developer seed and a client token.
                assert deploy.client_token is not None
                hand_over(deploy.client_token, deploy.secret_seed)
            input("Deploy ready. Press Enter to stop it...")
    finally:
        TOKEN_FILE.unlink(missing_ok=True)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    dev = sys.argv[2:] == ["--dev"]
    if command not in ("compile", "serve") or (sys.argv[2:] and not dev):
        sys.exit(__doc__)
    with belfort_ml.Provider() as provider:  # reads BELFORT_API_KEY
        model = compiled_model(provider)
        if command == "compile":
            print(f"{NAME} is compiled ({model.id})")
        else:
            serve(model, dev)

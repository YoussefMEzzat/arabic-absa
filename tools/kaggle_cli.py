"""Run the Kaggle CLI on this Windows machine.

Two local problems are fixed here (and only here):
1. SSL interception on this PC: use the Windows certificate store (truststore).
2. A stale legacy key in ~/.kaggle/kaggle.json is tried before the valid OAuth
   login in ~/.kaggle/credentials.json. Pointing KAGGLE_CONFIG_DIR at an empty
   folder hides the stale key, so the OAuth login is used.
Usage: python tools/kaggle_cli.py kernels list --mine
"""
import os
import sys
import truststore

truststore.inject_into_ssl()
os.environ.setdefault("KAGGLE_CONFIG_DIR", os.path.expanduser("~/.kaggle_oauth_only"))


def refresh_oauth_token():
    """3. The CLI kept sending an expired OAuth access token (401). Refresh it with the stored refresh token."""
    from datetime import datetime, timedelta, timezone
    from kagglesdk import KaggleClient
    from kagglesdk.kaggle_creds import KaggleCredentials
    with KaggleClient() as client:
        creds = KaggleCredentials.load(client=client)
        exp = creds and creds._access_token_expiration
        if creds and (exp is None or exp - timedelta(minutes=5) < datetime.now(timezone.utc)):
            creds.refresh_access_token()
            creds.save()


refresh_oauth_token()
sys.argv[0] = "kaggle"
from kaggle.cli import main  # noqa: E402

main()

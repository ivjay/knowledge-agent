"""Publisher MCP server: dry_run, Bluesky, and X posting.

Safety rules (enforced in code, not prompt):
- Refuses any post not in 'approved' state
- Enforces daily post cap
- Kill switch halts all publishing
- Defaults to dry_run

Posts to X carry no URL to minimize cost ($0.015 per post without URL).
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import httpx
from mcp.server import MCPServer

from qa_agent.config import get_settings
from qa_agent.evidence.store import EvidenceStore

server = MCPServer(name="publisher", description="Publish approved posts to dry run, Bluesky, or X.")


@server.tool(
    name="publish",
    description="Publish an approved post. Refuses if not approved, capped, or killed.",
)
async def publish(post_id: str, target: str = "dry_run") -> dict:
    """Publish a post to the given target."""
    settings = get_settings()
    store = EvidenceStore()

    # 1. Kill switch
    if settings.control.kill_switch:
        return {"published": False, "reason": "Kill switch is active"}

    # 2. Post exists
    post = store.get_post(post_id)
    if not post:
        return {"published": False, "reason": f"Post {post_id} not found"}

    # 3. MUST be approved
    if post["state"] != "approved":
        return {
            "published": False,
            "reason": f"Post is in '{post['state']}' state, not 'approved'. "
                      "Only approved posts can be published.",
        }

    # 4. Target validation
    if target not in ("dry_run", "bluesky", "x"):
        return {"published": False, "reason": f"Invalid target: {target}"}

    # 5. Daily cap
    today = datetime.now(timezone.utc).date().isoformat()
    conn = store._conn
    published_today = conn.execute(
        "SELECT COUNT(*) as cnt FROM posts WHERE state = 'published' AND published_at LIKE ?",
        (f"{today}%",),
    ).fetchone()["cnt"]

    if published_today >= settings.control.daily_post_cap:
        return {"published": False, "reason": f"Daily cap ({settings.control.daily_post_cap}) reached"}

    # Dispatch to target
    if target == "dry_run":
        return _publish_dry_run(store, post)
    elif target == "bluesky":
        return await _publish_bluesky(store, post)
    elif target == "x":
        return await _publish_x(store, post)

    return {"published": False, "reason": "Unknown target"}


def _publish_dry_run(store: EvidenceStore, post: dict) -> dict:
    """Log the post without sending it anywhere."""
    store.update_post_state(post["id"], "published")
    return {
        "published": True,
        "target": "dry_run",
        "post_text": post["text"],
        "note": "Dry run: post logged but not sent.",
    }


async def _publish_bluesky(store: EvidenceStore, post: dict) -> dict:
    """Publish to Bluesky via the AT Protocol.

    Requires BLUESKY_HANDLE and BLUESKY_APP_PASSWORD in .env.
    """
    handle = os.getenv("BLUESKY_HANDLE", "")
    password = os.getenv("BLUESKY_APP_PASSWORD", "")

    if not handle or not password:
        return {
            "published": False,
            "reason": "BLUESKY_HANDLE and BLUESKY_APP_PASSWORD not configured",
        }

    try:
        async with httpx.AsyncClient() as client:
            # Create session
            auth_resp = await client.post(
                "https://bsky.social/xrpc/com.atproto.server.createSession",
                json={"identifier": handle, "password": password},
            )
            auth_resp.raise_for_status()
            session = auth_resp.json()
            access_jwt = session["accessJwt"]
            did = session["did"]

            # Create post
            now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            record = {
                "$type": "app.bsky.feed.post",
                "text": post["text"],
                "createdAt": now,
            }

            post_resp = await client.post(
                "https://bsky.social/xrpc/com.atproto.repo.createRecord",
                headers={"Authorization": f"Bearer {access_jwt}"},
                json={
                    "repo": did,
                    "collection": "app.bsky.feed.post",
                    "record": record,
                },
            )
            post_resp.raise_for_status()
            result = post_resp.json()

            store.update_post_state(post["id"], "published")
            return {
                "published": True,
                "target": "bluesky",
                "post_text": post["text"],
                "uri": result.get("uri", ""),
            }

    except Exception as e:
        return {"published": False, "reason": f"Bluesky error: {e}"}


async def _publish_x(store: EvidenceStore, post: dict) -> dict:
    """Publish to X (Twitter) via API v2.

    Requires X_API_KEY, X_API_SECRET, X_ACCESS_TOKEN, X_ACCESS_SECRET.
    Posts carry no URL to keep cost at $0.015 per post.
    """
    api_key = os.getenv("X_API_KEY", "")
    api_secret = os.getenv("X_API_SECRET", "")
    access_token = os.getenv("X_ACCESS_TOKEN", "")
    access_secret = os.getenv("X_ACCESS_SECRET", "")

    if not all([api_key, api_secret, access_token, access_secret]):
        return {
            "published": False,
            "reason": "X API credentials not configured (X_API_KEY, X_API_SECRET, X_ACCESS_TOKEN, X_ACCESS_SECRET)",
        }

    try:
        # OAuth 1.0a signing for X API v2
        import hashlib
        import hmac
        import time
        import urllib.parse
        import uuid

        url = "https://api.twitter.com/2/tweets"
        method = "POST"
        body = json.dumps({"text": post["text"]})

        # OAuth parameters
        oauth_nonce = uuid.uuid4().hex
        oauth_timestamp = str(int(time.time()))

        oauth_params = {
            "oauth_consumer_key": api_key,
            "oauth_nonce": oauth_nonce,
            "oauth_signature_method": "HMAC-SHA256",
            "oauth_timestamp": oauth_timestamp,
            "oauth_token": access_token,
            "oauth_version": "1.0",
        }

        # Create signature base string
        param_string = "&".join(
            f"{urllib.parse.quote(k, safe='')}={urllib.parse.quote(v, safe='')}"
            for k, v in sorted(oauth_params.items())
        )
        base_string = f"{method}&{urllib.parse.quote(url, safe='')}&{urllib.parse.quote(param_string, safe='')}"
        signing_key = f"{urllib.parse.quote(api_secret, safe='')}&{urllib.parse.quote(access_secret, safe='')}"

        signature = hmac.new(
            signing_key.encode(),
            base_string.encode(),
            hashlib.sha256,
        ).digest()

        import base64
        oauth_signature = base64.b64encode(signature).decode()
        oauth_params["oauth_signature"] = oauth_signature

        auth_header = "OAuth " + ", ".join(
            f'{k}="{urllib.parse.quote(v, safe="")}"'
            for k, v in sorted(oauth_params.items())
        )

        async with httpx.AsyncClient() as client:
            resp = await client.post(
                url,
                headers={
                    "Authorization": auth_header,
                    "Content-Type": "application/json",
                },
                content=body,
            )
            resp.raise_for_status()
            result = resp.json()

            store.update_post_state(post["id"], "published")
            return {
                "published": True,
                "target": "x",
                "post_text": post["text"],
                "tweet_id": result.get("data", {}).get("id", ""),
            }

    except Exception as e:
        return {"published": False, "reason": f"X API error: {e}"}

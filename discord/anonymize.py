"""Destructively strip user identity from DiscordChatExporter JSON exports, in place.

    python anonymize.py export1.json [export2.json ...]

Every user id becomes a salted-hash pseudonym (u_xxxxxxxxxx, or bot_xxxxxxxxxx for bots). The
salt lives only in memory, so the mapping is unrecoverable; pass every file from one export batch
in a single call if pseudonyms need to agree across files (e.g. channel + its threads).

Removed: usernames, nicknames, avatars, role lists, reaction user lists (counts kept).
Rewritten: @mentions of known users inside message text.
Deleted from disk: avatar images that --media exports saved next to the json (<file>.json_Files/).
Kept: message/channel/guild ids (needed to join threads to their parent posts), content, attachments.
"""

import hashlib
import hmac
import json
import os
import re
import secrets
import sys

SALT = secrets.token_bytes(32)


def pseudonym(user):
    h = hmac.new(SALT, str(user["id"]).encode(), hashlib.sha256).hexdigest()[:10]
    return ("bot_" if user.get("isBot") else "u_") + h


def is_user(o):
    return isinstance(o, dict) and "id" in o and "discriminator" in o


def collect_users(o, out):
    if is_user(o):
        out[o["id"]] = o
    if isinstance(o, dict):
        for v in o.values():
            collect_users(v, out)
    elif isinstance(o, list):
        for v in o:
            collect_users(v, out)


def scrub_user(user):
    p = pseudonym(user)
    return {"id": p, "name": p, "isBot": bool(user.get("isBot"))}


def mention_rewriter(users):
    """Replace '@<name or nickname>' and raw '<@id>' with the pseudonym; longest name first."""
    by_name = {}
    for u in users.values():
        for n in (u.get("name"), u.get("nickname")):
            if n:
                by_name[n] = pseudonym(u)
    names = sorted(by_name, key=len, reverse=True)
    # a name must end at a non-word char so a short username can't eat into a longer word
    at_re = re.compile("@(" + "|".join(map(re.escape, names)) + r")(?!\w)") if names else None
    ids = {str(u["id"]): pseudonym(u) for u in users.values()}

    def rewrite(text):
        text = re.sub(r"<@!?(\d+)>", lambda m: "@" + ids.get(m.group(1), "u_unknown"), text)
        if at_re:
            text = at_re.sub(lambda m: "@" + by_name[m.group(1)], text)
        return text

    return rewrite


def scrub_users(o):
    """Replace every user object at any depth (author, mentions, interaction.user, ...)."""
    if is_user(o):
        return scrub_user(o)
    if isinstance(o, dict):
        return {k: scrub_users(v) for k, v in o.items()}
    if isinstance(o, list):
        return [scrub_users(v) for v in o]
    return o


def scrub_message(msg, rewrite):
    msg.update(scrub_users(msg))
    for r in msg.get("reactions", []):
        r.pop("users", None)
    msg["content"] = rewrite(msg.get("content", ""))
    for e in msg.get("embeds", []):
        for k in ("title", "description"):
            if e.get(k):
                e[k] = rewrite(e[k])
        e.pop("author", None)
        e.pop("footer", None)


def local_media(o, out, avatars):
    """Collect '<json>_Files/...' paths, split into avatar files and everything else."""
    if isinstance(o, dict):
        for k, v in o.items():
            if isinstance(v, str) and "_Files/" in v:
                (avatars if k == "avatarUrl" else out).add(v)
            else:
                local_media(v, out, avatars)
    elif isinstance(o, list):
        for v in o:
            local_media(v, out, avatars)


def main(paths):
    docs = [json.load(open(p, encoding="utf-8")) for p in paths]
    users = {}
    for d in docs:
        collect_users(d, users)

    # avatar files sit beside the json; resolve per file, and spare any also used as real media
    avatars, other = set(), set()
    for p, d in zip(paths, docs):
        a, o = set(), set()
        local_media(d, o, a)
        base = os.path.dirname(os.path.abspath(p))
        avatars |= {os.path.join(base, x) for x in a}
        other |= {os.path.join(base, x) for x in o}
    rewrite = mention_rewriter(users)
    for d in docs:
        for msg in d["messages"]:
            scrub_message(msg, rewrite)

    # nothing that identified a user may survive anywhere; check every file before writing any,
    # since a half-written batch can't be finished consistently once the salt is gone
    blobs = [json.dumps(d, ensure_ascii=False, indent=2) for d in docs]
    for p, blob in zip(paths, blobs):
        leaked = [i for i in users if f'"{i}"' in blob or f"@{i}" in blob]
        assert not leaked, f"{p}: {len(leaked)} user ids survived"
        assert "cdn.discordapp.com/avatars" not in blob and '"avatarUrl"' not in blob, f"{p}: avatars survived"
    for p, d, blob in zip(paths, docs, blobs):
        with open(p, "w", encoding="utf-8") as f:
            f.write(blob)
        print(f"{p}: {len(d['messages'])} messages scrubbed")
    removed = 0
    for a in avatars - other:
        if os.path.exists(a):
            os.remove(a)
            removed += 1
    print(f"{len(users)} distinct users pseudonymized, {removed} avatar files deleted")


if __name__ == "__main__":
    main(sys.argv[1:])

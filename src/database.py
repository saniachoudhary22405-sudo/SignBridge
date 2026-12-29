"""SQLite persistent storage for SignBridge users and real-time chat history."""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from werkzeug.security import check_password_hash, generate_password_hash

AVATAR_COLORS = ("is-purple", "is-teal", "is-rose", "is-soft")


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class ChatDatabase:
    """Thread-safe SQLite repository for users, conversations, and messages."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    display_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    avatar_color TEXT NOT NULL DEFAULT 'is-teal',
                    created_at TEXT NOT NULL,
                    last_seen TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sender_id INTEGER NOT NULL,
                    recipient_id INTEGER NOT NULL,
                    body TEXT NOT NULL DEFAULT '',
                    message_type TEXT NOT NULL DEFAULT 'text',
                    from_sign INTEGER NOT NULL DEFAULT 0,
                    attachment_name TEXT,
                    attachment_url TEXT,
                    attachment_mime TEXT,
                    status TEXT NOT NULL DEFAULT 'sent',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (sender_id) REFERENCES users (id) ON DELETE CASCADE,
                    FOREIGN KEY (recipient_id) REFERENCES users (id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_pair_time
                    ON messages (sender_id, recipient_id, id);
                CREATE INDEX IF NOT EXISTS idx_messages_recipient_status
                    ON messages (recipient_id, status);
                """
            )
            conn.commit()

    @staticmethod
    def _serialize_user(row: sqlite3.Row, online: bool = False) -> dict[str, Any]:
        return {
            "id": int(row["id"]),
            "username": str(row["username"]),
            "display_name": str(row["display_name"]),
            "avatar_color": str(row["avatar_color"]),
            "online": bool(online),
            "last_seen": str(row["last_seen"]),
        }

    @staticmethod
    def _serialize_message(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": int(row["id"]),
            "sender_id": int(row["sender_id"]),
            "recipient_id": int(row["recipient_id"]),
            "body": str(row["body"]),
            "message_type": str(row["message_type"]),
            "from_sign": bool(row["from_sign"]),
            "attachment_name": row["attachment_name"],
            "attachment_url": row["attachment_url"],
            "attachment_mime": row["attachment_mime"],
            "status": str(row["status"]),
            "created_at": str(row["created_at"]),
        }

    def register_user(self, username: str, display_name: str, password: str) -> dict[str, Any]:
        clean_username = (username or "").strip().lower()
        clean_display = (display_name or "").strip() or clean_username

        if len(clean_username) < 3 or len(clean_username) > 24:
            raise ValueError("Username must be between 3 and 24 characters.")
        if not all(ch.isalnum() or ch in ("_", ".", "-") for ch in clean_username):
            raise ValueError("Username may only contain letters, numbers, underscores, dots, or hyphens.")
        if len(clean_display) > 40:
            raise ValueError("Display name must be 40 characters or fewer.")
        if len(password or "") < 4:
            raise ValueError("Password must be at least 4 characters.")

        now = utc_now_iso()
        avatar_color = AVATAR_COLORS[sum(ord(c) for c in clean_username) % len(AVATAR_COLORS)]
        pw_hash = generate_password_hash(password)

        with self._lock, self._connect() as conn:
            try:
                cur = conn.execute(
                    """
                    INSERT INTO users (username, display_name, password_hash, avatar_color, created_at, last_seen)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (clean_username, clean_display, pw_hash, avatar_color, now, now),
                )
                conn.commit()
            except sqlite3.IntegrityError as exc:
                raise ValueError("That username is already taken.") from exc

            row = conn.execute("SELECT * FROM users WHERE id = ?", (cur.lastrowid,)).fetchone()
            return self._serialize_user(row, online=True)

    def authenticate_user(self, username: str, password: str) -> Optional[dict[str, Any]]:
        clean_username = (username or "").strip().lower()
        if not clean_username or not password:
            return None

        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE username = ?", (clean_username,)).fetchone()
            if row is None or not check_password_hash(row["password_hash"], password):
                return None
            now = utc_now_iso()
            conn.execute("UPDATE users SET last_seen = ? WHERE id = ?", (now, row["id"]))
            conn.commit()
            return self._serialize_user(row, online=True)

    def get_user_by_id(self, user_id: int, online: bool = False) -> Optional[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (int(user_id),)).fetchone()
            return self._serialize_user(row, online=online) if row is not None else None

    def update_last_seen(self, user_id: int) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE users SET last_seen = ? WHERE id = ?", (utc_now_iso(), int(user_id)))
            conn.commit()

    def list_conversations(
        self,
        current_user_id: int,
        online_user_ids: set[int],
        query: str = "",
    ) -> list[dict[str, Any]]:
        """Return contacts with last message preview, timestamp, unread count, and online status."""
        search = (query or "").strip().lower()
        like_term = f"%{search}%"

        with self._lock, self._connect() as conn:
            if search:
                rows = conn.execute(
                    """
                    SELECT DISTINCT u.*
                    FROM users u
                    LEFT JOIN messages m
                        ON (m.sender_id = u.id AND m.recipient_id = ?)
                        OR (m.sender_id = ? AND m.recipient_id = u.id)
                    WHERE u.id != ?
                      AND (
                          LOWER(u.username) LIKE ?
                          OR LOWER(u.display_name) LIKE ?
                          OR LOWER(COALESCE(m.body, '')) LIKE ?
                      )
                    ORDER BY LOWER(u.display_name) ASC
                    """,
                    (current_user_id, current_user_id, current_user_id, like_term, like_term, like_term),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM users WHERE id != ? ORDER BY LOWER(display_name) ASC",
                    (current_user_id,),
                ).fetchall()

            items: list[dict[str, Any]] = []
            for row in rows:
                peer_id = int(row["id"])
                last_msg = conn.execute(
                    """
                    SELECT * FROM messages
                    WHERE (sender_id = ? AND recipient_id = ?)
                       OR (sender_id = ? AND recipient_id = ?)
                    ORDER BY id DESC
                    LIMIT 1
                    """,
                    (current_user_id, peer_id, peer_id, current_user_id),
                ).fetchone()
                unread_row = conn.execute(
                    """
                    SELECT COUNT(*) AS cnt FROM messages
                    WHERE sender_id = ? AND recipient_id = ? AND status != 'read'
                    """,
                    (peer_id, current_user_id),
                ).fetchone()

                user_data = self._serialize_user(row, online=(peer_id in online_user_ids))
                user_data["unread_count"] = int(unread_row["cnt"]) if unread_row else 0
                user_data["last_message"] = self._serialize_message(last_msg) if last_msg else None
                items.append(user_data)

        # Sort conversations with recent messages first, then online users, then alphabetical.
        items.sort(
            key=lambda u: (
                0 if u["last_message"] else 1,
                -(u["last_message"]["id"] if u["last_message"] else 0),
                0 if u["online"] else 1,
                u["display_name"].lower(),
            )
        )
        return items

    def create_message(
        self,
        sender_id: int,
        recipient_id: int,
        body: str = "",
        from_sign: bool = False,
        attachment_name: Optional[str] = None,
        attachment_url: Optional[str] = None,
        attachment_mime: Optional[str] = None,
        status: str = "sent",
    ) -> dict[str, Any]:
        clean_body = (body or "").strip()
        if not clean_body and not attachment_url:
            raise ValueError("Message cannot be empty.")

        if attachment_url:
            msg_type = "image" if (attachment_mime or "").startswith("image/") else "file"
        elif from_sign:
            msg_type = "sign"
        else:
            msg_type = "text"

        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            recipient = conn.execute("SELECT id FROM users WHERE id = ?", (int(recipient_id),)).fetchone()
            if recipient is None:
                raise ValueError("Recipient user does not exist.")

            cur = conn.execute(
                """
                INSERT INTO messages (
                    sender_id, recipient_id, body, message_type, from_sign,
                    attachment_name, attachment_url, attachment_mime, status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(sender_id),
                    int(recipient_id),
                    clean_body,
                    msg_type,
                    1 if from_sign else 0,
                    attachment_name,
                    attachment_url,
                    attachment_mime,
                    status if status in ("sent", "delivered", "read") else "sent",
                    now,
                ),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM messages WHERE id = ?", (cur.lastrowid,)).fetchone()
            return self._serialize_message(row)

    def get_conversation_messages(self, user_a: int, user_b: int, limit: int = 200) -> list[dict[str, Any]]:
        safe_limit = max(1, min(500, int(limit)))
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM (
                    SELECT * FROM messages
                    WHERE (sender_id = ? AND recipient_id = ?)
                       OR (sender_id = ? AND recipient_id = ?)
                    ORDER BY id DESC
                    LIMIT ?
                )
                ORDER BY id ASC
                """,
                (int(user_a), int(user_b), int(user_b), int(user_a), safe_limit),
            ).fetchall()
            return [self._serialize_message(r) for r in rows]

    def mark_conversation_read(self, recipient_id: int, sender_id: int) -> list[int]:
        """Mark unread messages sent by sender_id to recipient_id as read."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id FROM messages
                WHERE sender_id = ? AND recipient_id = ? AND status != 'read'
                """,
                (int(sender_id), int(recipient_id)),
            ).fetchall()
            ids = [int(r["id"]) for r in rows]
            if ids:
                placeholders = ",".join("?" for _ in ids)
                conn.execute(
                    f"UPDATE messages SET status = 'read' WHERE id IN ({placeholders})",
                    ids,
                )
                conn.commit()
            return ids

    def mark_delivered_for_recipient(self, recipient_id: int) -> dict[int, list[int]]:
        """Upgrade all 'sent' messages for a newly-online user to 'delivered'.

        Returns mapping of {sender_id: [message_ids]}.
        """
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, sender_id FROM messages WHERE recipient_id = ? AND status = 'sent'",
                (int(recipient_id),),
            ).fetchall()
            if not rows:
                return {}

            by_sender: dict[int, list[int]] = {}
            ids: list[int] = []
            for row in rows:
                msg_id = int(row["id"])
                sender_id = int(row["sender_id"])
                ids.append(msg_id)
                by_sender.setdefault(sender_id, []).append(msg_id)

            placeholders = ",".join("?" for _ in ids)
            conn.execute(
                f"UPDATE messages SET status = 'delivered' WHERE id IN ({placeholders})",
                ids,
            )
            conn.commit()
            return by_sender

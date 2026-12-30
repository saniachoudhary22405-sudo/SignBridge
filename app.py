"""SignBridge - AI-Powered Sign Language Communication Platform.

Phase 3: Flask + Flask-SocketIO server combining:
- MediaPipe single-/dual-hand tracking & real ML model loader (Phase 2)
- SQLite persistent users & message history (Phase 3)
- Real-time Socket.IO private messaging, presence, typing, delivery/read receipts
- Safe image/file attachment uploads
- pyttsx3 offline text-to-speech API
"""
from src.main import app

from __future__ import annotations

import mimetypes
import os
import secrets
import string
import threading
import uuid
from pathlib import Path
from typing import Any, Optional

from flask import Flask, jsonify, render_template, request, send_from_directory, session
from flask_socketio import SocketIO, emit, join_room
from werkzeug.utils import secure_filename

from src.camera import decode_base64_image
from src.database import ChatDatabase
from src.sign_detector import SignDetector, SignModelWrapper
from src.tts_service import TTSService

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "signbridge.db"
SECRET_KEY_PATH = DATA_DIR / ".secret_key"

ALLOWED_UPLOAD_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp",
    ".pdf", ".txt", ".doc", ".docx", ".csv",
}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp"}


def load_or_create_secret_key() -> str:
    env_key = os.environ.get("SIGNBRIDGE_SECRET_KEY")
    if env_key:
        return env_key
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if SECRET_KEY_PATH.exists():
        stored = SECRET_KEY_PATH.read_text(encoding="utf-8").strip()
        if stored:
            return stored
    generated = secrets.token_hex(32)
    SECRET_KEY_PATH.write_text(generated, encoding="utf-8")
    return generated


def generate_call_code() -> str:
    """Generate a readable call code in the format SB-XXXX-XX."""
    alphabet = string.ascii_uppercase + string.digits
    part1 = "".join(secrets.choice(alphabet) for _ in range(4))
    part2 = "".join(secrets.choice(alphabet) for _ in range(2))
    return f"SB-{part1}-{part2}"


def user_room(user_id: int) -> str:
    return f"user:{int(user_id)}"


def create_app(db_path: Optional[Path] = None) -> tuple[Flask, SocketIO]:
    """Application factory returning (Flask app, SocketIO instance)."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

    app = Flask(
        __name__,
        template_folder=str(BASE_DIR / "templates"),
        static_folder=str(BASE_DIR / "static"),
    )
    app.config["SECRET_KEY"] = load_or_create_secret_key()
    app.config["JSON_SORT_KEYS"] = False
    app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB request limit
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

    socketio = SocketIO(app, async_mode="threading", cors_allowed_origins="*")
    chat_db = ChatDatabase(db_path or DB_PATH)

    # Presence tracking: {user_id: {socket_id, ...}} and reverse {socket_id: user_id}
    presence_lock = threading.Lock()
    online_sockets: dict[int, set[str]] = {}
    socket_to_user: dict[str, int] = {}

    # Lazy MediaPipe detector & TTS
    detector_lock = threading.Lock()
    detector_holder: dict[str, Optional[SignDetector]] = {"instance": None}
    model_probe = SignModelWrapper(MODELS_DIR)
    tts_service = TTSService()

    def get_detector() -> SignDetector:
        with detector_lock:
            if detector_holder["instance"] is None:
                detector_holder["instance"] = SignDetector(models_dir=MODELS_DIR)
            return detector_holder["instance"]

    def online_user_ids() -> set[int]:
        with presence_lock:
            return {uid for uid, sids in online_sockets.items() if sids}

    def is_user_online(user_id: int) -> bool:
        with presence_lock:
            return bool(online_sockets.get(int(user_id)))

    def current_user() -> Optional[dict[str, Any]]:
        uid = session.get("user_id")
        if uid is None:
            return None
        return chat_db.get_user_by_id(int(uid), online=True)

    def current_model_status() -> dict[str, Any]:
        return (
            detector_holder["instance"].model_wrapper.status()
            if detector_holder["instance"] is not None
            else model_probe.reload()
        )

    def deliver_message_event(sender_id: int, recipient_id: int, message: dict[str, Any]) -> None:
        socketio.emit("chat:message", message, to=user_room(recipient_id))
        socketio.emit("chat:message", message, to=user_room(sender_id))

    # Expose helpers for tests / Phase 4-5 extensions
    app.extensions["chat_db"] = chat_db
    app.extensions["socketio"] = socketio

    # ------------------------------------------------------------------------
    # Pages & Health
    # ------------------------------------------------------------------------

    @app.route("/")
    def index() -> str:
        status = current_model_status()
        return render_template(
            "index.html",
            phase="Phase 3",
            model_available=status["model_available"],
            model_loaded=status["model_loaded"],
            model_name=status["model_name"],
            model_files=status["model_files"],
            model_load_error=status["load_error"],
            initial_call_code=generate_call_code(),
        )

    @app.route("/api/health")
    def api_health():
        status = current_model_status()
        dataset_files = (
            sorted(p.name for p in DATA_DIR.iterdir() if p.is_file() and not p.name.startswith("."))
            if DATA_DIR.exists()
            else []
        )
        return jsonify(
            {
                "status": "online",
                "app": "SignBridge",
                "phase": 4,
                "model_available": status["model_available"],
                "model_loaded": status["model_loaded"],
                "model_name": status["model_name"],
                "model_files": status["model_files"],
                "load_error": status["load_error"],
                "dataset_count": len(dataset_files),
                "online_users": len(online_user_ids()),
                "features": {
                    "ui_shell": True,
                    "browser_tts": True,
                    "server_tts": tts_service.available,
                    "camera_preview": True,
                    "mediapipe_tracking": True,
                    "ml_recognition": status["model_loaded"],
                    "realtime_chat": True,
                    "sign_to_chat": True,
                    "webrtc_video": False,
                },
            }
        )

    # ------------------------------------------------------------------------
    # Authentication Endpoints
    # ------------------------------------------------------------------------

    @app.route("/api/auth/me")
    def api_auth_me():
        user = current_user()
        if user is None:
            return jsonify({"authenticated": False, "user": None})
        return jsonify({"authenticated": True, "user": user})

    @app.route("/api/auth/register", methods=["POST"])
    def api_auth_register():
        payload = request.get_json(silent=True) or {}
        username = str(payload.get("username", ""))
        display_name = str(payload.get("display_name", ""))
        password = str(payload.get("password", ""))

        try:
            user = chat_db.register_user(username, display_name, password)
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

        session["user_id"] = user["id"]
        socketio.emit("chat:directory_changed", {"user_id": user["id"]})
        return jsonify({"ok": True, "user": user}), 201

    @app.route("/api/auth/login", methods=["POST"])
    def api_auth_login():
        payload = request.get_json(silent=True) or {}
        username = str(payload.get("username", ""))
        password = str(payload.get("password", ""))

        user = chat_db.authenticate_user(username, password)
        if user is None:
            return jsonify({"ok": False, "error": "Invalid username or password."}), 401

        session["user_id"] = user["id"]
        return jsonify({"ok": True, "user": user})

    @app.route("/api/auth/logout", methods=["POST"])
    def api_auth_logout():
        uid = session.pop("user_id", None)
        if uid is not None:
            chat_db.update_last_seen(int(uid))
        return jsonify({"ok": True})

    # ------------------------------------------------------------------------
    # Chat REST Endpoints
    # ------------------------------------------------------------------------

    @app.route("/api/chat/users")
    def api_chat_users():
        user = current_user()
        if user is None:
            return jsonify({"ok": False, "error": "Authentication required."}), 401

        query = request.args.get("q", "")
        contacts = chat_db.list_conversations(
            current_user_id=user["id"],
            online_user_ids=online_user_ids(),
            query=query,
        )
        return jsonify({"ok": True, "users": contacts})

    @app.route("/api/chat/messages/<int:peer_id>")
    def api_chat_messages(peer_id: int):
        user = current_user()
        if user is None:
            return jsonify({"ok": False, "error": "Authentication required."}), 401

        peer = chat_db.get_user_by_id(peer_id, online=is_user_online(peer_id))
        if peer is None:
            return jsonify({"ok": False, "error": "User not found."}), 404

        messages = chat_db.get_conversation_messages(user["id"], peer_id)
        read_ids = chat_db.mark_conversation_read(recipient_id=user["id"], sender_id=peer_id)
        if read_ids:
            socketio.emit(
                "chat:read_receipt",
                {"reader_id": user["id"], "message_ids": read_ids},
                to=user_room(peer_id),
            )
        return jsonify({"ok": True, "peer": peer, "messages": messages})

    @app.route("/api/chat/messages", methods=["POST"])
    def api_chat_send_rest():
        user = current_user()
        if user is None:
            return jsonify({"ok": False, "error": "Authentication required."}), 401

        payload = request.get_json(silent=True) or {}
        try:
            recipient_id = int(payload.get("recipient_id", 0))
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "Invalid recipient_id."}), 400

        if recipient_id == user["id"]:
            return jsonify({"ok": False, "error": "Cannot send a message to yourself."}), 400

        status = "delivered" if is_user_online(recipient_id) else "sent"
        try:
            msg = chat_db.create_message(
                sender_id=user["id"],
                recipient_id=recipient_id,
                body=str(payload.get("body", "")),
                from_sign=bool(payload.get("from_sign", False)),
                attachment_name=payload.get("attachment_name"),
                attachment_url=payload.get("attachment_url"),
                attachment_mime=payload.get("attachment_mime"),
                status=status,
            )
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

        deliver_message_event(user["id"], recipient_id, msg)
        return jsonify({"ok": True, "message": msg}), 201

    @app.route("/api/chat/upload", methods=["POST"])
    def api_chat_upload():
        user = current_user()
        if user is None:
            return jsonify({"ok": False, "error": "Authentication required."}), 401

        file = request.files.get("file")
        if file is None or not file.filename:
            return jsonify({"ok": False, "error": "No file selected."}), 400

        original_name = secure_filename(file.filename) or "attachment"
        ext = Path(original_name).suffix.lower()
        if ext not in ALLOWED_UPLOAD_EXTENSIONS:
            return jsonify({"ok": False, "error": f"Unsupported file type: {ext or 'unknown'}"}), 400

        stored_name = f"{uuid.uuid4().hex}{ext}"
        dest = UPLOADS_DIR / stored_name
        file.save(str(dest))

        if dest.stat().st_size > 5 * 1024 * 1024:
            dest.unlink(missing_ok=True)
            return jsonify({"ok": False, "error": "File exceeds the 5 MB upload limit."}), 400

        mime_type = mimetypes.guess_type(original_name)[0] or "application/octet-stream"
        return jsonify(
            {
                "ok": True,
                "attachment_name": original_name,
                "attachment_url": f"/uploads/{stored_name}",
                "attachment_mime": mime_type,
                "is_image": ext in IMAGE_EXTENSIONS,
            }
        )

    @app.route("/uploads/<path:filename>")
    def serve_upload(filename: str):
        safe_name = Path(filename).name
        ext = Path(safe_name).suffix.lower()
        response = send_from_directory(
            str(UPLOADS_DIR),
            safe_name,
            as_attachment=(ext not in IMAGE_EXTENSIONS),
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    # ------------------------------------------------------------------------
    # Socket.IO Real-Time Messaging Events
    # ------------------------------------------------------------------------

    @socketio.on("connect")
    def handle_connect():
        uid = session.get("user_id")
        if uid is None:
            return False  # Reject unauthenticated socket connections cleanly.

        user_id = int(uid)
        join_room(user_room(user_id))

        became_online = False
        with presence_lock:
            sids = online_sockets.setdefault(user_id, set())
            if not sids:
                became_online = True
            sids.add(request.sid)
            socket_to_user[request.sid] = user_id

        if became_online:
            socketio.emit("chat:presence", {"user_id": user_id, "online": True})
            delivered_map = chat_db.mark_delivered_for_recipient(user_id)
            for sender_id, msg_ids in delivered_map.items():
                socketio.emit(
                    "chat:delivered_receipt",
                    {"recipient_id": user_id, "message_ids": msg_ids},
                    to=user_room(sender_id),
                )

        emit("chat:connected", {"user_id": user_id, "online_user_ids": list(online_user_ids())})

    @socketio.on("disconnect")
    def handle_disconnect():
        with presence_lock:
            user_id = socket_to_user.pop(request.sid, None)
            if user_id is None:
                return
            sids = online_sockets.get(user_id)
            if sids:
                sids.discard(request.sid)
                if not sids:
                    del online_sockets[user_id]
                    went_offline = True
                else:
                    went_offline = False
            else:
                went_offline = False

        if went_offline:
            chat_db.update_last_seen(user_id)
            socketio.emit("chat:presence", {"user_id": user_id, "online": False})

    @socketio.on("chat:send")
    def handle_chat_send(payload):
        uid = session.get("user_id")
        if uid is None:
            emit("chat:error", {"error": "Authentication required."})
            return

        sender_id = int(uid)
        data = payload if isinstance(payload, dict) else {}
        try:
            recipient_id = int(data.get("recipient_id", 0))
        except (TypeError, ValueError):
            emit("chat:error", {"error": "Invalid recipient."})
            return

        if recipient_id == sender_id:
            emit("chat:error", {"error": "Cannot message yourself."})
            return

        status = "delivered" if is_user_online(recipient_id) else "sent"
        try:
            message = chat_db.create_message(
                sender_id=sender_id,
                recipient_id=recipient_id,
                body=str(data.get("body", "")),
                from_sign=bool(data.get("from_sign", False)),
                attachment_name=data.get("attachment_name"),
                attachment_url=data.get("attachment_url"),
                attachment_mime=data.get("attachment_mime"),
                status=status,
            )
        except ValueError as exc:
            emit("chat:error", {"error": str(exc)})
            return

        deliver_message_event(sender_id, recipient_id, message)

    @socketio.on("chat:typing")
    def handle_chat_typing(payload):
        uid = session.get("user_id")
        if uid is None or not isinstance(payload, dict):
            return
        try:
            recipient_id = int(payload.get("recipient_id", 0))
        except (TypeError, ValueError):
            return
        socketio.emit(
            "chat:typing",
            {
                "from_user_id": int(uid),
                "is_typing": bool(payload.get("is_typing", False)),
            },
            to=user_room(recipient_id),
        )

    @socketio.on("chat:read")
    def handle_chat_read(payload):
        uid = session.get("user_id")
        if uid is None or not isinstance(payload, dict):
            return
        try:
            peer_id = int(payload.get("peer_id", 0))
        except (TypeError, ValueError):
            return

        read_ids = chat_db.mark_conversation_read(recipient_id=int(uid), sender_id=peer_id)
        if read_ids:
            socketio.emit(
                "chat:read_receipt",
                {"reader_id": int(uid), "message_ids": read_ids},
                to=user_room(peer_id),
            )

    # ------------------------------------------------------------------------
    # Phase 2 Recognition & TTS Endpoints
    # ------------------------------------------------------------------------

    @app.route("/api/recognize/status")
    def api_recognize_status():
        detector = detector_holder["instance"]
        if detector is None:
            status = model_probe.reload()
            return jsonify(
                {
                    **status,
                    "detector_initialized": False,
                    "sentence": "",
                    "word_count": 0,
                    "last_gesture": None,
                    "last_confidence": 0.0,
                }
            )
        return jsonify({**detector.status(), "detector_initialized": True})

    @app.route("/api/recognize/frame", methods=["POST"])
    def api_recognize_frame():
        payload = request.get_json(silent=True) or {}
        image_data = payload.get("image")
        if not isinstance(image_data, str) or not image_data:
            return jsonify({"ok": False, "error": "Missing base64 image frame."}), 400

        frame = decode_base64_image(image_data)
        if frame is None:
            return jsonify({"ok": False, "error": "Could not decode image frame."}), 400

        threshold = payload.get("threshold")
        try:
            threshold_val = float(threshold) if threshold is not None else None
        except (TypeError, ValueError):
            threshold_val = None

        append_to_sentence = bool(payload.get("append_to_sentence", True))
        detector = get_detector()
        result = detector.process_frame(
            frame,
            confidence_threshold=threshold_val,
            append_to_sentence=append_to_sentence,
        )
        return jsonify(result)

    @app.route("/api/recognize/reset", methods=["POST"])
    def api_recognize_reset():
        payload = request.get_json(silent=True) or {}
        clear_sentence = bool(payload.get("clear_sentence", False))
        detector = detector_holder["instance"]
        if detector is None:
            return jsonify({"ok": True, "sentence": "", "word_count": 0})
        return jsonify({"ok": True, **detector.reset(clear_sentence=clear_sentence)})

    @app.route("/api/recognize/sentence", methods=["POST"])
    def api_recognize_sentence():
        payload = request.get_json(silent=True) or {}
        action = str(payload.get("action", "")).lower()
        detector = get_detector()

        if action == "backspace":
            sentence = detector.sentence_builder.backspace()
        elif action == "clear":
            sentence = detector.sentence_builder.clear()
        elif action == "set":
            sentence = detector.sentence_builder.set_text(str(payload.get("text", "")))
        else:
            return jsonify({"ok": False, "error": "Unsupported sentence action."}), 400

        return jsonify(
            {
                "ok": True,
                "sentence": sentence,
                "word_count": detector.sentence_builder.word_count(),
            }
        )

    @app.route("/api/model/reload", methods=["POST"])
    def api_model_reload():
        detector = detector_holder["instance"]
        status = detector.reload_model() if detector is not None else model_probe.reload()
        return jsonify({"ok": True, **status})

    @app.route("/api/tts/speak", methods=["POST"])
    def api_tts_speak():
        payload = request.get_json(silent=True) or {}
        text = str(payload.get("text", "")).strip()
        if not text:
            return jsonify({"ok": False, "error": "No text provided."}), 400

        try:
            rate = float(payload.get("rate", 1.0))
        except (TypeError, ValueError):
            rate = 1.0

        if not tts_service.available:
            return jsonify({"ok": False, "error": "pyttsx3 is unavailable on server."}), 503

        queued = tts_service.speak(text, rate_multiplier=rate)
        return jsonify({"ok": queued, "engine": "pyttsx3"})

    @app.route("/api/call-code", methods=["POST"])
    def api_call_code():
        return jsonify({"call_code": generate_call_code()})

    return app, socketio


app, socketio = create_app()


if __name__ == "__main__":
    socketio.run(
        app,
        host="127.0.0.1",
        port=5000,
        debug=True,
        use_reloader=False,
        allow_unsafe_werkzeug=True,
    )

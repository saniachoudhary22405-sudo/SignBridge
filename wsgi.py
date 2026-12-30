# wsgi.py
from src.main import create_app

app, socketio = create_app()
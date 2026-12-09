"""WSGI entry point for production servers:  gunicorn wsgi:app

api_server.py only loads the model inside main(), which a WSGI server never runs, so load
it here. The model directory comes from COMPACTIQ_MODEL_DIR (default: ./model)."""

from api_server import app, init_model

init_model()

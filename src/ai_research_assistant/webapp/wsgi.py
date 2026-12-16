"""WSGI entry point for the research assistant web app."""

import os

from django.core.wsgi import get_wsgi_application

os.environ.setdefault(
    "DJANGO_SETTINGS_MODULE",
    "ai_research_assistant.webapp.settings",
)

application = get_wsgi_application()

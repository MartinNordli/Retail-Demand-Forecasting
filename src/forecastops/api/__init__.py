"""FastAPI surface exposing the business layer over HTTP."""

from forecastops.api.app import create_app

__all__ = ["create_app"]

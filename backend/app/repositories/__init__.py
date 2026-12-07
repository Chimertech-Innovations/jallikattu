"""Repository interfaces and local persistence implementations."""

from .base_repository import BaseRepository
from .local_repository import LocalRepository, get_repository

__all__ = ["BaseRepository", "LocalRepository", "get_repository"]

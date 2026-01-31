"""Enums used across the application."""
from enum import Enum


class NotificationImportance(str, Enum):
    """Importance levels for notifications."""
    IMPORTANT = "Important"
    GOOD_TO_KNOW = "Good to know"
    NOT_RELEVANT = "Not relevant"
    NOISE = "Noise"


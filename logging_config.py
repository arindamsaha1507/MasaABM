"""
Fancy logging configuration module for the Rock-Paper-Scissors ABM simulation.
"""

import logging
from datetime import datetime


class ColoredFormatter(logging.Formatter):
    """Custom formatter with colors and emojis"""

    COLORS = {
        "DEBUG": "\033[36m",  # Cyan
        "INFO": "\033[32m",  # Green
        "WARNING": "\033[33m",  # Yellow
        "ERROR": "\033[31m",  # Red
        "CRITICAL": "\033[35m",  # Magenta
    }
    RESET = "\033[0m"

    EMOJIS = {
        "DEBUG": "🔍",
        "INFO": "🎮",
        "WARNING": "⚠️",
        "ERROR": "❌",
        "CRITICAL": "💥",
    }

    def format(self, record: logging.LogRecord) -> str:
        """
        Format log record with colors and emojis.

        Args:
            record: Log record to format

        Returns:
            Formatted log message with colors and emojis
        """
        # Get timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Get level info
        level_name = record.levelname
        emoji = self.EMOJIS.get(level_name, "📝")
        color_code = self.COLORS.get(level_name, self.COLORS["INFO"])

        # Get function name
        func_name = record.funcName

        # Format message with color
        formatted_message = f"{color_code}[{timestamp}] {emoji} {level_name} | {func_name} | {record.getMessage()}{self.RESET}"

        return formatted_message


def setup_logger(name: str = __name__, level: int = logging.INFO) -> logging.Logger:
    """
    Set up a fancy logger with colors and emojis.

    Args:
        name: Logger name (usually __name__)
        level: Logging level (default: INFO)

    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Remove existing handlers to avoid duplicates
    logger.handlers.clear()

    # Create console handler with fancy formatter
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(ColoredFormatter())
    logger.addHandler(console_handler)

    # Prevent duplicate logs
    logger.propagate = False

    return logger


def get_logger(name: str = __name__) -> logging.Logger:
    """
    Get or create a logger with fancy formatting.

    Args:
        name: Logger name (usually __name__)

    Returns:
        Logger instance
    """
    return setup_logger(name)

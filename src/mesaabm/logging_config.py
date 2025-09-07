"""
Fancy logging configuration module for the Rock-Paper-Scissors ABM simulation.
"""

import logging
import inspect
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

        # Calculate call stack depth for indentation
        # We'll use the stack frames to determine depth
        stack = inspect.stack()
        # Filter out logging-related frames and get the actual call depth
        relevant_frames = []
        for frame in stack:
            frame_name = frame.function
            # Skip logging framework frames
            if frame_name not in [
                "format",
                "emit",
                "handle",
                "callHandlers",
                "log",
                "info",
                "debug",
                "warning",
                "error",
                "critical",
                "_log",
            ]:
                relevant_frames.append(frame)

        # Calculate indentation based on relevant stack depth
        # Subtract base frames (module level, main execution)
        indent_level = max(0, len(relevant_frames) - 2)
        indent = "  " * indent_level  # 2 spaces per level

        # Format message with color and indentation
        formatted_message = f"{indent} {color_code}[{timestamp}] {emoji} {level_name} | {func_name} | {record.getMessage()}{self.RESET}"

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

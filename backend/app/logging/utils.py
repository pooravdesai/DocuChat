"""
Logging utilities for consistent logger creation across modules.
"""

import logging


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance for a module.
    
    Args:
        name (str): Logger name, typically __name__
        
    Returns:
        logging.Logger: Configured logger instance
    """
    return logging.getLogger(name)

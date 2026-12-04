import logging

def get_logger(name: str = __name__) -> logging.Logger:
    """
    Get a logger instance

    Args:
        name (str): The name of the logger.

    Returns:
        logging.Logger: A logger instance.
    """
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    )

    return logging.getLogger(name)
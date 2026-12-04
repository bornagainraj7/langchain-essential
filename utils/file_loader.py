import json
from pathlib import Path

from utils import common


def read_file(file_path: str) -> str:
    """
    Reads the content of a file and returns it as a string.

    Args:
        file_path (str): The path to the file.

    Returns:
        str: The content of the file.
    """
    with open(file_path, 'r', encoding=common.ENCODING) as f:
        return f.read_text(encoding=common.ENCODING)


def write_file(file_path: str, content: str) -> None:
    """
    Writes content to a file.

    Args:
        file_path (str): The path to the file.
        content (str): The content to write to the file.
    """
    with open(file_path, 'w', encoding=common.ENCODING) as f:
        f.write_text(content, encoding=common.ENCODING)


def read_json(file_path: str) -> dict:
    """
    Reads a JSON file and returns its content as a dictionary.

    Args:
        file_path (str): The path to the JSON file.
    """
    with open(file_path, 'r', encoding=common.ENCODING) as f:
        return json.load(f)

def write_json(file_path: str, data: dict) -> None:
    """
    Writes a dictionary to a JSON file.

    Args:
        file_path (str): The path to the JSON file.
        data (dict): The dictionary to write to the JSON file.
    """
    with open(file_path, 'w', encoding=common.ENCODING) as f:
        json.dump(data, f, indent=4)

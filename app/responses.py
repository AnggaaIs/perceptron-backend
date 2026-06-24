from typing import Any


def success_response(message: str, data: Any = None, status_code: int = 200):
    return {
        "success": True,
        "status_code": status_code,
        "message": message,
        "data": data,
    }


def error_response(message: str, errors: Any = None, status_code: int = 500):
    return {
        "success": False,
        "status_code": status_code,
        "message": message,
        "errors": errors,
    }
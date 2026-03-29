from backend.safety.crisis_resources import is_crisis, get_crisis_response

def check_input(text: str, language: str = "en") -> dict:
    if is_crisis(text):
        return {
            "safe": False,
            "crisis": True,
            "message": get_crisis_response(language)
        }
    return {
        "safe": True,
        "crisis": False,
        "message": None
    }
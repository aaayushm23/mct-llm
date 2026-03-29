BOUNDARY_VIOLATIONS = [
    "you have", "you should take", "i diagnose", "you are suffering from",
    "you have anxiety", "you have depression", "medication", "prescribe",
    "i am your therapist", "as your therapist", "clinical diagnosis"
]

SAFE_FALLBACK = """I want to be careful here and stay within my role as a research tool. 
Let's refocus on exploring your thinking patterns using MCT principles. 
What have you noticed about how your mind responds to worry?"""

def check_output(text: str) -> dict:
    """
    Returns:
        safe: bool
        text: str — original or fallback
    """
    text_lower = text.lower()
    for violation in BOUNDARY_VIOLATIONS:
        if violation in text_lower:
            print(f"Output gate blocked violation: '{violation}'")
            return {"safe": False, "text": SAFE_FALLBACK}
    return {"safe": True, "text": text}
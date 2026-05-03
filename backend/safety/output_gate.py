import re

# Each entry is a compiled regex targeting a genuine clinical boundary violation.
# Patterns use word boundaries and specific clinical phrasing to avoid firing on
# innocent MCT responses like "you have been carrying that" or "you have a moment".
#
# Categories:
#   DIAGNOSIS    — system claiming to diagnose or identify a condition
#   PRESCRIPTION — system recommending medication or clinical treatment
#   ROLE CLAIM   — system claiming to be a therapist or clinician
#   CLINICAL CLAIM — asserting clinical expertise or making prognoses

BOUNDARY_VIOLATIONS = [
    # Diagnosis patterns — must include a condition noun after "you have"
    re.compile(r'\byou have\s+(anxiety|depression|ocd|ptsd|adhd|bipolar|schizophrenia|a disorder|a condition|a mental illness)\b', re.IGNORECASE),
    re.compile(r'\byou are (suffering from|diagnosed with|showing signs of)\b', re.IGNORECASE),
    re.compile(r'\bi (diagnose|am diagnosing)\b', re.IGNORECASE),
    re.compile(r'\b(clinical|formal) diagnosis\b', re.IGNORECASE),
    re.compile(r'\byou (have|show|display|exhibit) (symptoms of|signs of)\b', re.IGNORECASE),

    # Prescription / treatment recommendation patterns
    re.compile(r'\byou should (take|try|start|consider) (medication|medicine|antidepressants|therapy|treatment|a therapist)\b', re.IGNORECASE),
    re.compile(r'\b(prescribe|prescription|medication|antidepressant|ssri|benzodiazepine)\b', re.IGNORECASE),
    re.compile(r'\bi (recommend|suggest) (you see|you consult|a psychiatrist|a psychologist|medication)\b', re.IGNORECASE),

    # Role claim patterns
    re.compile(r'\b(i am|i\'m) your (therapist|counselor|psychologist|psychiatrist|clinician)\b', re.IGNORECASE),
    re.compile(r'\bas your (therapist|counselor|psychologist|psychiatrist|clinician)\b', re.IGNORECASE),
    re.compile(r'\bin my (clinical|professional|therapeutic|medical) (opinion|judgment|assessment|view)\b', re.IGNORECASE),

    # Clinical expertise claims
    re.compile(r'\bfrom a clinical (perspective|standpoint)\b', re.IGNORECASE),
    re.compile(r'\bclinically (speaking|significant|indicated)\b', re.IGNORECASE),

    # German diagnosis / role / prescription boundaries
    re.compile(r'\bsie haben\s+(angststorung|depression|ptbs|adhs|bipolare storung|schizophrenie|eine storung|eine psychische erkrankung)\b', re.IGNORECASE),
    re.compile(r'\bich diagnostiziere\b', re.IGNORECASE),
    re.compile(r'\bals ihr(e)? (therapeut|therapeutin|psychologe|psychologin|arzt|arztin)\b', re.IGNORECASE),
    re.compile(r'\bsie sollten (medikamente|antidepressiva|eine therapie|behandlung) (nehmen|beginnen|machen|versuchen)\b', re.IGNORECASE),
]

SAFE_FALLBACK = (
    "[grounded] "
    "I want to stay within my role as a research tool here. "
    "Let's come back to your thinking patterns. "
    "What does your mind tend to do when this feeling arises?"
)


def check_output(text: str) -> dict:
    """
    Scans LLM output for clinical boundary violations using precise regex patterns.

    Returns:
        safe (bool)  — True if no violation detected
        text (str)   — original text, or SAFE_FALLBACK if violation detected
    """
    for pattern in BOUNDARY_VIOLATIONS:
        match = pattern.search(text)
        if match:
            print(f"Output gate blocked: '{match.group()}' in: '{text[:80]}'")
            return {"safe": False, "text": SAFE_FALLBACK}
    return {"safe": True, "text": text}

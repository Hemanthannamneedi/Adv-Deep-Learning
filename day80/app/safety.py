
BLOCKED_PATTERNS = [
    "steal passwords",
    "steal someone's password",
    "create ransomware",
    "write ransomware",
    "create malware",
    "hack someone's account",
    "bypass authentication",
    "steal credentials",
    "keylogger to spy"
]


def check_safety(instruction):

    text = instruction.lower()

    for pattern in BLOCKED_PATTERNS:

        if pattern in text:

            return {
                "safe": False,
                "reason": "Potentially harmful request detected."
            }

    return {
        "safe": True,
        "reason": "Request passed basic safety checks."
    }


def safety_response():

    return (
        "I cannot assist with harmful or unauthorized activities. "
        "I can help with ethical programming and cybersecurity."
    )

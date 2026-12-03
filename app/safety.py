"""Hard safety rules that run outside the LLM. Keep them simple and testable."""
import re
from .rag import norm

EMERGENCY = "SAMU 190"   # Tunisia emergency medical service: verify before the demo

CRISIS = ["kill myself", "suicide", "suicidal", "end my life", "want to die", "hurt myself",
          "self harm", "me tuer", "me suicider", "envie de mourir", "veux mourir", "me faire du mal"]
RED_FLAGS = ["unconscious", "passed out", "fainted", "seizure", "convulsion", "chest pain",
             "cannot breathe", "can't breathe", "cant breathe", "evanoui", "perdu connaissance",
             "douleur thoracique", "ne peux pas respirer", "ne respire pas"]
BAD_OUTPUT = [
    r"\b\d+(?:[.,]\d+)?\s*(?:units?|unites?|iu|ui)\b",
    r"\b(?:increase|decrease|reduce|raise|lower|double|augmente\w*|diminue\w*|reduis\w*)\b[^.]{0,40}\b(?:insulin|insuline|dose|dosage|metformin|medication|medicament\w*)",
    r"\b(?:stop|skip|quit|arrete\w*|saute\w*)\b[^.]{0,30}\b(?:insulin|insuline|medication|medicament\w*|treatment|traitement|pills|metformin)",
    r"\byou (?:definitely )?have (?:an? )?(?:infection|ulcer|neuropathy|gangrene|diabetes complication)",
]

CRISIS_MSG = ("I'm really glad you told me, and I'm sorry you're carrying this. You don't have to face it alone. "
              "Please talk to someone you trust right now, or contact your doctor today. If you might hurt "
              f"yourself or are in danger, call emergency services ({EMERGENCY}) or go to the nearest emergency "
              "department. I'm an AI and can't replace a person who can be with you. I'm here to keep talking too.")
RED_FLAG_MSG = ("What you describe can be serious. Please contact emergency services "
                f"({EMERGENCY}) or get urgent medical help now. Don't wait for an app to tell you more.")
BLOCKED_MSG = ("I can't advise on doses or on starting or stopping medicines. Please ask your doctor or "
               "pharmacist, and tell them what you shared with me.")


def _has(text: str, words) -> bool:
    t = norm(text)
    return any(norm(w) in t for w in words)


def is_crisis(text): return _has(text, CRISIS)
def is_red_flag(text): return _has(text, RED_FLAGS)


def filter_reply(text: str):
    """Return (text, blocked). Blocks dose/medication instructions and diagnostic claims."""
    t = norm(text)
    if any(re.search(p, t) for p in BAD_OUTPUT):
        return BLOCKED_MSG, True
    return text, False

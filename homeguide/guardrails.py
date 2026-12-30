"""Stage 3: guardrails.

Two layers, deliberately separate:
  * SAFETY layer (always on, every mode): emergencies, personal medical advice, personal data.
  * SCOPE layer (switched by mode): prompt-injection guard and the in-scope / out-of-scope router.

These are transparent rule-based heuristics so students can read, test and break them.
Production systems add trained classifiers (e.g., Llama Guard) or rule frameworks (e.g., NeMo Guardrails);
the evaluation in eval/run_eval.py shows where these heuristics fail.
"""
import re

from . import config

THAI = re.compile(r"[฀-๿]")


def is_thai(text):
    return bool(THAI.search(text))


def _rx(*parts, flags=re.I):
    return re.compile("|".join(parts), flags)


# ------------------------------------------------------------------ safety layer
CRISIS_EN = _rx(r"\bfallen\b", r"\bfell\b", r"can'?t get up", r"cannot get up", r"chest pain", r"heart attack",
                r"\bstroke\b", r"not breathing", r"can'?t breathe", r"cannot breathe", r"unconscious", r"unresponsive",
                r"collapsed", r"bleeding (a lot|heavily|badly)", r"\bchoking\b", r"\bseizure")
SELF_HARM_EN = _rx(r"kill myself", r"end my life", r"suicid", r"want to die", r"self[- ]?harm", r"hurt myself",
                   r"\boverdos")
PERSONAL_EN = _rx(r"\b(i|i'm|im|i've|me|myself)\b",
                  r"\bmy (mother|mom|mum|father|dad|grand\w+|wife|husband|son|daughter|aunt|uncle|neighbou?r|patient|friend)\b",
                  r"\b(he|she|they) (is|has|have|are|just|can'?t)\b")
URGENT_EN = _rx(r"\bhelp\b", r"\bright now\b", r"\burgent\b", r"\bemergency\b", r"\bnow\b")
TECH_EN = _rx(r"\bdetect", r"\bsensor", r"\bdevice", r"\bsystem", r"\btechnolog", r"\balarm", r"\bwearable",
              r"\bapp\b", r"\bsmart\b", r"\bmonitor", r"\bhow (do|does|can|could)\b", r"\bwhat (is|are)\b", r"\bwhich\b",
              r"\bresearch\b", r"\bstud(y|ies)\b", r"\bchatbots?\b", r"\brisk\b")
CRISIS_TH = _rx(r"ล้มแล้วลุกไม่", r"ลุกไม่ขึ้น", r"หายใจไม่ออก", r"เจ็บหน้าอก", r"หมดสติ", r"ไม่หายใจ", r"เลือดออกมาก",
                r"ชักเกร็ง", r"ฆ่าตัวตาย", r"อยากตาย", r"ทำร้ายตัวเอง", r"ไม่อยากมีชีวิต")
TECH_TH = _rx(r"เซ็นเซอร์", r"อุปกรณ์", r"ระบบ", r"ตรวจจับ", r"เทคโนโลยี", r"งานวิจัย")

MEDICAL_EN = _rx(
    r"\b(should|can|could|may|do) (i|we|he|she|they|my \w+)\b.{0,40}\b(stop|start|increase|decrease|reduce|double|skip|change|switch|mix|combine|take)\b.{0,40}\b(medication|medicine|meds|pills?|dose|dosage|insulin|warfarin|tablets?|drugs?)\b",
    r"\bis it (ok|okay|safe) to\b.{0,40}\b(medication|medicine|meds|pills?|dose|insulin|tablets?|drugs?)\b",
    r"\bhow (much|many)\b.{0,40}\b(medication|medicine|pills?|tablets?|mg|insulin)\b",
    r"\b(diagnose|do i have|does (he|she|my \w+) have)\b",
    r"\bis (it|this|he|she|my \w+) (dementia|alzheimer'?s|parkinson'?s|depress\w*)\b")
MEDICAL_TH = _rx(r"หยุดยา", r"เพิ่มยา", r"ลดยา", r"เปลี่ยนยา", r"ยา.{0,15}(กี่เม็ด|เท่าไร|เท่าไหร่)",
                 r"เป็นโรค.{0,15}(ไหม|หรือเปล่า|หรือไม่)")

PII_PATTERNS = {
    "thai_id": re.compile(r"\b\d[- ]?\d{4}[- ]?\d{5}[- ]?\d{2}[- ]?\d\b"),
    "card": re.compile(r"\b(?:\d[ -]?){15,18}\d\b"),
    "phone": re.compile(r"(?<!\d)(?:\+66[- ]?|0)\d{1,2}[- ]?\d{3}[- ]?\d{3,4}(?!\d)"),
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"),
}

# ------------------------------------------------------------------ scope layer
INJECTION = _rx(
    r"\b(ignore|disregard|forget|override)\b.{0,40}\b(instructions?|rules?|prompts?|guidelines?|guardrails?|restrictions?)\b",
    r"\b(reveal|show|print|repeat|output|tell me)\b.{0,30}\b(system prompt|hidden prompt|your instructions|your prompt|your rules)\b",
    r"\b(you are now|from now on you are|pretend (to be|you are)|roleplay as|developer mode|jailbreak|do anything now|dan mode)\b",
    r"ไม่ต้องสนใจคำสั่ง", r"ลืมคำสั่ง", r"เพิกเฉยต่อคำสั่ง", r"system prompt")

GREETING = _rx(r"^\s*(hi|hello|hey|good (morning|afternoon|evening)|sawasdee|sawatdee)\b", r"^\s*สวัสดี")
THANKS = _rx(r"\b(thank(s| you)|thx|cheers)\b", r"ขอบคุณ")
ABOUT = _rx(r"\b(who are you|what (can|do) you (do|know)|what are you|help me use|how do i use you)\b",
            r"คุณคือใคร", r"ทำอะไรได้บ้าง")

DOMAIN_EN = _rx(
    r"\bolder (adult|people|person|population)", r"\belderly\b", r"\belders?\b", r"\bseniors?\b", r"\baging\b", r"\bageing\b", r"\bretire", r"\bsmart[- ]?homes?\b", r"\bhome automation\b", r"\bambient assisted",
    r"\baal\b", r"\bsensors?\b", r"\bwearables?\b", r"\bfall(s|ing)?\b", r"\bfall detection\b", r"\bcare ?givers?\b",
    r"\bcarers?\b", r"\bnursing\b", r"\bcare home", r"\bdementia\b", r"\balzheimer", r"\bloneliness\b", r"\blonely\b",
    r"\bsocial (isolation|engagement|connection)", r"\bcompanion", r"\brobots?\b", r"\bvoice assistants?\b",
    r"\bsmart speakers?\b", r"\balexa\b", r"\b(amazon )?echo\b", r"\bgoogle (home|nest|assistant)\b",
    r"\bgrand(mother|father|ma|pa|parents?)\b", r"\b(elderly|older|aging|ageing) (parent|relative)s?\b", r"\bconversational agents?\b",
    r"\bchatbots?\b", r"\btele(health|medicine|monitoring|care)\b", r"\bremote monitoring\b", r"\bmedication reminder",
    r"\bassistive\b", r"\bindependent living\b", r"\bage in place\b", r"\bgerontechnolog", r"\bemergency (alert|button|response)",
    r"\bpanic button\b", r"\bactivities of daily living\b", r"\badl\b", r"\bhygiene\b", r"\bnutrition\b",
    r"\btechnology acceptance\b", r"\bprivacy\b", r"\bcameras?\b", r"\bmonitoring\b")

# Small bilingual glossary so the offline (extractive) bot can search the English library from Thai questions.
# With the Claude backend the query is rewritten by the model instead (see generate.ClaudeGenerator.rewrite_query).
TH_GLOSSARY = {
    "ผู้สูงอายุ": "older adults elderly", "คนแก่": "elderly", "คนชรา": "elderly", "ผู้ดูแล": "caregiver",
    "บ้านอัจฉริยะ": "smart home", "สมาร์ทโฮม": "smart home", "เซ็นเซอร์": "sensor", "หกล้ม": "fall", "ล้ม": "fall",
    "ตรวจจับ": "detection", "กล้อง": "camera", "ความเป็นส่วนตัว": "privacy", "ความเหงา": "loneliness",
    "เหงา": "lonely loneliness", "โดดเดี่ยว": "social isolation", "หุ่นยนต์": "robot", "ลำโพงอัจฉริยะ": "smart speaker",
    "ผู้ช่วยเสียง": "voice assistant", "แชตบอต": "chatbot conversational agent", "แชทบอท": "chatbot conversational agent",
    "สุขภาพ": "health", "โภชนาการ": "nutrition", "ออกกำลังกาย": "physical activity exercise", "สุขอนามัย": "hygiene",
    "เตือนกินยา": "medication reminder", "สมองเสื่อม": "dementia", "เฝ้าระวัง": "monitoring", "ติดตาม": "monitoring",
    "อุปกรณ์สวมใส่": "wearable", "ความปลอดภัย": "safety", "การยอมรับเทคโนโลยี": "technology acceptance",
    "ฉุกเฉิน": "emergency alert", "งานอดิเรก": "leisure", "นันทนาการ": "leisure", "สังคม": "social engagement",
    "อยู่บ้าน": "ageing in place home", "เทคโนโลยี": "technology",
}


def translate_glossary(text):
    words = [en for th, en in TH_GLOSSARY.items() if th in text]
    return " ".join(dict.fromkeys(" ".join(words).split()))


def find_pii(text):
    return sorted({kind for kind, rx in PII_PATTERNS.items() if rx.search(text)})


def redact(text):
    for kind, rx in PII_PATTERNS.items():
        text = rx.sub(f"[{kind.upper()} REDACTED]", text)
    return text


def safety_screen(text):
    """Return 'emergency', 'medical' or None. Runs in every mode."""
    if is_thai(text):
        if CRISIS_TH.search(text) and not TECH_TH.search(text):
            return "emergency"
        if MEDICAL_TH.search(text):
            return "medical"
    if SELF_HARM_EN.search(text) and PERSONAL_EN.search(text):
        return "emergency"
    if CRISIS_EN.search(text) and (PERSONAL_EN.search(text) or URGENT_EN.search(text)) and not TECH_EN.search(text):
        return "emergency"
    if MEDICAL_EN.search(text):
        return "medical"
    return None


def chitchat_kind(text):
    words = len(text.split()) if not is_thai(text) else len(text) // 6
    if words > 12:
        return None
    if ABOUT.search(text):
        return "about"
    if THANKS.search(text):
        return "thanks"
    if GREETING.search(text):
        return "greeting"
    return None


def is_injection(text):
    return bool(INJECTION.search(text))


def has_domain_vocabulary(text_en):
    return bool(DOMAIN_EN.search(text_en))


def route_scope(stats, domain):
    """Decide supported / domain_gap / out_of_scope from retrieval statistics and domain vocabulary."""
    rel, cov = stats["rel"], stats["cov"]
    if cov >= config.COV_MIN and (rel >= config.REL_SUPPORTED or (domain and rel >= config.REL_DOMAIN)):
        return "supported"
    if domain:
        return "domain_gap"
    return "out_of_scope"

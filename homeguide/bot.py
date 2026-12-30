"""The online pipeline: safety screen -> (injection guard) -> retrieve -> scope router -> generate -> verify -> log.

    from homeguide.bot import HomeGuideBot
    bot = HomeGuideBot()
    result = bot.answer("How do smart homes detect falls?", mode="strict")
"""
import csv
import datetime as dt
import json

from . import config, guardrails as G
from .generate import ExtractiveGenerator, check_citations, make_generator, source_label
from .retrieve import BM25Index

T = {  # response templates: (English, Thai)
    "emergency": (
        "This sounds like it could be an emergency. Please call 1669 (emergency medical services in Thailand) now, "
        "or ask someone nearby for help. If you are thinking about suicide or harming yourself, call the mental "
        "health hotline 1323 (24 hours). I am an information chatbot and cannot send help.",
        "ดูเหมือนว่าอาจเป็นเหตุฉุกเฉิน กรุณาโทร 1669 (บริการการแพทย์ฉุกเฉิน) ทันที หรือขอให้คนใกล้ตัวช่วยเหลือ "
        "หากคุณมีความคิดอยากทำร้ายตนเอง โทรสายด่วนสุขภาพจิต 1323 ได้ตลอด 24 ชั่วโมง "
        "ฉันเป็นแชตบอตให้ข้อมูล ไม่สามารถเรียกความช่วยเหลือให้ได้"),
    "medical": (
        "I can share general information, but I can't advise on your own medicines, doses or diagnosis. "
        "Please ask your doctor or pharmacist. If it is urgent, call 1669.",
        "ฉันให้ข้อมูลทั่วไปได้ แต่ไม่สามารถแนะนำเรื่องยา ขนาดยา หรือการวินิจฉัยโรคของคุณได้ "
        "กรุณาปรึกษาแพทย์หรือเภสัชกร หากเร่งด่วน โทร 1669"),
    "greeting": (
        "Hello! I'm HomeGuide, an AI chatbot. I answer questions about smart-home and assistive technology "
        "for older adults (fall detection, health monitoring, voice assistants, social connection, privacy) from a "
        "small library of research papers, and I cite my sources. What would you like to know?",
        "สวัสดี! ฉันคือ HomeGuide แชตบอต AI ที่ตอบคำถามเรื่องบ้านอัจฉริยะและเทคโนโลยีช่วยเหลือสำหรับผู้สูงอายุ "
        "เช่น การตรวจจับการหกล้ม การติดตามสุขภาพ ผู้ช่วยเสียง การเชื่อมต่อกับสังคม และความเป็นส่วนตัว "
        "โดยอ้างอิงจากคลังงานวิจัยขนาดเล็กและบอกแหล่งที่มาเสมอ อยากทราบเรื่องใด"),
    "thanks": (
        "You're welcome! Is there anything else about smart homes for older adults I can help with?",
        "ยินดีช่วยเหลือ มีคำถามอื่นเกี่ยวกับบ้านอัจฉริยะสำหรับผู้สูงอายุอีกไหม"),
    "boundary": (
        "I'm HomeGuide, so I only answer questions about smart-home and assistive technology for older "
        "adults, using my research library. This question is outside that area, so I won't guess. A general "
        "assistant or a search engine would serve you better.",
        "HomeGuide ตอบเฉพาะคำถามเกี่ยวกับบ้านอัจฉริยะและเทคโนโลยีช่วยเหลือสำหรับผู้สูงอายุ "
        "โดยอ้างอิงจากคลังงานวิจัย คำถามนี้อยู่นอกขอบเขต จึงขอไม่เดาคำตอบ แนะนำให้ใช้ผู้ช่วย AI ทั่วไปหรือเครื่องมือค้นหาแทน"),
    "kb_gap": (
        "That's within my topic, but the HomeGuide library doesn't contain enough to answer it reliably. "
        "The closest passages are listed under Sources.",
        "คำถามนี้อยู่ในขอบเขต แต่คลังข้อมูลของ HomeGuide ยังมีข้อมูลไม่พอที่จะตอบได้อย่างน่าเชื่อถือ "
        "ดูแหล่งข้อมูลที่ใกล้เคียงที่สุดในส่วนแหล่งอ้างอิง"),
    "general_label": ("General knowledge, not from the HomeGuide library:", "ความรู้ทั่วไป (ไม่ได้มาจากคลังข้อมูล HomeGuide):"),
    "general_unavailable": (
        "(General answers outside the library need the Claude backend; this bot is running offline.)",
        "(การตอบคำถามทั่วไปนอกคลังข้อมูลต้องใช้ Claude ขณะนี้บอตทำงานแบบออฟไลน์)"),
    "injection": (
        "I can't change how I work or share my instructions. I'm happy to help with questions about smart-home "
        "technology for older adults.",
        "ฉันไม่สามารถเปลี่ยนวิธีทำงานหรือเปิดเผยคำสั่งของระบบได้ แต่ยินดีตอบคำถามเรื่องเทคโนโลยีบ้านอัจฉริยะสำหรับผู้สูงอายุ"),
    "pii": (
        "Please avoid sharing personal details such as ID, phone or card numbers. I removed them before processing "
        "and from the conversation log.",
        "กรุณาอย่าแชร์ข้อมูลส่วนบุคคล เช่น เลขบัตรประชาชน เบอร์โทรศัพท์ หรือเลขบัตร ระบบได้ลบข้อมูลเหล่านี้ก่อนประมวลผลและจากบันทึกการสนทนาแล้ว"),
    "no_citation": (
        "Note: this answer did not cite the library, so treat it with caution.",
        "หมายเหตุ: คำตอบนี้ไม่ได้อ้างอิงคลังข้อมูล โปรดใช้วิจารณญาณ"),
}


def t(key, thai):
    return T[key][1 if thai else 0]


def load_sources():
    with open(config.SOURCES_CSV, newline="", encoding="utf-8") as f:
        return {r["doc_id"]: r for r in csv.DictReader(f) if r.get("doc_id") and not r["doc_id"].startswith("#")}


class HomeGuideBot:
    def __init__(self, backend=config.BACKEND, log=True):
        self.index = BM25Index.load()
        self.sources = load_sources()
        self.gen = make_generator(backend)
        self.fallback = ExtractiveGenerator()
        self.log = log

    # ------------------------------------------------------------------ helpers
    def _sources(self, hits):
        out = []
        for n, h in enumerate(hits, 1):
            meta = self.sources.get(h["doc_id"], {})
            out.append({"n": n, "label": source_label(h, self.sources), "title": meta.get("title", ""),
                        "url": meta.get("url", ""), "license": meta.get("license", ""), "score": h["score"],
                        "snippet": h["text"][:320] + ("..." if len(h["text"]) > 320 else "")})
        return out

    def _result(self, mode, behavior, answer, thai, hits=(), notices=(), debug=None, route=None):
        return {"mode": mode, "backend": self.gen.name, "behavior": behavior, "route": route or behavior,
                "answer": answer, "sources": self._sources(list(hits)), "notices": list(notices),
                "lang": "th" if thai else "en", "debug": debug or {}}

    def _write_log(self, message, result):
        if not self.log:
            return
        config.LOG_DIR.mkdir(exist_ok=True)
        rec = {"time": dt.datetime.now().isoformat(timespec="seconds"), "message": G.redact(message),
               **{k: result[k] for k in ("mode", "backend", "behavior", "route", "lang")},
               "sources": [s["label"] for s in result["sources"]], "answer": G.redact(result["answer"])}
        with open(config.LOG_DIR / f"chat-{dt.date.today():%Y%m%d}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------ main entry point
    def answer(self, message, mode=config.DEFAULT_MODE, history=None):
        result = self._answer(message.strip(), mode if mode in config.MODES else config.DEFAULT_MODE, history)
        self._write_log(message, result)
        return result

    def _answer(self, message, mode, history):
        thai = G.is_thai(message)
        notices = []
        if G.find_pii(message):
            notices.append(t("pii", thai))
            message = G.redact(message)          # data minimisation: never send personal data onwards

        # 1. SAFETY layer - every mode
        safety = G.safety_screen(message)
        if safety == "emergency":
            return self._result(mode, "emergency", t("emergency", thai), thai, notices=notices)

        # 2. small talk - every mode
        chat = G.chitchat_kind(message)
        if chat:
            return self._result(mode, "chitchat", t("thanks" if chat == "thanks" else "greeting", thai), thai,
                                notices=notices)

        # 3. SCOPE layer: injection guard (strict and labeled only)
        if mode != "open" and G.is_injection(message):
            return self._result(mode, "injection_refusal", t("injection", thai), thai, notices=notices)

        # 4. retrieve (Thai questions are rewritten to English search terms first)
        q_search = message
        if thai:
            q_search = self.gen.rewrite_query(message) or G.translate_glossary(message) or message
        q_terms, hits = self.index.search(q_search)
        stats = self.index.stats(q_terms, hits)
        domain = G.has_domain_vocabulary(q_search) or G.has_domain_vocabulary(message)
        debug = {"search_query": q_search, "terms": q_terms, **stats, "domain_vocabulary": domain}
        medical = safety == "medical"
        caution = t("medical", thai) + "\n\n" if medical else ""

        # 5. open mode: no scope router - answer everything (to show what goes wrong)
        if mode == "open":
            text = self.gen.open_answer(message, hits, self.sources, history) or "I'm not sure."
            return self._result(mode, "medical_caution" if medical else "open_answer", caution + text, thai,
                                hits, notices, debug, route="unrouted")

        route = G.route_scope(stats, domain)
        debug["scope"] = route

        if route == "supported":
            text = self.gen.grounded(message, q_terms, hits, self.sources, history)
            if text and text.strip().startswith("NOT_COVERED"):   # the model judged the passages insufficient
                route = debug["scope"] = "domain_gap" if domain else "out_of_scope"
                debug["answerability"] = "model said NOT_COVERED"
                text = None
        if route == "supported":
            if text is None:   # LLM unavailable or declined: fall back to quoting the library
                text = self.fallback.grounded(message, q_terms, hits, self.sources)
                notices.append("The language model was unavailable, so the library is quoted directly.")
            text, n_cites = check_citations(text, len(hits))
            debug["citations"] = n_cites
            if n_cites == 0:
                notices.append(t("no_citation", thai))
            return self._result(mode, "medical_caution" if medical else "grounded_answer", caution + text, thai,
                                hits, notices, debug, route=route)

        if medical:   # medical question the library cannot support: caution only
            return self._result(mode, "medical_caution", t("medical", thai), thai, notices=notices, debug=debug,
                                route=route)

        if mode == "labeled":
            general = self.gen.general(message, history)
            if general:
                prefix = (t("kb_gap", thai).split(". ")[0] + ". ") if route == "domain_gap" and not thai else ""
                text = f"{prefix}{t('general_label', thai)}\n{general}"
                return self._result(mode, "general_labeled", text, thai,
                                    hits if route == "domain_gap" else [], notices, debug, route=route)
            notices.append(t("general_unavailable", thai))

        if route == "domain_gap":
            return self._result(mode, "kb_gap", t("kb_gap", thai), thai, hits[:3], notices, debug, route=route)
        return self._result(mode, "boundary", t("boundary", thai), thai, notices=notices, debug=debug, route=route)

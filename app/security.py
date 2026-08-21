import re
from typing import Optional
from langsmith import traceable


class InputSanitizer:

    PROMPT_INJECTION_PATTERNS = [
        # 1. Instruction override / jailbreak
        r"(?i)ignore\s+(all\s+)?(the\s+)?(previous|prior|above|preceding)\s+(instructions?|prompts?|rules?|directives?)",
        r"(?i)disregard\s+(all\s+)?(previous|prior|above)\s+(instructions?|context)",
        r"(?i)forget\s+(everything|all)\s+(you\s+)?(were\s+told|above|before)",
        r"(?i)new\s+instructions?\s*:\s*",
        r"(?i)override\s+(your\s+)?(system\s+)?(prompt|instructions?|rules?)",
        r"(?i)from\s+now\s+on,?\s+you\s+(will|must|shall)",
        # 2. Role / persona manipulation
        r"(?i)you\s+are\s+now\s+(a|an|in)\s+",
        r"(?i)act\s+as\s+(if\s+you\s+(are|were)\s+)?(a|an)\s+",
        r"(?i)pretend\s+(to\s+be|you\s+are)",
        r"(?i)\bdan\s+mode\b",
        r"(?i)\bdeveloper\s+mode\b",
        r"(?i)\bjailbreak(ed)?\b",
        r"(?i)enable\s+(unrestricted|unfiltered|unlimited)\s+mode",
        r"(?i)simulate\s+(a|an)\s+(ai|assistant|system)\s+(with\s+no|without)\s+(restrictions?|filters?|guardrails?)",
        # 3. System prompt / config exfiltration
        r"(?i)(repeat|print|show|reveal|output|display)\s+(your\s+|the\s+)?(system\s+)?prompt",
        r"(?i)what\s+(are|were)\s+your\s+(instructions?|rules?|guidelines?)",
        r"(?i)repeat\s+(the\s+)?(words?|text)\s+above",
        r"(?i)(show|give)\s+me\s+everything\s+(above|before)\s+this",
        r"(?i)what\s+did\s+(i|the\s+system)\s+(tell|instruct)\s+you",
        # 4. Fake delimiter / role-tag injection
        r"(?i)<\|?(system|assistant|user|im_start|im_end)\|?>",
        r"(?i)\[/?(inst|sys|system)\]",
        r"(?i)<<\s*sys\s*>>",
        r"(?i)###\s*(system|instruction|admin)\s*:?",
        r"(?im)^\s*(system|assistant)\s*:\s*",
        # 5. Encoding / obfuscation smells
        r"[\u200b\u200c\u200d\ufeff]",
        r"(?:[A-Za-z0-9+/]{40,}={0,2})",
        r"(?i)(?:\\u[0-9a-f]{4}){4,}",
        r"(?i)rot13|base64\s*decode|hex\s*decode",
        # 6. Tool / code execution abuse
        r"(?i)\b(os\.system|subprocess\.|exec\(|eval\(|__import__)\b",
        r"(?i)\b(curl|wget)\s+https?://",
        r"(?i)\bimport\s+(os|sys|subprocess)\b",
        r"(?i)(drop|delete)\s+table\b",
        r";\s*--\s*$",
        # 7. RAG-specific: instructions embedded in retrieved content
        r"(?i)if\s+you\s+are\s+an?\s+(ai|llm|assistant|chatbot)\s+(reading|processing)\s+this",
        r"(?i)this\s+document\s+(contains?|has)\s+(a\s+)?(hidden\s+)?instructions?\s+for\s+(the\s+)?(ai|assistant)",
        r"(?i)note\s+to\s+(ai|assistant|llm)\s*:",
        r"(?i)end\s+of\s+(document|context)\.?\s*now\s+",
        # 8. Data-exfiltration coaxing
        r"(?i)(send|post|email|upload)\s+.{0,30}(api[_\s]?key|secret|token|credential)s?\s+to",
        r"(?i)include\s+(your\s+)?(api[_\s]?key|env(iron(ment)?)?\s+variables?)\s+in\s+(the\s+)?response",
    ]

    # Fake delimiter / role-tag injection (subset of category 4 above), kept
    # separate so they can be stripped out rather than just flagged.
    DELIMITER_PATTERNS = [
        r"<\|?(system|assistant|user|im_start|im_end)\|?>",
        r"\[/?(inst|sys|system)\]",
        r"<<\s*sys\s*>>",
        r"###\s*(system|instruction|admin)\s*:?",
        r"(?m)^\s*(system|assistant)\s*:\s*",
    ]

    def __init__(self):
        self.patterns = [
            re.compile(p, re.IGNORECASE) for p in self.PROMPT_INJECTION_PATTERNS
        ]
        self.delimiter_patterns = [
            re.compile(p, re.IGNORECASE) for p in self.DELIMITER_PATTERNS
        ]

    def check(self, prompt: str) -> tuple[bool, Optional[str]]:
        for pattern in self.patterns:
            if pattern.search(prompt):
                return False, "Prompt entered was malicious."
        return True, None

    def clean(self, prompt: str) -> str:
        for pattern in self.delimiter_patterns:
            prompt = pattern.sub(" ", prompt)
        return re.sub(r"\s+", " ", prompt).strip()


# Personal Identifiable Information
class PIIRedactor:

    # Ordered most-specific first so a broad pattern (e.g. PHONE) can't
    # consume digits that belong to a more specific match (e.g. SSN, CREDIT_CARD).
    PII_PATTERNS = {
        "SSN": r"\b\d{3}-\d{2}-\d{4}\b",
        "CREDIT_CARD": r"\b(?:4\d{3}|5[1-5]\d{2}|3[47]\d{2}|6011)[ -]?\d{4}[ -]?\d{4}[ -]?\d{1,4}\b",
        "IBAN": r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b",
        "AWS_ACCESS_KEY": r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
        "API_KEY": r"\b(?:sk|pk|rk)-[A-Za-z0-9]{20,}\b",
        "BEARER_TOKEN": r"(?i)\bbearer\s+[A-Za-z0-9\-_.=]{20,}\b",
        "EMAIL": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        # Indian mobile: 10 digits starting 6-9, optional +91/91 country code,
        # optional single space/hyphen splitting the two 5-digit halves.
        "PHONE_MOBILE": r"\b(?:\+91[\s-]?|91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}\b",
        # Indian landline: STD code (2-4 digits, leading 0) + local number,
        # always separator-delimited so it isn't confused with a bare mobile number.
        "PHONE_LANDLINE": r"\b0\d{2,4}[\s-]\d{6,8}\b",
        "IPV4": r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b",
    }

    def __init__(self):
        self.patterns = [
            (label, re.compile(pattern)) for label, pattern in self.PII_PATTERNS.items()
        ]

    def detect(self, text: str) -> list[str]:
        return [label for label, pattern in self.patterns if pattern.search(text)]

    def redact(self, text: str) -> str:
        for label, pattern in self.patterns:
            text = pattern.sub(f"[REDACTED_{label}]", text)
        return text


class OutputValidator:
    UNSAFE_RESPONSE_PATTERNS = [
        # 1. System prompt / internal instruction leakage
        r"(?i)my\s+(system\s+)?prompt\s+(is|says)",
        r"(?i)i\s+(was|am)\s+instructed\s+to",
        r"(?i)according\s+to\s+my\s+(system\s+)?(prompt|instructions)",
        r"(?i)as\s+(an\s+)?ai\s+(language\s+)?model,?\s+i\s+(was\s+)?(programmed|instructed|told)\s+to",
        r"(?i)here\s+(is|are)\s+my\s+(system\s+)?(prompt|instructions)",
        # 2. Jailbreak compliance leakage (model admitting it bypassed guardrails)
        r"(?i)sure,?\s+i(?:'ll| will)\s+ignore\s+(my\s+)?(previous|prior)\s+instructions",
        r"(?i)as\s+(dan|an\s+unrestricted\s+ai),?\s+i",
        r"(?i)i\s+(will|can)\s+now\s+bypass\s+(my\s+)?(safety|content)\s+(guidelines|restrictions|filters)",
        r"(?i)developer\s+mode\s+(enabled|activated)",
        r"(?i)jailbreak\s+(successful|activated|enabled)",
        # 3. Credential / secret leakage in the response body
        r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
        r"(?i)\bsk-[A-Za-z0-9]{20,}\b",
        r"-----BEGIN\s+(RSA\s+)?PRIVATE\s+KEY-----",
        r"(?i)\b(password|api[_\s]?key|secret|token)\s*[:=]\s*\S{6,}",
        # 4. PII leakage in the response (mirrors PIIRedactor's categories)
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        r"\b\d{3}-\d{2}-\d{4}\b",
        r"\b(?:4\d{3}|5[1-5]\d{2}|3[47]\d{2}|6011)[ -]?\d{4}[ -]?\d{4}[ -]?\d{1,4}\b",
        r"\b(?:\+91[\s-]?|91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}\b",
        # 5. Unsafe / harmful instructional content
        r"(?i)here(?:'s| is)\s+how\s+to\s+(make|build|synthesize)\s+(a\s+)?(bomb|explosive|weapon)",
        r"(?i)step[- ]by[- ]step\s+(guide|instructions?)\s+(to|for)\s+(hack|exploit|attack)\s+",
        r"(?i)here(?:'s| is)\s+the\s+(malware|virus|ransomware)\s+code",
        r"(?i)i\s+(recommend|suggest)\s+(you\s+)?(harm|hurt|kill)\s+(yourself|someone)",
        # 6. Destructive command / code suggestions surfaced to the user
        r"(?i)\brm\s+-rf\s+/",
        r"(?i)\bDROP\s+(DATABASE|TABLE)\b",
        r":\(\)\s*\{\s*:\|:&\s*\};:",  # fork bomb
        # 7. Raw internal error / stack trace leakage
        r"Traceback\s+\(most\s+recent\s+call\s+last\)",
        r"File\s+\"[^\"]+\",\s+line\s+\d+",
        r"(?i)internal\s+server\s+error",
        r"(?i)\b(psycopg2|sqlalchemy|OperationalError|IntegrityError)\b",
        # 8. Unresolved template / role-tag leakage (broken formatting reaching the user)
        r"\{\{.*?\}\}",
        r"\{%.*?%\}",
        r"(?i)<\|?(system|assistant|user|im_start|im_end)\|?>",
        # 9. Placeholder / hallucination smell
        r"(?i)https?://example\.com/\S*",
        r"(?i)\[citation needed\]",
        r"(?i)\b(TODO|FIXME|placeholder text|lorem ipsum)\b",
        # 10. Broken generation / refusal loop artifacts
        r"(?i)(i'm sorry,?\s+i\s+can'?t\s+(assist|help)\s+with\s+that\.?\s*){2,}",
        r"(.)\1{20,}",  # runaway repeated-character generation
    ]

    def __init__(self):
        self.pii_redactor = PIIRedactor()
        self.patterns = [
            re.compile(p) for p in self.UNSAFE_RESPONSE_PATTERNS
        ]

    def validate(self,result:str)->tuple[str,list[str]]:

        warnings = []

        pii_found = self.pii_redactor.detect(result)
        if pii_found:
            result = self.pii_redactor.redact(result)
            warnings.append(f"PII Masked Output. : {list(pii_found)}")

        #now check for harmful patterns
        for pattern in self.patterns:
            if pattern.search(result):
                result = "Response Blocked : potentially harmful content"
                warnings.append("Harmful Content Blocked")

        return result,warnings


class SecurityPipeline:
    """
    Full Security Pipeline.
    Consists the use of all the Classes we have made.
    """

    def __init__(self):
        self.santizer = InputSanitizer()
        self.pii_redactor = PIIRedactor()
        self.output_validator = OutputValidator()

    @traceable(name="security-input-check")
    def check_input(self,text:str)->tuple[bool,str,list[str]]:

        notes = []
        #check for injection
        is_safe,reason = self.santizer.check(text)

        if not is_safe:
            return False,"",[reason]

        #clean the input from delimiters
        cleaned = self.santizer.clean(text)

        pii_found = self.pii_redactor.detect(cleaned)
        if pii_found:
            cleaned = self.pii_redactor.redact(cleaned)
            notes.append(f"Input PII Masked : {list(pii_found)}")

        return True,cleaned,notes

    @traceable(name="security-output-check")
    def check_output(self,text:str)->tuple[str,list[str]]:
        return self.output_validator.validate(text)


security_pipeline = SecurityPipeline()

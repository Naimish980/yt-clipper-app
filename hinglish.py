"""
Devanagari (Hindi) -> Natural Spoken Hinglish (Roman Latin) transliterator.

Pure Python, zero external API keys, works completely offline (local & Render).
Converts Whisper Hindi output like "वहां मत रोको, पीछे गाड़ी आ रही है"
into readable Hinglish like "wahan mat roko, peeche gaadi aa rahi hai".
"""
import re

# High-frequency spoken Hindi words -> natural Hinglish spelling
WORD_MAP = {
    "मैं": "main", "में": "mein", "मेरा": "mera", "मेरी": "meri", "मेरे": "mere",
    "मुझे": "mujhe", "मुझको": "mujhko", "मुझसे": "mujhse", "हम": "hum", "हमारा": "hamara",
    "हमारी": "hamari", "हमारे": "hamare", "हमें": "humein", "तुम": "tum", "तुम्हारा": "tumhara",
    "तुम्हारी": "tumhari", "तुम्हारे": "tumhare", "तुम्हें": "tumhein", "तू": "tu", "तेरा": "tera",
    "तेरी": "teri", "तेरे": "tere", "तुझे": "tujhe", "आप": "aap", "आपका": "aapka",
    "आपकी": "aapki", "आपके": "aapke", "आपको": "aapko", "वह": "woh", "वो": "woh",
    "वे": "woh", "यह": "yeh", "ये": "yeh", "इस": "is", "उस": "us", "इसे": "ise",
    "उसे": "use", "इसको": "isko", "उसको": "usko", "इन": "in", "उन": "un",
    "इसका": "iska", "उसका": "uska", "इसकी": "iski", "उसकी": "uski",
    "नहीं": "nahi", "नही": "nahi", "ना": "na", "मत": "mat", "हाँ": "haan", "हां": "haan",
    "जी": "ji", "है": "hai", "हैं": "hain", "हूँ": "hoon", "हूं": "hoon", "हो": "ho",
    "था": "tha", "थी": "thi", "थे": "the", "थीं": "theen", "होगा": "hoga", "होगी": "hogi",
    "होंगे": "honge", "होता": "hota", "होती": "hoti", "होते": "hote", "हुआ": "hua",
    "हुई": "hui", "हुए": "hue", "गया": "gaya", "गई": "gayi", "गए": "gaye", "गये": "gaye",
    "आया": "aaya", "आई": "aayi", "आए": "aaye", "आये": "aaye", "रहा": "raha", "रही": "rahi",
    "रहे": "rahe", "कर": "kar", "करो": "karo", "करना": "karna", "करनी": "karni", "करने": "karne",
    "किया": "kiya", "की": "ki", "का": "ka", "के": "ke", "को": "ko", "से": "se", "पर": "par",
    "पे": "pe", "ने": "ne", "तक": "tak", "भी": "bhi", "ही": "hi", "तो": "toh", "और": "aur",
    "या": "ya", "कि": "ki", "क्योंकि": "kyunki", "लेकिन": "lekin", "मगर": "magar",
    "अगर": "agar", "जब": "jab", "तब": "tab", "अब": "ab", "अभी": "abhi", "कभी": "kabhi",
    "सभी": "sabhi", "सब": "sab", "कुछ": "kuch", "कोई": "koi", "बहुत": "bahut", "ज़्यादा": "zyada",
    "ज्यादा": "zyada", "कम": "kam", "थोड़ा": "thoda", "थोड़ी": "thodi", "थोड़े": "thode",
    "बड़ा": "bada", "बड़ी": "badi", "बड़े": "bade", "छोटा": "chhota", "छोटी": "chhoti",
    "अच्छा": "accha", "अच्छी": "acchi", "अच्छे": "acche", "बुरा": "bura", "बुरी": "buri",
    "सही": "sahi", "गलत": "galat", "क्या": "kya", "क्यों": "kyon", "क्यूं": "kyun",
    "कैसे": "kaise", "कैसा": "kaisa", "कैसी": "kaisi", "कहाँ": "kahan", "कहां": "kahan",
    "यहाँ": "yahan", "यहां": "yahan", "वहाँ": "wahan", "वहां": "wahan", "जहाँ": "jahan",
    "जहां": "jahan", "कौन": "kaun", "किस": "kis", "कब": "kab", "कितना": "kitna",
    "कितने": "kitne", "कितनी": "kitni", "इधर": "idhar", "उधर": "udhar", "किधर": "kidhar",
    "आगे": "aage", "पीछे": "peeche", "ऊपर": "upar", "नीचे": "neeche", "अंदर": "andar",
    "बाहर": "bahar", "पास": "paas", "दूर": "door", "साथ": "saath", "बिना": "bina",
    "लिए": "liye", "लिये": "liye", "वाले": "wale", "वाला": "wala", "वाली": "wali",
    "देख": "dekh", "देखो": "dekho", "देखा": "dekha", "देखना": "dekhna", "सुन": "sun",
    "सुनो": "suno", "सुना": "suna", "बोल": "bol", "बोलो": "bolo", "बोला": "bola",
    "कह": "keh", "कहो": "kaho", "कहा": "kaha", "बता": "bata", "बताओ": "batao",
    "बताया": "bataya", "चलो": "chalo", "चल": "chal", "चला": "chala", "रुको": "ruko",
    "रोको": "roko", "रोक": "rok", "गाड़ी": "gaadi", "गाडी": "gaadi", "बेटा": "beta",
    "बिटा": "beta", "भाई": "bhai", "यार": "yaar", "दोस्त": "dost", "पापा": "papa",
    "मम्मी": "mummy", "माँ": "maa", "घर": "ghar", "काम": "kaam", "नाम": "naam",
    "लोग": "log", "बात": "baat", "दिन": "din", "रात": "raat", "आज": "aaj", "कल": "kal",
    "साल": "saal", "बार": "baar", "समय": "samay", "टाइम": "time", "वीडियो": "video",
    "चैनल": "channel", "लाइक": "like", "सब्सक्राइब": "subscribe", "शेयर": "share",
    "कमेंट": "comment", "पैसा": "paisa", "पैसे": "paise", "दुनिया": "duniya", "जिंदगी": "zindagi",
    "ज़िंदगी": "zindagi", "प्यार": "pyaar", "दिल": "dil", "दिमाग": "dimaag", "आंख": "aankh",
    "आँख": "aankh", "हाथ": "haath", "सिर": "sir", "मज़ा": "maza", "मजा": "maza",
    "मस्त": "mast", "ख़तरनाक": "khatarnak", "खतरनाक": "khatarnak", "जरूरी": "zaroori",
    "ज़रूरी": "zaroori", "बिल्कुल": "bilkul", "अरे": "are", "ओह": "oh", "वाह": "wah",
    "चलिए": "chaliye", "चले": "chale", "आ": "aa", "जा": "jaa", "जाओ": "jao", "आओ": "aao",
    "ले": "le", "लो": "lo", "लिया": "liya", "दे": "de", "दो": "do", "दिया": "diya",
    "पता": "pata", "लग": "lag", "लगा": "laga", "लगी": "lagi", "लगे": "lage",
    "रख": "rakh", "रखो": "rakho", "रखा": "rakha", "मिल": "mil", "मिला": "mila",
    "मिले": "mile", "खुद": "khud", "अपने": "apne", "अपना": "apna", "अपनी": "apni",
    "एक": "ek", "दो": "do", "तीन": "teen", "चार": "chaar", "पाँच": "paanch", "पांच": "paanch",
    "दस": "das", "सौ": "sau", "पहला": "pehla", "पहले": "pehle", "दूसरा": "doosra",
    "दूसरे": "doosre", "फिर": "phir", "फ़िर": "phir", "सिर्फ": "sirf", "सिर्फ़": "sirf",
    "बस": "bas", "यही": "yahi", "वही": "wahi", "ऐसे": "aise", "वैसे": "waise",
    "जैसे": "jaise", "ऐसा": "aisa", "वैसा": "waisa", "जैसा": "jaisa", "इतना": "itna",
    "उतना": "utna", "जितना": "jitna", "क्यों": "kyon", "शुरू": "shuru", "खत्म": "khatam",
    "बंद": "band", "चालू": "chalu", "तेज़": "tez", "तेज": "tez", "धीरे": "dheere",
    "जल्दी": "jaldi", "देर": "der", "ज़्यादा": "zyada", "समझ": "samajh", "समझे": "samjhe",
    "सोच": "soch", "सोचो": "socho", "चाहिए": "chahiye", "सकता": "sakta", "सकती": "sakti",
    "सकते": "sakte", "पड़ेगा": "padega", "पड़ा": "pada", "पड़ी": "padi", "रुक": "ruk",
    "भाग": "bhaag", "भागो": "bhaago", "आजा": "aaja", "जाने": "jaane", "आने": "aane",
    "मार": "maar", "मारो": "maaro", "डर": "dar", "डरो": "daro", "मदद": "madad",
    "रास्ता": "raasta", "रास्ते": "raaste", "सड़क": "sadak", "ट्रक": "truck",
    "कार": "car", "बाइक": "bike", "स्कूल": "school", "ऑफिस": "office", "फ़ोन": "phone",
    "फोन": "phone", "गेम": "game", "असली": "asli", "नकली": "nakli", "नया": "naya",
    "नए": "naye", "नई": "nayi", "पुराना": "purana", "सच्चा": "saccha", "सच": "sach",
    "झूठ": "jhooth", "कमाल": "kamaal", "जबरदस्त": "zabardast", "ज़बरदस्त": "zabardast",
}

VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o", "ॲ": "a",
}

MATRAS = {
    "ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo",
    "ृ": "ri", "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
    "ॉ": "o", "ॅ": "e", "ं": "n", "ँ": "n", "ः": "h",
}

CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h", "ळ": "l",
}

NUKTA_MAP = {
    "क": "q", "ख": "kh", "ग": "gh", "ज": "z", "ड": "r", "ढ": "rh", "फ": "f",
}

VIRAMA = "\u094d"
NUKTA = "\u093c"
DEV_RE = re.compile(r"[\u0900-\u097F]")
TOKEN_RE = re.compile(r"([^\u0900-\u097F]+|[\u0900-\u097F]+)")


def has_devanagari(text):
    return bool(DEV_RE.search(text or ""))


def _transliterate_dev_word(word):
    if word in WORD_MAP:
        return WORD_MAP[word]

    # Handle nukta pre-composed chars cleanly
    chars = list(word)
    out = []
    i = 0
    n = len(chars)
    while i < n:
        ch = chars[i]

        # Special conjuncts
        if i + 2 < n and chars[i + 1] == VIRAMA:
            pair = ch + chars[i + 2]
            if pair in ("ज्ञ", "क्ष", "त्र", "श्र"):
                rep = {"ज्ञ": "gya", "क्ष": "ksh", "त्र": "tr", "श्र": "shr"}[pair]
                i += 3
                if i < n and chars[i] in MATRAS:
                    out.append(rep.rstrip("a") + MATRAS[chars[i]])
                    i += 1
                else:
                    out.append(rep)
                continue

        if ch in CONSONANTS:
            base = CONSONANTS[ch]
            if i + 1 < n and chars[i + 1] == NUKTA:
                base = NUKTA_MAP.get(ch, base)
                i += 1
            nxt = chars[i + 1] if i + 1 < n else ""
            if nxt == VIRAMA:
                out.append(base)
                i += 2
                continue
            if nxt in MATRAS:
                mat = MATRAS[nxt]
                if nxt in ("ं", "ँ"):
                    # anusvara keeps inherent 'a' unless end of word
                    out.append(base + "an")
                else:
                    out.append(base + mat)
                i += 2
                # consume trailing anusvara/chandrabindu
                if i < n and chars[i] in ("ं", "ँ"):
                    # Use 'm' before labial consonants
                    next_c = chars[i + 1] if i + 1 < n else ""
                    out.append("m" if next_c in ("प", "फ", "ब", "भ", "म") else "n")
                    i += 1
                continue
            # Inherent vowel 'a' — apply simple Hindi schwa deletion at word end
            if i == n - 1:
                out.append(base)
            else:
                out.append(base + "a")
            i += 1
            continue

        if ch in VOWELS:
            out.append(VOWELS[ch])
            i += 1
            if i < n and chars[i] in ("ं", "ँ"):
                next_c = chars[i + 1] if i + 1 < n else ""
                out.append("m" if next_c in ("प", "फ", "ब", "भ", "म") else "n")
                i += 1
            continue

        if ch in MATRAS:
            out.append(MATRAS[ch])
            i += 1
            continue

        if ch in ("।", "॥"):
            out.append(".")
            i += 1
            continue

        if ch not in (VIRAMA, NUKTA):
            out.append(ch)
        i += 1

    res = "".join(out)
    # Clean awkward doubled vowels/consonants from phonetic rules
    res = re.sub(r"aa+", "aa", res)
    res = re.sub(r"ee+", "ee", res)
    res = re.sub(r"oo+", "oo", res)
    res = res.replace("an" + "n", "an")
    # Common trailing "a" cleanup for short words? Keep natural
    return res


def to_hinglish(text):
    """Converts any Devanagari substrings in text to natural Hinglish; keeps English as-is."""
    if not text or not has_devanagari(text):
        return (text or "").strip()
    parts = TOKEN_RE.findall(text)
    converted = [
        _transliterate_dev_word(p) if has_devanagari(p) else p
        for p in parts
    ]
    return re.sub(r"\s+", " ", "".join(converted)).strip()

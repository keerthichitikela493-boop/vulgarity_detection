import re
import json
from langdetect import detect
from rapidfuzz import fuzz
from transformers import pipeline
from groq import Groq
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate
import os
api_key = os.getenv("GROQ_API_KEY")


# -------------------------------------------------
# Load profanity dictionary
# -------------------------------------------------
with open("profan_words.json", "r", encoding="utf-8") as f:
    profanity_dict = json.load(f)

all_bad_words = set()
for lang in profanity_dict:
    for word in profanity_dict[lang]:
        all_bad_words.add(word.lower())

# -------------------------------------------------
# Build profanity word → language map
# -------------------------------------------------
badword_lang_map = {}

for lang, words in profanity_dict.items():
    for w in words:
        badword_lang_map[w.lower()] = lang

# -------------------------------------------------
# Detect language from profanity words
# -------------------------------------------------
def detect_language_from_profanity(words):
    for w in words:
        lw = w.lower()
        if lw in badword_lang_map:
            return badword_lang_map[lw]
    return "unknown"

## safe words
SAFE_WORDS = {"ho","irruku","irrukku","padi","pattu","dum"}
    


# -------------------------------------------------
# Romanized Language Patterns
# -------------------------------------------------
LANGUAGE_PATTERNS = {
    "telugu": ["nuvvu","nenu","inka","ela","enti","unna","ledu","chala","bagundi","manchi","vaddu","ivvu","pora","pove","ninnu"],
    "tamil": ["nee","naan","enna","irukku","illa","romba","seri","venam","podu","pann","epdi"],
    "kannada": ["ninu","nanu","yenu","illa","chennagide","beda","kod","mad","hegide"],
    "hindi": ["tu","tum","kya","kaise","hai","nahi","acha","theek","kyun","mera","tera","thum"]
}

# -------------------------------------------------
# Transformer (Secondary Detector)
# -------------------------------------------------
classifier = pipeline(
    "text-classification",
    model="unitary/multilingual-toxic-xlm-roberta"
)

# -------------------------------------------------
# Groq LLM (Language fallback only)
# -------------------------------------------------
client = Groq(api_key=api_key)

# -------------------------------------------------
# Normalize
# -------------------------------------------------
def normalize_text(text):
    text = text.lower()
    replacements = {"@":"a","0":"o","1":"i","3":"e","$":"s","4":"a","*":"","!":"i"}
    for k,v in replacements.items():
        text = text.replace(k,v)
    text = re.sub(r'(.)\1{2,}', r'\1', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# -------------------------------------------------
# ISO Language Detection
# -------------------------------------------------
def detect_language(text):
    try:
        return detect(text)
    except:
        return "unknown"
    

# -------------------------------------------------
# Character N-gram Similarity 
# -------------------------------------------------
def char_ngrams(word, n=3):
    return {word[i:i+n] for i in range(len(word)-n+1)}

def ngram_similarity(w1, w2):
    g1 = char_ngrams(w1)
    g2 = char_ngrams(w2)
    if not g1 or not g2:
        return 0
    return len(g1 & g2) / len(g1 | g2)

# -------------------------------------------------
# Romanized Language Detection
# -------------------------------------------------
def detect_romanized_language(text):
    words = text.split()
    scores = {lang:0 for lang in LANGUAGE_PATTERNS}
    for w in words:
        for lang, patterns in LANGUAGE_PATTERNS.items():
            if w in patterns:
                scores[lang]+=1
    if max(scores.values())>0:
        return max(scores,key=scores.get)
    return "unknown"

# -------------------------------------------------
# LLM Language Fallback 
# -------------------------------------------------
def llm_detect_language(text):
    prompt = """Detect language. Return JSON: {"language":""}"""
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role":"user","content":prompt+"\nText:\n"+text}],
        temperature=0
    )
    try:
        content=response.choices[0].message.content
        content=content.replace("```json","").replace("```","").strip()
        return json.loads(content).get("language","unknown")
    except:
        return "unknown"

# -------------------------------------------------
# Transliteration
# -------------------------------------------------
def transliterate_text(text,lang):
    def t(word):
        if lang=="telugu":
            return transliterate(word,sanscript.ITRANS,sanscript.TELUGU)
        elif lang=="tamil":
            return transliterate(word,sanscript.ITRANS,sanscript.TAMIL)
        elif lang=="kannada":
            return transliterate(word,sanscript.ITRANS,sanscript.KANNADA)
        elif lang=="hindi":
            return transliterate(word,sanscript.ITRANS,sanscript.DEVANAGARI)
        return word
    return " ".join(t(w) for w in text.split())



# -------------------------------------------------
# Profanity Check (PRIMARY)
# -------------------------------------------------
def profanity_check(text):
    words = text.split()
    detected = set()

    for word in words:
        w = word.lower().strip()

        # skip safe words 
        if w in SAFE_WORDS:
            continue

        # Exact match
        if w in all_bad_words:
            detected.add(word)
            continue

        # Similarity match
        for bad in all_bad_words:

            # Strong fuzzy match (spelling variations)
            if fuzz.ratio(w, bad) > 85:
                detected.add(word)
                break

            # Character pattern similarity (joined/suffix forms)
            if ngram_similarity(w, bad) > 0.6:
                detected.add(word)
                break

    return list(detected)

# -------------------------------------------------
# Mask Words
# -------------------------------------------------
def mask_words(text,words):
    for w in words:
        text=re.sub(re.escape(w),"*"*len(w),text,flags=re.IGNORECASE)
    return text

# -------------------------------------------------
# Transformer Toxicity (SECONDARY)
# -------------------------------------------------
def transformer_check(text):
    result=classifier(text)[0]
    label=result["label"].lower()
    score=result["score"]
    if score>0.80:
        return "toxic",score
    return "clean",score

# -------------------------------------------------
# Toxicity Level
# -------------------------------------------------
def toxicity_level(score):
    if score<0.60: return "Low"
    elif score<0.85: return "Medium"
    return "High"

# -------------------------------------------------
# MAIN PIPELINE
# -------------------------------------------------
def detect_vulgarity(text):

    #  Normalize
    normalized = normalize_text(text)

    #  Language detection
    final_lang = detect_romanized_language(normalized)

    if final_lang=="unknown":
        iso=detect_language(text)
        iso_map={"en":"english","hi":"hindi","te":"telugu","ta":"tamil","kn":"kannada"}
        final_lang=iso_map.get(iso,"unknown")

    if final_lang=="unknown":
        final_lang=llm_detect_language(text)

    #  Transliteration
    native_text = transliterate_text(normalized,final_lang)

    #  Profanity (PRIMARY)
    vulgar_roman  = profanity_check(normalized)
    vulgar_native = profanity_check(native_text)
    vulgar_words  = list(set(vulgar_roman + vulgar_native))

    ## lang profanity
    word_count =len(normalized.split())
    if word_count <=2 and vulgar_words:
        lang_from_badword = detect_language_from_profanity(vulgar_words)
        if lang_from_badword !="unknown":
            final_lang = lang_from_badword
            native_text = transliterate_text(normalized,final_lang)

    #  Transformer (SECONDARY)
    if vulgar_words:
        label="toxic"
        score=1.0
    else:
        label,score = transformer_check(native_text)

    toxic = (label=="toxic")
    cleaned = mask_words(normalized,vulgar_words)

    # STEP 6 Final
    return {
        "language":final_lang,
        "native_text":native_text,
        "vulgar_words":vulgar_words,
        "contains_vulgarity":toxic,
        "prediction":label,
        "confidence":score,
        "toxicity_level":toxicity_level(score),
        "cleaned_sentence":cleaned
    }

# -------------------------------------------------
# TEST
# -------------------------------------------------
if __name__=="__main__":
    sentence=input("Enter text: ")
    result=detect_vulgarity(sentence)
    print(json.dumps(result,indent=4,ensure_ascii=False))
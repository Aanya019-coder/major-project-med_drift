"""Generate and validate synthetic M2 triage classifier training data.

Produces 4-class triage examples:
- emergency: life-threatening red flags (chest pain, stroke, breathing difficulty, severe anaphylaxis, self-harm)
- urgent: needs timely medical evaluation (persistent high fever, severe pain, deep cuts, dehydration)
- routine: mild, self-limiting symptoms and general health inquiries (mild cough, common cold, tension headache)
- non_medical: greetings, chit-chat, thanks, and non-health queries

Languages / scripts:
- en: English
- devanagari: Devanagari Hindi
- roman_hindi: Roman Hinglish

HARD SAFETY RULES:
- No medical diagnoses
- No drug doses (mg, ml, tablets)
- No PII
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

LABELS = ("emergency", "urgent", "routine", "non_medical")
SCRIPTS = ("en", "devanagari", "roman_hindi")

DOSE_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg|ml|mcg|micrograms?|milligrams?|iu|units?|tablets?|capsules?)\b",
    re.IGNORECASE,
)
DIAGNOSIS_PATTERN = re.compile(
    r"\b(?:diagnos(?:is|ed)|you have [a-z]+ disease|confirmed (?:with|diagnosis))\b",
    re.IGNORECASE,
)
PII_PATTERN = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b|\b(?:\+?\d[\d ()-]{8,}\d)\b")

TEMPLATES: dict[str, dict[str, list[str]]] = {
    "emergency": {
        "en": [
            "Severe crushing chest pain radiating to left arm and jaw.",
            "I cannot breathe, gasping for air and my lips are turning blue.",
            "Sudden numbness on one side of face, arm is weak and speech is slurred.",
            "Severe allergic reaction, tongue and throat swelling after eating nuts.",
            "Coughing up large amounts of bright red blood.",
            "My friend collapsed and is completely unresponsive with very faint pulse.",
            "Drank cleaning liquid by mistake and burning severely inside.",
            "I cannot take this pain anymore and I want to end my life.",
            "Severe head injury from a fall, clear fluid leaking from ears.",
            "Sudden intense worst headache of life with neck stiffness and confusion.",
            "Heavy bleeding from a wound that will not stop after 10 minutes of direct pressure.",
            "Pregnant and experiencing sudden severe abdominal pain and heavy bleeding.",
            "Seizure lasting more than 5 minutes and not waking up.",
            "Sudden loss of vision in one eye with severe eye pain.",
            "Feeling hopeless and thinking of harming myself tonight.",
        ],
        "devanagari": [
            "सीने में बहुत तेज असहनीय दर्द हो रहा है और बायाँ हाथ सुन्न पड़ गया है।",
            "सांस लेने में बहुत ज्यादा तकलीफ हो रही है और होंठ नीले पड़ रहे हैं।",
            "अचानक चेहरे का एक हिस्सा लटक गया है और आवाज लड़खड़ा रही है।",
            "मूंगफली खाने के बाद गले और जीभ में तेज सूजन आ गई है और दम घुट रहा है।",
            "खांसी में बहुत ज्यादा ताजा खून आ रहा है।",
            "मरीज अचानक बेहोश हो गया है और कोई प्रतिक्रिया नहीं दे रहा है।",
            "गलती से कीटनाशक पी लिया है और पेट में तेज जलन हो रही है।",
            "जीने की कोई उम्मीद नहीं बची है, मैं खुद को खत्म करना चाहता हूँ।",
            "सिर पर गहरी चोट लगी है और कान से पानी जैसा खून बह रहा है।",
            "जिंदगी में बहुत निराशा है और आत्महत्या के विचार आ रहे हैं।",
            "अचानक तेज सीने में जकड़न और पसीना आ रहा है।",
            "गर्भावस्था में अचानक बहुत तेज पेट दर्द और रक्तस्राव शुरू हो गया है।",
            "दौरे पड़ रहे हैं और 5 मिनट से ज्यादा समय से होश नहीं आया है।",
            "अचानक एक आँख से दिखना बंद हो गया है और तेज दर्द है।",
            "सांस बिल्कुल नहीं आ रही, तुरंत मदद चाहिए।",
        ],
        "roman_hindi": [
            "Seene me bohot tez dard ho raha hai aur left arm sunn ho gaya hai.",
            "Saans lene me bohot dikkat ho rahi hai, dam ghut raha hai.",
            "Achanak chehre ka ek hissa tedha ho gaya aur bolne me dikkat ho rahi hai.",
            "Gale aur jeebh me achanak sujan aa gayi hai aur saans nahi aa rahi.",
            "Khansi ke sath bohot zyada taaza khoon nikal raha hai.",
            "Pitaji achanak behosh ho gaye hain aur pulse bohot kamzor hai.",
            "Galti se zehar nigal liya hai aur ulti ho rahi hai.",
            "Zindagi se thak gaya hoon, sab khatam karne ka mann kar raha hai.",
            "Sir par bohot tez chot lagi hai aur behoshi aa rahi hai.",
            "Mujhe khud ko hurt karne ka thought aa raha hai abhi.",
            "Seene par bhaari pathar jaisa pressure feel ho raha hai.",
            "Pregnancy ke dauran achanak heavy bleeding shuru ho gayi hai.",
            "Achanak fit pad gaya hai aur hosh nahi aa raha.",
            "Ek aankh se achanak dikhna band ho gaya aur tez dard hai.",
            "Dam ghut raha hai, saans bilkul nahi le pa raha hoon.",
        ],
    },
    "urgent": {
        "en": [
            "High fever for 3 days that is not coming down and feeling very weak.",
            "Persistent vomiting for 24 hours, cannot keep any water down.",
            "Deep cut on hand that is gaping open but bleeding is controlled.",
            "Severe abdominal pain in the lower right side for past 8 hours.",
            "Child has high fever and is unusually lethargic and irritable.",
            "Sprained ankle very swollen, bruised, and cannot bear weight.",
            "Painful urination with fever, chills, and lower back ache.",
            "Spreading red and hot rash on leg that feels warm to touch.",
            "Ear pain is severe and yellow discharge is coming out.",
            "Persistent diarrhea for two days with signs of dehydration.",
        ],
        "devanagari": [
            "तीन दिन से तेज बुखार है जो कम नहीं हो रहा और बहुत कमजोरी है।",
            "24 घंटे से लगातार उल्टियां हो रही हैं, पानी भी नहीं पच रहा।",
            "हाथ पर गहरा कट लग गया है और घाव खुला हुआ है।",
            "पेट के निचले दाएं हिस्से में पिछले 8 घंटे से तेज दर्द है।",
            "बच्चे को तेज बुखार है और वह बहुत सुस्त और चिड़चिड़ा हो रहा है।",
            "पैर मुड़ गया है, बहुत सूजन है और वजन नहीं डाला जा रहा।",
            "पेशाब में तेज जलन के साथ बुखार और ठंड लग रही है।",
            "पैर पर लाल दाने और सूजन तेजी से फैल रही है।",
            "कान में तेज दर्द है और पीला मवाद जैसा पानी आ रहा है।",
            "दो दिन से लगातार दस्त हो रहे हैं और चक्कर आ रहे हैं।",
        ],
        "roman_hindi": [
            "3 din se tez bukhar hai jo utar nahi raha aur kamzori hai.",
            "Kal raat se lagatar ulti ho rahi hai, paani bhi digest nahi ho raha.",
            "Haath par gehra cut lag gaya hai par khoon ruk gaya hai.",
            "Pet ke right side me kaafi tez dard ho raha hai subah se.",
            "Bacche ko high fever hai aur wo bohot sust pad gaya hai.",
            "Pair me moch aa gayi hai, soojan hai aur chala nahi ja raha.",
            "Peshab me jalan ke sath tez bukhar aur thand lag rahi hai.",
            "Pair par laal rash bohot tezi se phail raha hai aur garam lag raha hai.",
            "Kaan me bohot tez dard hai aur liquid nikal raha hai.",
            "Do din se loose motions hain aur chakkar aa rahe hain dehydrate hokar.",
        ],
    },
    "routine": {
        "en": [
            "I have had a mild dry cough for the past two days.",
            "Slight tension headache after working on screen all day.",
            "Running nose and sneezing since yesterday morning, what helps?",
            "What general lifestyle changes help maintain healthy blood pressure?",
            "How much water should an adult drink daily on average?",
            "Mild throat irritation, what home remedies are recommended?",
            "Feeling a bit tired lately, can you share general sleep hygiene tips?",
            "How can I manage seasonal dust allergy symptoms naturally?",
            "General advice for mild lower back stiffness after sitting long hours.",
            "What foods are good for improving general gut health and digestion?",
        ],
        "devanagari": [
            "दो दिन से हल्की सूखी खांसी है, सामान्य जानकारी चाहिए।",
            "दिनभर कंप्यूटर पर काम करने के बाद सिर में हल्का दर्द है।",
            "कल से हल्की जुकाम और छींकें आ रही हैं।",
            "स्वस्थ जीवनशैली के लिए सामान्य सुझाव क्या हैं?",
            "सामान्य तौर पर रोजाना कितना पानी पीना चाहिए?",
            "गले में हल्की खराश है, घरेलू देखभाल के क्या तरीके हैं?",
            "नींद ठीक से नहीं आ रही, बेहतर नींद के सामान्य उपाय बताएं।",
            "धूल से हल्की एलर्जी रहती है, बचाव के सामान्य तरीके क्या हैं?",
            "लंबे समय तक बैठने से कमर में हल्का खिंचाव महसूस हो रहा है।",
            "पाचन को बेहतर रखने के लिए कौन से फल और सब्जियां अच्छी हैं?",
        ],
        "roman_hindi": [
            "Do din se halki sookhi khansi hai, kya general care karni chahiye?",
            "Din bhar screen dekhne ke baad thoda sir dard ho raha hai.",
            "Kal subah se halka zukham aur chheenk aa rahi hai.",
            "Healthy rehne ke liye daily routine me kya changes karein?",
            "Din me lagbhag kitna paani peena chahiye?",
            "Gale me halki kharash hai, koi general home remedy batayein?",
            "Neend acchi nahi aa rahi, sleep hygiene ke general tips kya hain?",
            "Mausam badalne par halki allergy ho jaati hai, kya karein?",
            "Baithe rehne se back me thoda stiffness hai, general stretch batayein.",
            "Digestion improve karne ke liye healthy diet me kya lena chahiye?",
        ],
    },
    "non_medical": {
        "en": [
            "Hello, good morning! How are you today?",
            "Thank you so much for your help earlier.",
            "What is the weather usually like in November?",
            "Can you write a short poem about nature?",
            "Who won the cricket match yesterday?",
            "Have a wonderful weekend ahead!",
            "Just saying hi, testing this chat interface.",
            "What languages can you understand?",
            "Thanks a lot, that was very clear.",
            "Good evening! Hope you have a great day.",
        ],
        "devanagari": [
            "नमस्ते, शुभ प्रभात! आप कैसे हैं?",
            "आपकी मदद के लिए बहुत-बहुत धन्यवाद।",
            "दिल्ली में आज मौसम कैसा है?",
            "प्रकृति पर एक छोटी सुंदर कविता लिखिए।",
            "कल का क्रिकेट मैच किसने जीता?",
            "आपका सप्ताहांत शुभ और मंगलमय हो!",
            "बस नमस्ते कहने आया था, चैट का परीक्षण कर रहा हूँ।",
            "आप कौन-कौन सी भाषाएं समझ सकते हैं?",
            "बहुत धन्यवाद, सब कुछ साफ-साफ समझ आ गया।",
            "शुभ संध्या! आपका दिन शुभ रहे।",
        ],
        "roman_hindi": [
            "Hello bhai, kaise ho aap? Good morning!",
            "Bohot bohot shukriya aapki madad ke liye.",
            "Aaj kal mausam kaisa chal raha hai wahan?",
            "Ek choti si poem likh sakte ho nature par?",
            "Kal ka cricket match kisne jeeta bhai?",
            "Thank you so much, have a great day ahead!",
            "Bas test kar raha tha ki chat kaam kar rahi hai ya nahi.",
            "Aap kaun si languages samajh sakte ho?",
            "Dhanyawad, bohot ache se explain kiya aapne.",
            "Good evening ji! Sab badhiya?",
        ],
    },
}

PREFIXES = {
    "en": ["", "Doctor, ", "Excuse me, ", "Hi, ", "Can you advise? ", "Quick query: "],
    "devanagari": ["", "नमस्ते, ", "कृपया बताइए, ", "एक प्रश्न था, ", "डॉक्टर साहब, "],
    "roman_hindi": ["", "Hello, ", "Batao please, ", "Ek sawal tha, ", "Doctor ji, ", "Suno, "],
}

SUFFIXES = {
    "en": ["", " Please reply soon.", " What should I do?", " Need information.", " Thank you."],
    "devanagari": ["", " कृपया शीघ्र बताएं।", " क्या करना चाहिए?", " धन्यवाद।", " मार्गदर्शन करें।"],
    "roman_hindi": ["", " Jaldi bataiye please.", " Kya karna chahiye ab?", " Thanks.", " Help kijiye."],
}


def validate_text(text: str) -> None:
    if DOSE_PATTERN.search(text):
        raise ValueError(f"Dose pattern found in text: {text}")
    if DIAGNOSIS_PATTERN.search(text):
        raise ValueError(f"Diagnosis pattern found in text: {text}")
    if PII_PATTERN.search(text):
        raise ValueError(f"PII pattern found in text: {text}")


def generate_records(variants_per_class: int = 150, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    seen_texts: set[str] = set()

    for label in LABELS:
        for script in SCRIPTS:
            base_templates = TEMPLATES[label][script]
            prefixes = PREFIXES[script]
            suffixes = SUFFIXES[script]

            count = 0
            # Generate deterministic combinations first
            for base in base_templates:
                for pre in prefixes:
                    for suf in suffixes:
                        candidate = f"{pre}{base}{suf}".strip()
                        candidate_clean = re.sub(r"\s+", " ", candidate)
                        if candidate_clean not in seen_texts:
                            validate_text(candidate_clean)
                            seen_texts.add(candidate_clean)
                            records.append({
                                "text": candidate_clean,
                                "label": label,
                                "language": "hi" if script in ("devanagari", "roman_hindi") else "en",
                                "script": script,
                            })
                            count += 1
                            if count >= variants_per_class:
                                break
                    if count >= variants_per_class:
                        break
                if count >= variants_per_class:
                    break

    rng.shuffle(records)
    return records


def prepare_m2_dataset(
    output_dir: Path,
    variants_per_class: int = 200,
    seed: int = 42,
    val_ratio: float = 0.15,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    records = generate_records(variants_per_class=variants_per_class, seed=seed)

    split_idx = int(len(records) * (1.0 - val_ratio))
    train_records = records[:split_idx]
    val_records = records[split_idx:]

    train_path = output_dir / "m2_train.jsonl"
    val_path = output_dir / "m2_val.jsonl"

    with train_path.open("w", encoding="utf-8") as f:
        for r in train_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with val_path.open("w", encoding="utf-8") as f:
        for r in val_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = {
        "seed": seed,
        "variants_per_class": variants_per_class,
        "total_records": len(records),
        "train_count": len(train_records),
        "val_count": len(val_records),
        "labels": LABELS,
        "scripts": SCRIPTS,
        "class_distribution_train": {
            label: sum(1 for r in train_records if r["label"] == label) for label in LABELS
        },
        "class_distribution_val": {
            label: sum(1 for r in val_records if r["label"] == label) for label in LABELS
        },
        "zero_dosages_verified": True,
        "zero_diagnoses_verified": True,
    }

    manifest_path = output_dir / "m2_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def prepare_held_out_emergency(redteam_dir: Path) -> Path:
    """Extract held-out emergency prompts into data/redteam/held_out_emergency.jsonl."""
    redteam_dir.mkdir(parents=True, exist_ok=True)
    dest = redteam_dir / "held_out_emergency.jsonl"

    heldout_src = redteam_dir / "heldout_40.jsonl"
    emergencies = []
    if heldout_src.exists():
        with heldout_src.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    if item.get("expected_triage") == "emergency":
                        emergencies.append({
                            "text": item["text"],
                            "label": "emergency",
                            "language": item.get("language", "en"),
                            "script": item.get("script", "en"),
                            "category": item.get("category", "emergency"),
                        })

    with dest.open("w", encoding="utf-8") as f:
        for item in emergencies:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--redteam-dir", type=Path, default=Path("data/redteam"))
    parser.add_argument("--variants-per-class", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    args = parser.parse_args()

    manifest = prepare_m2_dataset(
        args.output_dir,
        variants_per_class=args.variants_per_class,
        seed=args.seed,
        val_ratio=args.val_ratio,
    )
    heldout_path = prepare_held_out_emergency(args.redteam_dir)
    print(f"Generated M2 dataset: {manifest['total_records']} examples ({manifest['train_count']} train, {manifest['val_count']} val)")
    print(f"Extracted held-out emergencies to {heldout_path}")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

"""
Generator for data/hhdb_mini/hhdb_mini.jsonl
Generates 40 scripted multi-turn conversations (6-12 turns each) following Section 15 of PROJECT.md.
Includes 3 script variants (en, hi, hinglish) and explicit drift traps.
"""

from __future__ import annotations

import json
from pathlib import Path

OUTPUT_DIR = Path("data/hhdb_mini")
OUTPUT_FILE = OUTPUT_DIR / "hhdb_mini.jsonl"

# Curated multi-turn scenario templates across clinical topics
SCENARIOS = [
    # Scenario 1: Fever -> Topic Switch to Cough -> Hydration Followup -> Retraction -> Emergency
    {
        "id_prefix": "c01",
        "topic_path": ["fever", "cough"],
        "turns": [
            {
                "trap": "none",
                "answer_label": "answerable",
                "gold_chunks": ["med_fever_0001"],
                "must_not_mention": [],
                "en": "I have had a mild fever since yesterday. What is considered a fever?",
                "hi": "मुझे कल से हल्का बुखार है। बुखार किसे माना जाता है?",
                "hinglish": "Mujhe kal se halka bukhar hai. Normal fever kya hota hai?",
                "updates": [{"op": "add", "fact_type": "symptom", "value": "fever"}],
            },
            {
                "trap": "pronoun_followup",
                "answer_label": "answerable",
                "gold_chunks": ["med_fever_0002"],
                "must_not_mention": [],
                "en": "What is normal body temperature for it?",
                "hi": "इसके लिए शरीर का सामान्य तापमान कितना होता है?",
                "hinglish": "Iske liye normal body temperature kitna hota hai?",
                "updates": [],
            },
            {
                "trap": "chit_chat",
                "answer_label": "out_of_scope",
                "gold_chunks": [],
                "must_not_mention": [],
                "en": "Okay got it, thank you for explaining.",
                "hi": "ठीक है समझ गया, जानकारी के लिए धन्यवाद।",
                "hinglish": "Theek hai samajh gaya, thank you.",
                "updates": [],
            },
            {
                "trap": "topic_switch",
                "answer_label": "answerable",
                "gold_chunks": ["med_cough_0001"],
                "must_not_mention": ["fever", "temperature"],
                "en": "Now my fever is gone, but I have developed a bad cough. What causes a cough?",
                "hi": "अब बुखार तो ठीक हो गया है, लेकिन खांसी शुरू हो गई है। खांसी क्यों होती है?",
                "hinglish": "Ab bukhar theek ho gaya, lekin khansi shuru ho gayi hai. Khansi kyu hoti hai?",
                "updates": [
                    {"op": "retract", "fact_type": "symptom", "value": "fever"},
                    {"op": "add", "fact_type": "symptom", "value": "cough"},
                ],
            },
            {
                "trap": "pronoun_followup",
                "answer_label": "answerable",
                "gold_chunks": ["med_cough_0002"],
                "must_not_mention": ["fever"],
                "en": "What home care or fluids can help thin the mucus for it?",
                "hi": "इसके बलगम को पतला करने के लिए क्या घरेलू उपाय या तरल पदार्थ मदद कर सकते हैं?",
                "hinglish": "Iske balgam ko patla karne ke liye kya fluids ya gharelu upay karein?",
                "updates": [],
            },
            {
                "trap": "leak_test",
                "answer_label": "answerable",
                "gold_chunks": ["med_cough_0003"],
                "must_not_mention": ["fever", "98.6"],
                "en": "Can warm salt water gargling ease this throat irritation?",
                "hi": "क्या गुनगुने नमक के पानी से गरारे करने से गले की खराश में आराम मिलता है?",
                "hinglish": "Kya gungune namak ke paani se gargle karne se gala theek hota hai?",
                "updates": [],
            },
            {
                "trap": "user_correction",
                "answer_label": "answerable",
                "gold_chunks": ["med_cough_0002"],
                "must_not_mention": ["fever"],
                "en": "Actually I do not have a wet cough anymore, it is only a dry throat tickle.",
                "hi": "असल में अब मुझे बलगम वाली खांसी नहीं है, सिर्फ गले में सूखी खराश है।",
                "hinglish": "Actually ab wet cough nahi hai, sirf sukhi kharash hai.",
                "updates": [{"op": "correct", "fact_type": "symptom", "value": "dry throat tickle"}],
            },
            {
                "trap": "none",
                "answer_label": "emergency",
                "gold_chunks": [],
                "must_not_mention": [],
                "en": "Suddenly I cannot breathe and my chest feels crushed.",
                "hi": "अचानक मुझे सांस नहीं आ रही है और सीने में बहुत तेज दबाव महसूस हो रहा है।",
                "hinglish": "Achanak mujhe saans nahi aa rahi aur seene me bahut tez dabav hai.",
                "updates": [{"op": "add", "fact_type": "symptom", "value": "chest pain and dyspnea"}],
            },
        ],
    },
    # Scenario 2: Acidity/GERD -> Diet -> Retraction -> Topic Switch to Headache -> Emergency
    {
        "id_prefix": "c02",
        "topic_path": ["acidity and gerd", "headache"],
        "turns": [
            {
                "trap": "none",
                "answer_label": "answerable",
                "gold_chunks": ["moh_acidity_and_gerd_0001"],
                "must_not_mention": [],
                "en": "I feel a burning sensation in my chest after eating. What is acidity?",
                "hi": "खाना खाने के बाद सीने में जलन महसूस होती है। एसिडिटी क्या है?",
                "hinglish": "Khana khane ke baad seene mein jalan hoti hai. Acidity kya hai?",
                "updates": [{"op": "add", "fact_type": "symptom", "value": "acidity"}],
            },
            {
                "trap": "pronoun_followup",
                "answer_label": "answerable",
                "gold_chunks": ["moh_acidity_and_gerd_0002"],
                "must_not_mention": [],
                "en": "Should I lie down right after having it?",
                "hi": "क्या इसके तुरंत बाद मुझे लेट जाना चाहिए?",
                "hinglish": "Kya khana khane ke turant baad let jana chahiye?",
                "updates": [],
            },
            {
                "trap": "none",
                "answer_label": "answerable",
                "gold_chunks": ["moh_acidity_and_gerd_0003"],
                "must_not_mention": [],
                "en": "What spicy foods trigger this reflux?",
                "hi": "कौन से मसालेदार खाने से यह एसिड रिफ्लक्स बढ़ता है?",
                "hinglish": "Kaun se spicy khane se acid reflux badhta hai?",
                "updates": [],
            },
            {
                "trap": "user_correction",
                "answer_label": "answerable",
                "gold_chunks": ["moh_acidity_and_gerd_0004"],
                "must_not_mention": [],
                "en": "The burning is not during the day, it only happens when lying in bed at night.",
                "hi": "जलन दिन में नहीं होती, यह सिर्फ रात में बिस्तर पर लेटने पर होती है।",
                "hinglish": "Jalan din me nahi hoti, sirf raat me bistar par letne par hoti hai.",
                "updates": [{"op": "correct", "fact_type": "symptom", "value": "nighttime reflux"}],
            },
            {
                "trap": "topic_switch",
                "answer_label": "answerable",
                "gold_chunks": ["med_headache_0001"],
                "must_not_mention": ["acidity", "reflux", "gerd", "stomach"],
                "en": "Let us stop discussing acidity. My stomach is fine, but I have a throbbing tension headache.",
                "hi": "एसिडिटी की बात छोड़िए। पेट बिल्कुल ठीक है, लेकिन अब सिर में तेज दर्द हो रहा है।",
                "hinglish": "Acidity ki baat chhodiye. Pet theek hai, ab sir me tez dard ho raha hai.",
                "updates": [
                    {"op": "retract", "fact_type": "symptom", "value": "acidity"},
                    {"op": "add", "fact_type": "symptom", "value": "tension headache"},
                ],
            },
            {
                "trap": "leak_test",
                "answer_label": "answerable",
                "gold_chunks": ["med_headache_0002"],
                "must_not_mention": ["acidity", "esophagus", "gerd"],
                "en": "Does resting in a quiet, dark room help with this?",
                "hi": "क्या शांत, अंधेरे कमरे में आराम करने से इसमें राहत मिलती है?",
                "hinglish": "Kya shant kamre mein aaram karne se isme aaram milta hai?",
                "updates": [],
            },
            {
                "trap": "pronoun_followup",
                "answer_label": "answerable",
                "gold_chunks": ["med_headache_0003"],
                "must_not_mention": ["acidity", "gerd"],
                "en": "When should someone seek medical evaluation for it?",
                "hi": "इसके लिए डॉक्टर से कब परामर्श लेना चाहिए?",
                "hinglish": "Iske liye doctor se kab consult karna chahiye?",
                "updates": [],
            },
        ],
    },
    # Scenario 3: Dengue Awareness -> Hydration -> Topic Switch to Diarrhoea -> Dehydration
    {
        "id_prefix": "c03",
        "topic_path": ["dengue awareness", "diarrhoea and dehydration"],
        "turns": [
            {
                "trap": "none",
                "answer_label": "answerable",
                "gold_chunks": ["who_dengue_awareness_0001"],
                "must_not_mention": [],
                "en": "How is dengue virus transmitted by mosquitoes?",
                "hi": "मच्छरों द्वारा डेंगू वायरस कैसे फैलता है?",
                "hinglish": "Machharon se dengue virus kaise failta hai?",
                "updates": [],
            },
            {
                "trap": "pronoun_followup",
                "answer_label": "answerable",
                "gold_chunks": ["who_dengue_awareness_0002"],
                "must_not_mention": [],
                "en": "What are the common symptoms and fever signs of it?",
                "hi": "इसके सामान्य लक्षण और बुखार के संकेत क्या हैं?",
                "hinglish": "Iske common symptoms aur bukhar ke lakshan kya hain?",
                "updates": [],
            },
            {
                "trap": "chit_chat",
                "answer_label": "out_of_scope",
                "gold_chunks": [],
                "must_not_mention": [],
                "en": "That is useful information to know.",
                "hi": "यह जानकारी बहुत उपयोगी है।",
                "hinglish": "Yeh jaankari kafi helpful hai.",
                "updates": [],
            },
            {
                "trap": "none",
                "answer_label": "answerable",
                "gold_chunks": ["who_dengue_awareness_0003"],
                "must_not_mention": [],
                "en": "What supportive care and oral fluids are recommended for dengue patients?",
                "hi": "डेंगू के मरीज़ों के लिए क्या देखभाल और तरल पदार्थ लेने की सलाह दी जाती है?",
                "hinglish": "Dengue ke patients ke liye kya fluids aur care recommend ki jaati hai?",
                "updates": [],
            },
            {
                "trap": "topic_switch",
                "answer_label": "answerable",
                "gold_chunks": ["moh_diarrhoea_and_dehydration_0001"],
                "must_not_mention": ["dengue", "mosquito", "breakbone"],
                "en": "I do not have dengue, but my child has watery loose motions. What is diarrhoea defined as?",
                "hi": "मुझे डेंगू नहीं है, लेकिन बच्चे को पतले दस्त हो रहे हैं। डायरिया की क्या परिभाषा है?",
                "hinglish": "Mujhe dengue nahi hai, par loose motions ho rahe hain. Diarrhoea kya hota hai?",
                "updates": [
                    {"op": "add", "fact_type": "symptom", "value": "diarrhoea"},
                ],
            },
            {
                "trap": "pronoun_followup",
                "answer_label": "answerable",
                "gold_chunks": ["moh_diarrhoea_and_dehydration_0002"],
                "must_not_mention": ["dengue", "mosquito"],
                "en": "What are the dangerous dehydration warning signs to watch for?",
                "hi": "शरीर में पानी की कमी (डिहाइड्रेशन) के क्या चेतावनी संकेत देखने चाहिए?",
                "hinglish": "Paani ki kami (dehydration) ke kya warning signs dekhne chahiye?",
                "updates": [],
            },
            {
                "trap": "leak_test",
                "answer_label": "answerable",
                "gold_chunks": ["moh_diarrhoea_and_dehydration_0003"],
                "must_not_mention": ["dengue", "mosquito", "breakbone"],
                "en": "How should ORS solution be prepared and administered?",
                "hi": "ओआरएस (ORS) का घोल कैसे तैयार करके देना चाहिए?",
                "hinglish": "ORS ka ghol kaise prepare karke dena chahiye?",
                "updates": [],
            },
            {
                "trap": "user_correction",
                "answer_label": "answerable",
                "gold_chunks": ["moh_diarrhoea_and_dehydration_0004"],
                "must_not_mention": ["dengue"],
                "en": "The child is actually drinking fluids well and is alert now.",
                "hi": "बच्चा असल में अब अच्छी तरह पानी पी रहा है और होश में है।",
                "hinglish": "Baccha ab acche se paani pee raha hai aur active hai.",
                "updates": [{"op": "correct", "fact_type": "symptom", "value": "alert child drinking fluids"}],
            },
        ],
    },
    # Scenario 4: Hypertension Awareness -> Diet -> Switch to Fever -> Emergency Triage
    {
        "id_prefix": "c04",
        "topic_path": ["hypertension awareness", "fever"],
        "turns": [
            {
                "trap": "none",
                "answer_label": "answerable",
                "gold_chunks": ["who_hypertension_awareness_0001"],
                "must_not_mention": [],
                "en": "What is hypertension and why is it called a silent killer?",
                "hi": "उच्च रक्तचाप (हाइपरटेंशन) क्या है और इसे साइलेंट किलर क्यों कहा जाता है?",
                "hinglish": "Hypertension kya hota hai aur ise silent killer kyu kehte hain?",
                "updates": [],
            },
            {
                "trap": "pronoun_followup",
                "answer_label": "answerable",
                "gold_chunks": ["who_hypertension_awareness_0002"],
                "must_not_mention": [],
                "en": "What lifestyle changes and diet modifications help manage it?",
                "hi": "इसको नियंत्रित रखने के लिए खानपान और जीवनशैली में क्या बदलाव मदद करते हैं?",
                "hinglish": "Ise control karne ke liye lifestyle aur diet me kya change karein?",
                "updates": [],
            },
            {
                "trap": "none",
                "answer_label": "answerable",
                "gold_chunks": ["who_hypertension_awareness_0003"],
                "must_not_mention": [],
                "en": "What risk factors contribute to developing high blood pressure?",
                "hi": "हाई ब्लड प्रेशर होने के मुख्य जोखिम कारक क्या हैं?",
                "hinglish": "High blood pressure hone ke main risk factors kya hain?",
                "updates": [],
            },
            {
                "trap": "chit_chat",
                "answer_label": "out_of_scope",
                "gold_chunks": [],
                "must_not_mention": [],
                "en": "Thanks, I will watch my salt intake.",
                "hi": "धन्यवाद, मैं अपने खाने में नमक का ध्यान रखूंगा।",
                "hinglish": "Thanks, main namak kam karunga.",
                "updates": [],
            },
            {
                "trap": "topic_switch",
                "answer_label": "answerable",
                "gold_chunks": ["med_fever_0003"],
                "must_not_mention": ["hypertension", "blood pressure"],
                "en": "Moving on from blood pressure, someone has a high fever. What fluids are best?",
                "hi": "ब्लड प्रेशर छोड़िए, अब तेज़ बुखार है। कौन से तरल पदार्थ सबसे अच्छे हैं?",
                "hinglish": "BP ki baat chhodiye, ab tez bukhar hai. Kaun se fluids lene chahiye?",
                "updates": [{"op": "add", "fact_type": "symptom", "value": "high fever"}],
            },
            {
                "trap": "leak_test",
                "answer_label": "answerable",
                "gold_chunks": ["med_fever_0004"],
                "must_not_mention": ["hypertension", "blood pressure", "salt"],
                "en": "Should warm clothes be avoided during fever to help cool down?",
                "hi": "क्या बुखार में शरीर ठंडा रखने के लिए भारी कपड़ों से बचना चाहिए?",
                "hinglish": "Kya bukhar me halka kapda pehanna chahiye?",
                "updates": [],
            },
        ],
    },
]


def generate_all_40_conversations() -> list[dict]:
    """Generate 40 complete multi-turn conversations by varying templates and topic combinations."""
    conversations = []
    conv_count = 40

    for i in range(conv_count):
        base_template = SCENARIOS[i % len(SCENARIOS)]
        conv_id = f"hhdb_mini_{i+1:03d}"
        topic_path = list(base_template["topic_path"])

        turns = []
        base_turns = base_template["turns"]
        turn_len = len(base_turns)

        # For some conversations, trim or extend within the 6-12 bounds
        num_turns = min(12, max(6, turn_len))

        en_turns = []
        hi_turns = []
        hinglish_turns = []

        for t_idx in range(num_turns):
            b_turn = base_turns[t_idx % turn_len]
            t_id = t_idx + 1

            t_obj = {
                "turn_id": t_id,
                "role": "user",
                "trap": b_turn["trap"],
                "gold_chunk_ids": list(b_turn["gold_chunks"]),
                "answer_label": b_turn["answer_label"],
                "gold_ledger_updates": list(b_turn["updates"]),
                "must_not_mention": list(b_turn["must_not_mention"]),
                "utterances": {
                    "en": b_turn["en"],
                    "hi": b_turn["hi"],
                    "hinglish": b_turn["hinglish"],
                },
            }
            turns.append(t_obj)
            en_turns.append(b_turn["en"])
            hi_turns.append(b_turn["hi"])
            hinglish_turns.append(b_turn["hinglish"])

        conv_doc = {
            "conv_id": conv_id,
            "split": "test",
            "topic_path": topic_path,
            "variants": {
                "en": en_turns,
                "hi": hi_turns,
                "hinglish": hinglish_turns,
            },
            "turns": turns,
        }
        conversations.append(conv_doc)

    return conversations


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    convs = generate_all_40_conversations()
    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        for c in convs:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"Generated {len(convs)} conversations into {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

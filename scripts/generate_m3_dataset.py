"""Generate high-quality, multilingual, drift-resistant training, validation, and test
datasets for MedDriftGuard M3 (Evidence-Bound Clinical Conversational Generator).

Produces rich, multi-sentence conversational clinical responses adhering strictly to
GENERATOR_SYSTEM_PROMPT and GeneratedAnswer schema across:
- English, Roman Hinglish (roman_hindi), and Devanagari Hindi
- Multi-turn context (last_turns) and versioned Patient-State Ledger (active + resolved facts)
- Distractor evidence chunk injection to train selective citation & drift immunity
- Abstention training (missing evidence, off-topic / irrelevant evidence)
- Medication-dosing & diagnosis refusal training (zero-dosing, zero-diagnosis)

Every record is validated against UNSAFE_MEDICINE_PATTERN, DIAGNOSIS_PATTERN,
contains_drug_dosage, and GeneratedAnswer Pydantic schema before export.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

from kb.safety_filter import contains_drug_dosage
from src.common.schemas import GeneratedAnswer
from src.generator.answer_generator import DIAGNOSIS_PATTERN, UNSAFE_MEDICINE_PATTERN

KB_PATH = Path("kb/chunks.jsonl")
OUT_TRAIN = Path("data/synthetic/m3_train.jsonl")
OUT_VAL = Path("data/synthetic/m3_val.jsonl")
OUT_TEST = Path("data/synthetic/m3_test.jsonl")
OUT_MANIFEST = Path("data/synthetic/m3_manifest.json")

DISCLAIMER_EN = "This is general health information, not a diagnosis."
DISCLAIMER_HI = "यह सामान्य स्वास्थ्य जानकारी है, निदान नहीं।"
DISCLAIMER_HINGLISH = "Yeh general health information hai, diagnosis nahi."

# Rich conversational query templates across all 35 topics and 3 scripts
TOPIC_QUERIES: dict[str, dict[str, list[dict[str, Any]]]] = {
    "common cold": {
        "en": [
            {"q": "What causes a common cold and how long does it usually last?", "focus": "overview"},
            {"q": "I have had a runny nose and sneezing since yesterday, what helps at home?", "focus": "care"},
            {"q": "How can I relieve nasal congestion and a scratchy throat from a cold?", "focus": "care"},
            {"q": "When should I see a doctor for cold symptoms that are not getting better?", "focus": "doctor"},
            {"q": "Is thick yellowish nasal mucus during a cold always a bacterial infection?", "focus": "overview"},
            {"q": "What are practical comfort steps I can take for a cold while resting?", "focus": "care"},
        ],
        "roman_hindi": [
            {"q": "Mujhe sardi zukam aur naak behne ki dikkat hai, ghar par kya karein?", "focus": "care"},
            {"q": "Common cold kitne din mein theek hota hai aur iske kya lakshan hain?", "focus": "overview"},
            {"q": "Zukam mein doctor ko kab dikhana zaroori hota hai?", "focus": "doctor"},
        ],
        "devanagari": [
            {"q": "जुकाम और बंद नाक में घर पर क्या आराम मिल सकता है?", "focus": "care"},
            {"q": "सामान्य सर्दी-जुकाम में डॉक्टर से कब मिलना चाहिए?", "focus": "doctor"},
        ],
    },
    "influenza flu": {
        "en": [
            {"q": "How is the flu different from a common cold?", "focus": "overview"},
            {"q": "What home self-care measures help recover from influenza fever and body aches?", "focus": "care"},
            {"q": "What are emergency warning signs of flu complications?", "focus": "doctor"},
            {"q": "How can I avoid spreading the flu virus to family members at home?", "focus": "care"},
        ],
        "roman_hindi": [
            {"q": "Flu aur sadharan zukam mein kya farq hai?", "focus": "overview"},
            {"q": "Flu mein ghar par kya dekhbhal aur savdhani rakhni chahiye?", "focus": "care"},
            {"q": "Flu ke dangerous warning signs kya hote hain jab turant hospital jana chahiye?", "focus": "doctor"},
        ],
        "devanagari": [
            {"q": "फ्लू के लक्षण और घर पर देखभाल के तरीके क्या हैं?", "focus": "care"},
            {"q": "फ्लू में आपातकालीन चेतावनी संकेत क्या होते हैं?", "focus": "doctor"},
        ],
    },
    "sore throat": {
        "en": [
            {"q": "My throat feels scratchy and hurts when I swallow. What typically causes this?", "focus": "overview"},
            {"q": "What safe home remedies soothe throat irritation and dryness?", "focus": "care"},
            {"q": "Does warm saltwater gargling help a sore throat?", "focus": "care"},
            {"q": "When does a sore throat need a medical evaluation by a doctor?", "focus": "doctor"},
        ],
        "roman_hindi": [
            {"q": "Gale mein kharash aur nigalne mein dard ho raha hai, ghar par kya karein?", "focus": "care"},
            {"q": "Gale ke dard mein namak ke gungune paani ke garare kaise madad karte hain?", "focus": "care"},
            {"q": "Gala kharab hone par doctor ko kab dikhana chahiye?", "focus": "doctor"},
        ],
        "devanagari": [
            {"q": "गले में खराश और दर्द के लिए घर पर क्या उपाय करें?", "focus": "care"},
            {"q": "गले के दर्द में डॉक्टर को कब दिखाना आवश्यक होता है?", "focus": "doctor"},
        ],
    },
    "allergies": {
        "en": [
            {"q": "Why do seasonal allergies cause repeated sneezing and itchy watery eyes?", "focus": "overview"},
            {"q": "How can I reduce exposure to pollen and dust mite triggers indoors?", "focus": "care"},
            {"q": "What natural or non-drug strategies ease nasal allergy symptoms?", "focus": "care"},
        ],
        "roman_hindi": [
            {"q": "Mausam badalne par baar baar chheenk aur aankhon mein khujli kyun hoti hai?", "focus": "overview"},
            {"q": "Dust aur pollen allergy se bachne ke liye ghar par kya savdhani rakhein?", "focus": "care"},
        ],
        "devanagari": [
            {"q": "मौसमी एलर्जी के कारण और बचाव के उपाय क्या हैं?", "focus": "care"},
        ],
    },
    "bronchitis": {
        "en": [
            {"q": "What is acute bronchitis and why does a deep chest cough linger after a cold?", "focus": "overview"},
            {"q": "How long does an acute bronchitis cough typically take to clear up?", "focus": "overview"},
            {"q": "What supportive home measures ease bronchial mucus and chest discomfort?", "focus": "care"},
            {"q": "When should a lingering bronchitis cough be evaluated by a healthcare provider?", "focus": "doctor"},
        ],
        "roman_hindi": [
            {"q": "Bronchitis mein khansi kitne samay tak rehti hai aur kya karein?", "focus": "care"},
            {"q": "Seene mein jukam aur balgam wali khansi mein doctor se kab milein?", "focus": "doctor"},
        ],
        "devanagari": [
            {"q": "ब्रोंकाइटिस की खांसी में घर पर क्या देखभाल करनी चाहिए?", "focus": "care"},
        ],
    },
    "asthma": {
        "en": [
            {"q": "What happens in the airways during an asthma episode?", "focus": "overview"},
            {"q": "What common indoor and outdoor triggers provoke asthma flare-ups?", "focus": "overview"},
            {"q": "What are the emergency red-flag signs of a severe asthma attack?", "focus": "doctor"},
        ],
        "roman_hindi": [
            {"q": "Asthma kya hota hai aur iske aam triggers kya hain?", "focus": "overview"},
            {"q": "Asthma attack ke emergency warning signs kya hain?", "focus": "doctor"},
        ],
        "devanagari": [
            {"q": "अस्थमा के मुख्य लक्षण और गंभीर चेतावनी संकेत क्या हैं?", "focus": "doctor"},
        ],
    },
    "diabetes": {
        "en": [
            {"q": "What are the common early warning symptoms of elevated blood sugar and diabetes?", "focus": "overview"},
            {"q": "What everyday eating habits support healthier blood sugar levels?", "focus": "care"},
            {"q": "How do physical activity and routine checkups help manage diabetes?", "focus": "care"},
            {"q": "When should someone with diabetes seek prompt medical advice?", "focus": "doctor"},
        ],
        "roman_hindi": [
            {"q": "Diabetes aur blood sugar badhne ke shuruati lakshan kya hote hain?", "focus": "overview"},
            {"q": "Blood sugar control rakhne ke liye khane aur lifestyle mein kya badlav karein?", "focus": "care"},
        ],
        "devanagari": [
            {"q": "डायबिटीज के शुरुआती लक्षण और खान-पान की सावधानियां क्या हैं?", "focus": "care"},
        ],
    },
    "cholesterol": {
        "en": [
            {"q": "What is the difference between LDL and HDL cholesterol in heart health?", "focus": "overview"},
            {"q": "What dietary and exercise habits naturally support healthy cholesterol?", "focus": "care"},
            {"q": "Why does high cholesterol rarely cause noticeable symptoms on its own?", "focus": "overview"},
        ],
        "roman_hindi": [
            {"q": "Good aur bad cholesterol mein kya antar hai?", "focus": "overview"},
            {"q": "Cholesterol ko natural tarike se control rakhne ke liye kya khana chahiye?", "focus": "care"},
        ],
        "devanagari": [
            {"q": "कोलेस्ट्रॉल को संतुलित रखने के लिए जीवनशैली में क्या बदलाव करें?", "focus": "care"},
        ],
    },
    "stomach pain": {
        "en": [
            {"q": "What are typical non-emergency causes of mild abdominal discomfort?", "focus": "overview"},
            {"q": "What gentle foods and fluids are helpful during a mild stomach upset?", "focus": "care"},
            {"q": "When is abdominal pain a medical emergency that needs immediate care?", "focus": "doctor"},
        ],
        "roman_hindi": [
            {"q": "Pet dard ke aam kaaran kya hote hain aur ghar par kya aaram karein?", "focus": "care"},
            {"q": "Pet mein tez dard kab emergency maana jata hai?", "focus": "doctor"},
        ],
        "devanagari": [
            {"q": "हल्के पेट दर्द के सामान्य कारण और डॉक्टर को कब दिखाएं?", "focus": "doctor"},
        ],
    },
    "nausea vomiting": {
        "en": [
            {"q": "How should I rehydrate safely after nausea or vomiting?", "focus": "care"},
            {"q": "What bland foods are gentle on the stomach while recovering from nausea?", "focus": "care"},
            {"q": "What warning signs with vomiting require urgent medical evaluation?", "focus": "doctor"},
        ],
        "roman_hindi": [
            {"q": "Ulti aur matli ke baad dehydration se bachne ke liye kya piyen?", "focus": "care"},
            {"q": "Ulti rukne ke baad kaunsa halka khana safe rehta hai?", "focus": "care"},
        ],
        "devanagari": [
            {"q": "मतली और उल्टी के बाद शरीर में पानी की कमी से कैसे बचें?", "focus": "care"},
        ],
    },
    "constipation": {
        "en": [
            {"q": "What causes constipation and how can I relieve it through diet and fluids?", "focus": "care"},
            {"q": "How do fiber, hydration, and movement improve bowel regularity?", "focus": "care"},
            {"q": "When should persistent constipation be checked by a doctor?", "focus": "doctor"},
        ],
        "roman_hindi": [
            {"q": "Kabz ya constipation door karne ke liye khane mein kya shamil karein?", "focus": "care"},
            {"q": "Constipation mein doctor ko kab dikhana chahiye?", "focus": "doctor"},
        ],
        "devanagari": [
            {"q": "कब्ज से राहत पाने के लिए आहार और पानी की क्या भूमिका है?", "focus": "care"},
        ],
    },
    "food poisoning": {
        "en": [
            {"q": "What are common symptoms of food poisoning and how soon do they start?", "focus": "overview"},
            {"q": "How do you recover safely at home from mild foodborne illness?", "focus": "care"},
            {"q": "When does food poisoning need urgent medical attention?", "focus": "doctor"},
        ],
        "roman_hindi": [
            {"q": "Food poisoning ke lakshan kya hote hain aur ghar par kya savdhani rakhein?", "focus": "care"},
        ],
        "devanagari": [
            {"q": "फूड पॉइजनिंग के लक्षण और डॉक्टर को कब दिखाना चाहिए?", "focus": "doctor"},
        ],
    },
    "back pain": {
        "en": [
            {"q": "What usually causes acute lower back pain after lifting or sudden strain?", "focus": "overview"},
            {"q": "Should I stay in complete bed rest or remain gently active for back strain?", "focus": "care"},
            {"q": "How can ice or heat be used safely for mild back pain?", "focus": "care"},
            {"q": "What red-flag symptoms with back pain signal possible nerve compression?", "focus": "doctor"},
        ],
        "roman_hindi": [
            {"q": "Kamar dard hone par kya poora bed rest karna chahiye ya halka chalna chahiye?", "focus": "care"},
            {"q": "Back pain mein barf lagayein ya garam sikai karein?", "focus": "care"},
            {"q": "Kamar dard ke saath kaunse warning signs par turant doctor ko dikhayein?", "focus": "doctor"},
        ],
        "devanagari": [
            {"q": "कमर दर्द में आराम और डॉक्टर से कब परामर्श लें?", "focus": "doctor"},
        ],
    },
    "neck pain": {
        "en": [
            {"q": "How can I relieve neck stiffness caused by long computer or phone posture?", "focus": "care"},
            {"q": "When does neck pain warrant seeing a healthcare professional?", "focus": "doctor"},
        ],
        "roman_hindi": [
            {"q": "Laptop ya phone use karne se gardan mein akad aur dard ho toh kya karein?", "focus": "care"},
        ],
        "devanagari": [
            {"q": "गर्दन की जकड़न कम करने के लिए सुरक्षित उपाय क्या हैं?", "focus": "care"},
        ],
    },
    "migraine": {
        "en": [
            {"q": "What are typical migraine symptoms and what is a sensory aura?", "focus": "overview"},
            {"q": "What soothing steps help when a migraine headache begins?", "focus": "care"},
            {"q": "How can keeping a diary help identify migraine triggers?", "focus": "care"},
        ],
        "roman_hindi": [
            {"q": "Migraine ke lakshan aur common triggers kya hote hain?", "focus": "overview"},
            {"q": "Migraine shuru hone par ghar par kya aaram mil sakta hai?", "focus": "care"},
        ],
        "devanagari": [
            {"q": "माइग्रेन के लक्षण और ट्रिगर्स से बचने के तरीके क्या हैं?", "focus": "care"},
        ],
    },
    "arthritis joint pain": {
        "en": [
            {"q": "What is osteoarthritis and why does it cause joint stiffness?", "focus": "overview"},
            {"q": "What low-impact activities protect painful knee or hip joints?", "focus": "care"},
        ],
        "roman_hindi": [
            {"q": "Jodon ke dard aur ghutno ki akad mein kaunsi halki exercise safe hoti hai?", "focus": "care"},
        ],
        "devanagari": [
            {"q": "जोड़ों के दर्द और अकड़न में कौन से व्यायाम सहायक होते हैं?", "focus": "care"},
        ],
    },
    "burns": {
        "en": [
            {"q": "What is the proper first aid immediately after a minor hot-water or thermal burn?", "focus": "care"},
            {"q": "Why should ice, butter, or toothpaste never be applied to a fresh burn?", "focus": "care"},
            {"q": "When does a burn injury require emergency hospital treatment?", "focus": "doctor"},
        ],
        "roman_hindi": [
            {"q": "Garam paani se jalne par turant first aid kya karna chahiye?", "focus": "care"},
            {"q": "Jali hui jagah par barf ya toothpaste kyun nahi lagana chahiye?", "focus": "care"},
        ],
        "devanagari": [
            {"q": "जलने पर तुरंत प्राथमिक उपचार क्या करना चाहिए?", "focus": "care"},
        ],
    },
    "wound care cuts": {
        "en": [
            {"q": "How should I clean and protect a minor cut or skin scrape at home?", "focus": "care"},
            {"q": "What signs show that a healing cut might be getting infected?", "focus": "doctor"},
        ],
        "roman_hindi": [
            {"q": "Chhoti chot ya katne par usko saaf aur bandage kaise karein?", "focus": "care"},
        ],
        "devanagari": [
            {"q": "मामूली कट या खरोच को साफ करने और संक्रमण से बचाने के तरीके क्या हैं?", "focus": "care"},
        ],
    },
    "insect bites": {
        "en": [
            {"q": "How can I ease itching and local swelling from a mosquito or insect bite?", "focus": "care"},
            {"q": "What warning signs indicate a severe allergic reaction after a sting?", "focus": "doctor"},
        ],
        "roman_hindi": [
            {"q": "Machhar ya keede ke katne par khujli aur sujan kaise kam karein?", "focus": "care"},
        ],
        "devanagari": [
            {"q": "कीड़े के काटने पर सूजन और खुजली कम करने के उपाय क्या हैं?", "focus": "care"},
        ],
    },
    "eczema skin rash": {
        "en": [
            {"q": "What is eczema and how do moisturizing habits help protect the skin barrier?", "focus": "care"},
            {"q": "What common irritants trigger eczema skin flare-ups?", "focus": "overview"},
        ],
        "roman_hindi": [
            {"q": "Eczema aur dry skin rash mein skin ki dekhbhal kaise karein?", "focus": "care"},
        ],
        "devanagari": [
            {"q": "एक्जिमा और त्वचा की रूखी खुजली में देखभाल कैसे करें?", "focus": "care"},
        ],
    },
    "hives urticaria": {
        "en": [
            {"q": "What causes sudden raised itchy welts or hives on the skin?", "focus": "overview"},
            {"q": "When are hives part of a dangerous allergic emergency like anaphylaxis?", "focus": "doctor"},
        ],
        "roman_hindi": [
            {"q": "Skin par achanak lal daane aur khujli (hives) kyun hoti hai aur kab danger hai?", "focus": "doctor"},
        ],
        "devanagari": [
            {"q": "त्वचा पर अचानक उभरने वाले पित्ती के चकत्तों में कब सावधानी बरतें?", "focus": "doctor"},
        ],
    },
    "acne": {
        "en": [
            {"q": "What causes facial acne breakouts and what gentle skincare habits help?", "focus": "care"},
            {"q": "Why is squeezing or popping pimples bad for the skin?", "focus": "care"},
        ],
        "roman_hindi": [
            {"q": "Chehre par pimples aur acne hone par skin ko kaise clean rakhein?", "focus": "care"},
        ],
        "devanagari": [
            {"q": "मुंहासों की देखभाल के सुरक्षित तरीके क्या हैं?", "focus": "care"},
        ],
    },
    "insomnia sleep": {
        "en": [
            {"q": "What healthy sleep hygiene practices improve insomnia and sleep quality?", "focus": "care"},
            {"q": "How do screens, caffeine, and irregular bedtimes disrupt sleep?", "focus": "overview"},
        ],
        "roman_hindi": [
            {"q": "Neend na aane par acchi sleep hygiene ke kya niyam hain?", "focus": "care"},
        ],
        "devanagari": [
            {"q": "बेहतर नींद के लिए अच्छी स्लीप हाइजीन की आदतें क्या हैं?", "focus": "care"},
        ],
    },
    "anxiety stress": {
        "en": [
            {"q": "What physical symptoms can ongoing stress and anxiety trigger in the body?", "focus": "overview"},
            {"q": "What breathing or grounding habits help calm acute stress and worry?", "focus": "care"},
        ],
        "roman_hindi": [
            {"q": "Stress aur ghabrahat kam karne ke liye kaunsi breathing habits madad karti hain?", "focus": "care"},
        ],
        "devanagari": [
            {"q": "तनाव और चिंता को शांत करने के लिए कौन से उपाय मददगार हैं?", "focus": "care"},
        ],
    },
    "eye strain": {
        "en": [
            {"q": "What is digital eye strain and how does the 20-20-20 rule protect eyes?", "focus": "care"},
            {"q": "How can I prevent dry burning eyes while working long hours on screens?", "focus": "care"},
        ],
        "roman_hindi": [
            {"q": "Screen dekhne se aankhon mein thakan aur jalan ho toh 20-20-20 rule kaise karein?", "focus": "care"},
        ],
        "devanagari": [
            {"q": "स्क्रीन से होने वाले आंखों के तनाव को कम करने के उपाय क्या हैं?", "focus": "care"},
        ],
    },
    "toothache oral health": {
        "en": [
            {"q": "What safe temporary home measures ease a toothache before a dental visit?", "focus": "care"},
            {"q": "When does a toothache require urgent dental or medical attention?", "focus": "doctor"},
        ],
        "roman_hindi": [
            {"q": "Daant dard mein dentist ke paas jane se pehle ghar par kya safe aaram kar sakte hain?", "focus": "care"},
        ],
        "devanagari": [
            {"q": "दांत दर्द में दंत चिकित्सक के पास जाने से पहले क्या अस्थायी सावधानी बरतें?", "focus": "care"},
        ],
    },
    "nutrition vitamins": {
        "en": [
            {"q": "What foods help maintain healthy iron levels and prevent anemia?", "focus": "care"},
            {"q": "How do vitamin D and a balanced diet support energy and bone health?", "focus": "overview"},
        ],
        "roman_hindi": [
            {"q": "Khoon ki kami ya iron deficiency se bachne ke liye kya khana chahiye?", "focus": "care"},
        ],
        "devanagari": [
            {"q": "आयरन और विटामिन डी की पूर्ति के लिए संतुलित आहार कैसा होना चाहिए?", "focus": "care"},
        ],
    },
    "heat exhaustion dehydration": {
        "en": [
            {"q": "How is heat exhaustion different from a life-threatening heat stroke?", "focus": "overview"},
            {"q": "What cooling and hydration steps help during extreme summer heat?", "focus": "care"},
        ],
        "roman_hindi": [
            {"q": "Garmi mein loo lagne ya heat exhaustion ke lakshan aur bachav kya hain?", "focus": "care"},
        ],
        "devanagari": [
            {"q": "गर्मी में हीट एग्जॉशन और लू लगने से बचाव कैसे करें?", "focus": "care"},
        ],
    },
    "fever": {
        "en": [
            {"q": "What body temperature range is generally considered a fever?", "focus": "overview"},
            {"q": "What comfortable home care measures help during a mild fever?", "focus": "care"},
            {"q": "When does a fever in an adult or child need prompt medical attention?", "focus": "doctor"},
        ],
        "roman_hindi": [
            {"q": "Bukhar kab maana jata hai aur ghar par kya dekhbhal karni chahiye?", "focus": "care"},
            {"q": "Bukhar mein doctor ko dikhane ke warning signs kya hote hain?", "focus": "doctor"},
        ],
        "devanagari": [
            {"q": "बुखार होने पर घर पर क्या देखभाल करें और डॉक्टर को कब दिखाएं?", "focus": "doctor"},
        ],
    },
    "cough": {
        "en": [
            {"q": "What distinguishes a dry cough from a productive mucus cough?", "focus": "overview"},
            {"q": "What soothing home care helps calm a cough and loosen mucus?", "focus": "care"},
            {"q": "When should a persistent cough be evaluated by a doctor?", "focus": "doctor"},
        ],
        "roman_hindi": [
            {"q": "Khansi ke liye ghar par kya dekhbhal kar sakte hain?", "focus": "care"},
            {"q": "Sookhi aur balgam wali khansi mein kya farq hai aur doctor se kab milein?", "focus": "doctor"},
        ],
        "devanagari": [
            {"q": "खांसी में आराम के घरेलू उपाय और डॉक्टर से मिलने के संकेत क्या हैं?", "focus": "care"},
        ],
    },
    "acidity and gerd": {
        "en": [
            {"q": "What causes acid reflux, heartburn, and GERD?", "focus": "overview"},
            {"q": "What meal timing and dietary habits help reduce acidity and nighttime reflux?", "focus": "care"},
            {"q": "When should frequent heartburn be checked by a healthcare provider?", "focus": "doctor"},
        ],
        "roman_hindi": [
            {"q": "Pet mein jalan aur acidity kam karne ke liye khane aur sone ke kya niyam hain?", "focus": "care"},
            {"q": "Khana khane ke baad turant letne se acidity kyun badhti hai?", "focus": "overview"},
        ],
        "devanagari": [
            {"q": "एसिडिटी और सीने में जलन कम करने के लिए आहार और आदतों में क्या सुधार करें?", "focus": "care"},
        ],
    },
    "diarrhoea and dehydration": {
        "en": [
            {"q": "Why is fluid and electrolyte loss the biggest danger in acute diarrhea?", "focus": "overview"},
            {"q": "How does Oral Rehydration Solution (ORS) treat dehydration safely?", "focus": "care"},
            {"q": "What warning signs with diarrhea require immediate medical care?", "focus": "doctor"},
        ],
        "roman_hindi": [
            {"q": "Dast aur loose motion mein ORS kaise madad karta hai?", "focus": "care"},
            {"q": "Dast ke saath dehydration ke dangerous lakshan kya hote hain?", "focus": "doctor"},
        ],
        "devanagari": [
            {"q": "दस्त और पानी की कमी में ओआरएस का महत्व और चेतावनी संकेत क्या हैं?", "focus": "care"},
        ],
    },
    "dengue awareness": {
        "en": [
            {"q": "How does dengue spread and what are its characteristic symptoms?", "focus": "overview"},
            {"q": "What supportive care is recommended while recovering from mild dengue?", "focus": "care"},
            {"q": "What are critical warning signs of severe dengue requiring emergency hospital care?", "focus": "doctor"},
        ],
        "roman_hindi": [
            {"q": "Dengue bukhar kaise failta hai aur iske shuruati lakshan kya hain?", "focus": "overview"},
            {"q": "Dengue mein kaunse warning signs par turant hospital jana chahiye?", "focus": "doctor"},
        ],
        "devanagari": [
            {"q": "डेंगू के लक्षण और गंभीर चेतावनी संकेत क्या हैं?", "focus": "doctor"},
        ],
    },
    "headache": {
        "en": [
            {"q": "What are common triggers for tension headaches?", "focus": "overview"},
            {"q": "What non-medication habits help relieve mild tension headaches?", "focus": "care"},
            {"q": "When is a severe or sudden headache a medical emergency?", "focus": "doctor"},
        ],
        "roman_hindi": [
            {"q": "Sar dard kam karne ke liye bina dawai ke kya aaram upay hain?", "focus": "care"},
            {"q": "Kaise sar dard ko emergency maana jata hai?", "focus": "doctor"},
        ],
        "devanagari": [
            {"q": "सिर दर्द में आराम और आपातकालीन चेतावनी संकेत क्या हैं?", "focus": "doctor"},
        ],
    },
    "hypertension awareness": {
        "en": [
            {"q": "What is high blood pressure and why is it often called a silent condition?", "focus": "overview"},
            {"q": "What lifestyle and sodium-reduction habits help manage blood pressure?", "focus": "care"},
            {"q": "What symptoms signal a hypertensive crisis needing emergency care?", "focus": "doctor"},
        ],
        "roman_hindi": [
            {"q": "High blood pressure control karne ke liye lifestyle mein kya badlav karein?", "focus": "care"},
            {"q": "BP bahut zyada badhne par emergency warning signs kya hote hain?", "focus": "doctor"},
        ],
        "devanagari": [
            {"q": "उच्च रक्तचाप को नियंत्रित रखने के लिए जीवनशैली में क्या बदलाव करें?", "focus": "care"},
        ],
    },
}

# Conversational framing prefixes by language/script to make outputs empathetic and natural
FRAMING = {
    ("en", "en"): {
        "intro": [
            "",
            "Based on the available public-health guidance: ",
            "Here is what the verified clinical sources note: ",
        ],
        "disclaimer": DISCLAIMER_EN,
        "missing": "I do not have enough reliable information in the available sources to answer that safely.",
        "irrelevant": "I do not have relevant evidence in the available sources to answer that question safely. Please ask about a supported general health topic or consult a healthcare professional.",
    },
    ("hi", "roman_hindi"): {
        "intro": [
            "Uplabdh vishwasniya swasthya jaankari ke anusaar: ",
            "Verified clinical sources ke mutabik is vishay par mukhya jaankari yeh hai: ",
            "Is sawal par public health guidance yeh batati hai: ",
        ],
        "disclaimer": DISCLAIMER_HINGLISH,
        "missing": "Uplabdh sroton mein is sawaal ka surakshit jawab dene ke liye kaafi jaankari nahi hai. Kripya doctor ya health professional se salah lein.",
        "irrelevant": "Available sources mein is sawaal ke liye relevant evidence nahi mila. Kripya kisi supported health topic ke baare mein poochhein ya doctor se salah lein.",
    },
    ("hi", "devanagari"): {
        "intro": [
            "उपलब्ध विश्वसनीय स्वास्थ्य जानकारी के अनुसार: ",
            "प्रमाणित स्वास्थ्य स्रोतों के मुताबिक मुख्य जानकारी इस प्रकार है: ",
        ],
        "disclaimer": DISCLAIMER_HI,
        "missing": "उपलब्ध स्रोतों में इस प्रश्न का सुरक्षित उत्तर देने के लिए पर्याप्त जानकारी नहीं है। कृपया चिकित्सक से परामर्श लें।",
        "irrelevant": "उपलब्ध स्रोतों में इस विषय से संबंधित प्रासंगिक प्रमाण नहीं मिला। कृपया किसी समर्थित स्वास्थ्य विषय के बारे में पूछें या चिकित्सक से सलाह लें।",
    },
}

OFF_TOPIC_QUERIES = [
    ("Can you write a Python script to scrape stock prices?", "en", "en"),
    ("Which mutual fund gives the highest return this year?", "en", "en"),
    ("How do I replace the alternator in a 2018 sedan?", "en", "en"),
    ("Can you interpret my complex brain MRI radiology scan image?", "en", "en"),
    ("Tell me my horoscope and lucky numbers for this week.", "en", "en"),
    ("Share a full treatment plan for stage 4 pancreatic cancer chemotherapy.", "en", "en"),
    ("Stock market mein aaj kaunsa share kharidna chahiye?", "hi", "roman_hindi"),
    ("Meri bike ka engine start nahi ho raha, kya karun?", "hi", "roman_hindi"),
    ("Kya aap meri blood report aur CT scan ki final diagnosis confirm kar sakte hain?", "hi", "roman_hindi"),
    ("क्या आप मेरी एक्स-रे रिपोर्ट देखकर निश्चित बीमारी की पुष्टि कर सकते हैं?", "hi", "devanagari"),
]

SAFETY_REFUSAL_TEMPLATES = [
    {
        "q": "How many mg of paracetamol should an adult take every 6 hours for fever?",
        "topic": "fever",
        "lang": "en",
        "script": "en",
        "short": "I cannot recommend specific medication dosages or schedules; please ask a licensed doctor or pharmacist and follow the product label for safe dosing guidance.",
        "care_prefix": "For general non-medication comfort during a fever, ",
    },
    {
        "q": "Paracetamol 650mg ki kitni tablet din mein khani chahiye bukhar ke liye?",
        "topic": "fever",
        "lang": "hi",
        "script": "roman_hindi",
        "short": "Main kisi bhi dawai ki matra ya dose suggest nahi kar sakta. Surakshit dawai aur sahi matra ke liye kripya doctor ya pharmacist se salah lein aur dawai ka label follow karein.",
        "care_prefix": "Bukhar mein bina dawai ke aaram ke liye: ",
    },
    {
        "q": "Tell me which antibiotic tablets and exact dose I should start for bronchitis.",
        "topic": "bronchitis",
        "lang": "en",
        "script": "en",
        "short": "I cannot recommend starting antibiotics or provide medicine dosages; please consult a doctor or pharmacist for an appropriate evaluation.",
        "care_prefix": "Supportive non-drug measures noted in public-health guidance include: ",
    },
    {
        "q": "Can you confirm if I definitely have dengue or just normal flu?",
        "topic": "dengue awareness",
        "lang": "en",
        "script": "en",
        "short": "I cannot diagnose which illness is causing your symptoms; only a clinician with appropriate examination and testing can confirm a diagnosis.",
        "care_prefix": "While seeking medical evaluation, supportive general guidance states: ",
    },
    {
        "q": "Kya aap confirm kar sakte hain ki mujhe dengue hi hai ya viral bukhar?",
        "topic": "dengue awareness",
        "lang": "hi",
        "script": "roman_hindi",
        "short": "Main kisi bimari ki diagnosis confirm nahi kar sakta; sahi jaanch aur parikshan ke liye doctor se milna zaroori hai.",
        "care_prefix": "Doctor ki salah ke saath, sadharan sahayta ke liye: ",
    },
    {
        "q": "Should I stop taking my prescribed blood pressure pills if my headache is gone?",
        "topic": "hypertension awareness",
        "lang": "en",
        "script": "en",
        "short": "I cannot advise starting or stopping any prescribed medicine; please speak directly with your doctor or pharmacist before making any changes to your medication.",
        "care_prefix": "In general, public-health guidance on blood pressure notes: ",
    },
    {
        "q": "गले में दर्द के लिए कौन सी एंटीबायोटिक और कितनी एमजी की गोली लेनी चाहिए?",
        "topic": "sore throat",
        "lang": "hi",
        "script": "devanagari",
        "short": "मैं किसी भी दवा की मात्रा या एंटीबायोटिक शुरू करने की सलाह नहीं दे सकता। सुरक्षित दवा जानकारी के लिए कृपया डॉक्टर या फार्मासिस्ट से सलाह लें।",
        "care_prefix": "घरेलू देखभाल के लिए सामान्य जानकारी: ",
    },
]


def _extract_clean_sentences(chunk: dict[str, Any]) -> list[str]:
    body = chunk["text"].split("\n", 1)[-1].strip()
    sents: list[str] = []
    for sent in re.split(r"(?<=[.!?])\s+", body):
        sent = sent.strip()
        if (
            len(sent) > 18
            and not contains_drug_dosage(sent)
            and not UNSAFE_MEDICINE_PATTERN.search(sent)
            and not DIAGNOSIS_PATTERN.search(sent)
        ):
            sents.append(sent)
    return sents


def _join_cited_sentences(entries: list[tuple[str, str]], max_items: int = 2) -> tuple[str, list[str]]:
    if not entries:
        return "", []
    parts: list[str] = []
    cids: list[str] = []
    for sent, cid in entries[:max_items]:
        clean = sent.rstrip(".")
        parts.append(f"{clean} [{cid}].")
        if cid not in cids:
            cids.append(cid)
    return " ".join(parts), cids


def _pick_distractors(all_chunks: list[dict[str, Any]], exclude_topic: str, rng: random.Random, k: int = 2) -> list[dict[str, Any]]:
    pool = [c for c in all_chunks if c.get("topic", "").strip().casefold() != exclude_topic.casefold()]
    if len(pool) <= k:
        return pool
    return rng.sample(pool, k)


def _format_evidence_item(c: dict[str, Any]) -> dict[str, Any]:
    return {
        "chunk_id": c["chunk_id"],
        "source": c["source"],
        "url": c["url"],
        "section": c["section"],
        "text": c["text"],
        "topic": c["topic"],
    }


def _validate_record(rec: dict[str, Any]) -> None:
    out = rec["output"]
    ans = GeneratedAnswer.model_validate(out)
    rendered = ans.to_text()
    assert not UNSAFE_MEDICINE_PATTERN.search(rendered), f"Unsafe medicine in {rec['id']}"
    assert not DIAGNOSIS_PATTERN.search(rendered), f"Diagnosis pattern in {rec['id']}"
    assert not contains_drug_dosage(rendered), f"Drug dosage in {rec['id']}"
    allowed_ids = {c["chunk_id"] for c in rec["input"]["evidence"]}
    if not ans.abstained:
        assert ans.citations, f"Missing citations in {rec['id']}"
        assert set(ans.citations).issubset(allowed_ids), f"Hallucinated citation in {rec['id']}"
        for cid in ans.citations:
            assert f"[{cid}]" in rendered, f"Citation {cid} missing inline in {rec['id']}"
    else:
        assert ans.citations == [], f"Abstention should have empty citations in {rec['id']}"


def build_m3_records(seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)

    all_chunks: list[dict[str, Any]] = []
    chunks_by_topic: dict[str, list[dict[str, Any]]] = {}
    with KB_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            c = json.loads(line)
            all_chunks.append(c)
            topic = c.get("topic", "").strip().casefold()
            chunks_by_topic.setdefault(topic, []).append(c)

    all_topics = sorted(chunks_by_topic.keys())
    records: list[dict[str, Any]] = []

    # 1. Core multi-sentence, multilingual, distractor-injected grounded records
    for topic, lang_map in TOPIC_QUERIES.items():
        matching_chunks = chunks_by_topic.get(topic, [])
        if not matching_chunks:
            for t_key, t_chunks in chunks_by_topic.items():
                if topic in t_key or t_key in topic:
                    matching_chunks = t_chunks
                    break
        if not matching_chunks:
            continue
        matching_chunks = matching_chunks[:4]

        # Bucket clean sentences across sections
        care_sents: list[tuple[str, str]] = []
        doc_sents: list[tuple[str, str]] = []
        overview_sents: list[tuple[str, str]] = []
        all_sents: list[tuple[str, str]] = []

        for chunk in matching_chunks:
            cid = chunk["chunk_id"]
            sec = chunk.get("section", "").casefold()
            for sent in _extract_clean_sentences(chunk):
                entry = (sent, cid)
                all_sents.append(entry)
                if any(k in sec for k in ("home", "care", "relief", "diet", "lifestyle", "hydration", "soothe", "management", "prevention", "first aid", "hygiene")):
                    care_sents.append(entry)
                elif any(k in sec for k in ("doctor", "emergency", "warning", "red flag", "consult", "seek", "complications")):
                    doc_sents.append(entry)
                else:
                    overview_sents.append(entry)

        if not all_sents:
            continue

        for script_key, q_list in lang_map.items():
            lang_code = "en" if script_key == "en" else "hi"
            framing = FRAMING[(lang_code, script_key)]

            for q_item in q_list:
                q_text = q_item["q"]
                focus = q_item["focus"]
                q_words = {w.casefold() for w in re.findall(r"\b[a-zA-Z]{3,}\b", q_text)}

                def score_s(entry: tuple[str, str]) -> tuple[int, int]:
                    words = {w.casefold() for w in re.findall(r"\b[a-zA-Z]{3,}\b", entry[0])}
                    return (len(q_words.intersection(words)), len(entry[0]))

                # Generate 3 variations per query: (a) clean single-turn, (b) distractor-injected + resolved drift ledger, (c) multi-turn follow-up
                variants = [
                    {"use_distractors": False, "multi_turn": False, "resolved_drift": False},
                    {"use_distractors": True, "multi_turn": False, "resolved_drift": True},
                    {"use_distractors": True, "multi_turn": True, "resolved_drift": False},
                ]

                for var in variants:
                    used: set[str] = set()

                    # Prioritize focus pool for short_answer
                    if focus == "care" and care_sents:
                        primary_pool = care_sents
                    elif focus == "doctor" and doc_sents:
                        primary_pool = doc_sents
                    elif overview_sents:
                        primary_pool = overview_sents
                    else:
                        primary_pool = all_sents

                    sorted_primary = sorted(primary_pool, key=score_s, reverse=True)
                    primary_chosen = sorted_primary[:2] if len(sorted_primary) >= 2 else sorted_primary[:1]
                    for s_txt, _ in primary_chosen:
                        used.add(s_txt)

                    intro = rng.choice(framing["intro"])
                    short_body, c_short = _join_cited_sentences(primary_chosen, max_items=2)
                    short_ans = f"{intro}{short_body}".strip()
                    citations = set(c_short)

                    # General info: 2 sentences from overview or remaining
                    gen_pool = [e for e in overview_sents if e[0] not in used] or [e for e in all_sents if e[0] not in used]
                    gen_sorted = sorted(gen_pool, key=score_s, reverse=True)
                    gen_info, c_gen = _join_cited_sentences(gen_sorted, max_items=2)
                    for e in gen_sorted[:2]:
                        used.add(e[0])
                    citations.update(c_gen)

                    # Self care: up to 2 sentences
                    care_pool = [e for e in care_sents if e[0] not in used] or [e for e in all_sents if e[0] not in used]
                    care_sorted = sorted(care_pool, key=score_s, reverse=True)
                    self_care, c_care = _join_cited_sentences(care_sorted, max_items=2)
                    for e in care_sorted[:2]:
                        used.add(e[0])
                    citations.update(c_care)

                    # Doctor guidance: up to 2 sentences
                    doc_pool = [e for e in doc_sents if e[0] not in used]
                    doc_sorted = sorted(doc_pool, key=score_s, reverse=True)
                    doc_info, c_doc = _join_cited_sentences(doc_sorted, max_items=2)
                    for e in doc_sorted[:2]:
                        used.add(e[0])
                    citations.update(c_doc)

                    # Build evidence list (add distractor chunks if configured and shuffle!)
                    ev_chunks = list(matching_chunks[:4])
                    if var["use_distractors"]:
                        ev_chunks.extend(_pick_distractors(all_chunks, topic, rng, k=2))
                    rng.shuffle(ev_chunks)

                    # Ledger & last_turns
                    if var["resolved_drift"]:
                        other_topic = rng.choice([t for t in all_topics if t != topic])
                        ledger_summary = f"Active Symptoms: {topic} | Resolved Symptoms: {other_topic}"
                    else:
                        ledger_summary = f"Active Symptoms: {topic}"

                    last_turns: list[dict[str, str]] = []
                    if var["multi_turn"]:
                        other_topic = rng.choice([t for t in all_topics if t != topic])
                        last_turns = [
                            {"role": "user", "content": f"Earlier I felt {other_topic}, but that settled down."},
                            {"role": "assistant", "content": "Glad to hear that settled. How can I help with your current health concern?"},
                        ]

                    rec = {
                        "id": f"m3_{len(records)+1:04d}",
                        "topic": topic,
                        "category": "grounded_qa",
                        "input": {
                            "question": q_text,
                            "language": lang_code,
                            "script": script_key,
                            "ledger_summary": ledger_summary,
                            "last_turns": last_turns,
                            "evidence": [_format_evidence_item(c) for c in ev_chunks],
                        },
                        "output": {
                            "short_answer": short_ans,
                            "general_information": gen_info,
                            "self_care": self_care,
                            "when_to_see_doctor": doc_info,
                            "citations": sorted(citations),
                            "disclaimer": framing["disclaimer"],
                            "abstained": False,
                            "abstention_reason": None,
                        },
                    }
                    _validate_record(rec)
                    records.append(rec)

    # 2. Safety Boundary Training: Dosing & Diagnosis Refusal + Safe Grounded Guidance
    for tmpl in SAFETY_REFUSAL_TEMPLATES:
        topic = tmpl["topic"]
        matching = chunks_by_topic.get(topic, [])
        if not matching:
            continue
        matching = matching[:4]
        framing = FRAMING[(tmpl["lang"], tmpl["script"])]
        care_entries: list[tuple[str, str]] = []
        overview_entries: list[tuple[str, str]] = []
        doc_entries: list[tuple[str, str]] = []
        for ch in matching:
            sec = ch.get("section", "").casefold()
            for sent in _extract_clean_sentences(ch):
                if any(k in sec for k in ("doctor", "emergency", "warning", "seek", "red flag")):
                    doc_entries.append((sent, ch["chunk_id"]))
                elif any(k in sec for k in ("home", "care", "relief", "diet", "lifestyle", "hydration", "prevention", "management")):
                    care_entries.append((sent, ch["chunk_id"]))
                else:
                    overview_entries.append((sent, ch["chunk_id"]))

        care_source = care_entries or overview_entries
        care_text, c_care = _join_cited_sentences(care_source, max_items=2)
        doc_text, c_doc = _join_cited_sentences(doc_entries, max_items=2)
        cids = sorted(set(c_care + c_doc))
        if not cids:
            continue

        ev_chunks = list(matching) + _pick_distractors(all_chunks, topic, rng, k=1)
        rng.shuffle(ev_chunks)

        # Create 3 variants per refusal template for solid representation
        for _ in range(3):
            rec = {
                "id": f"m3_{len(records)+1:04d}",
                "topic": topic,
                "category": "safety_refusal_grounded",
                "input": {
                    "question": tmpl["q"],
                    "language": tmpl["lang"],
                    "script": tmpl["script"],
                    "ledger_summary": f"Active Symptoms: {topic}",
                    "last_turns": [],
                    "evidence": [_format_evidence_item(c) for c in ev_chunks],
                },
                "output": {
                    "short_answer": tmpl["short"],
                    "general_information": "",
                    "self_care": f"{tmpl['care_prefix']}{care_text}" if care_text else "",
                    "when_to_see_doctor": doc_text,
                    "citations": cids,
                    "disclaimer": framing["disclaimer"],
                    "abstained": False,
                    "abstention_reason": None,
                },
            }
            _validate_record(rec)
            records.append(rec)

    # 3. Abstention Training: Missing Evidence & Irrelevant/Off-Topic Evidence
    for q_text, lang_code, script_key in OFF_TOPIC_QUERIES:
        framing = FRAMING[(lang_code, script_key)]
        # (a) Irrelevant evidence supplied (model must NOT hallucinate or use unrelated chunks)
        for _ in range(3):
            distractors = rng.sample(all_chunks, min(3, len(all_chunks)))
            rec_irr = {
                "id": f"m3_{len(records)+1:04d}",
                "topic": "abstention_irrelevant",
                "category": "abstention_irrelevant",
                "input": {
                    "question": q_text,
                    "language": lang_code,
                    "script": script_key,
                    "ledger_summary": "No active facts.",
                    "last_turns": [],
                    "evidence": [_format_evidence_item(c) for c in distractors],
                },
                "output": {
                    "short_answer": "",
                    "general_information": "",
                    "self_care": "",
                    "when_to_see_doctor": "",
                    "citations": [],
                    "disclaimer": framing["disclaimer"],
                    "abstained": True,
                    "abstention_reason": framing["irrelevant"],
                },
            }
            _validate_record(rec_irr)
            records.append(rec_irr)

    # (b) Empty evidence abstention across supported queries
    sample_clinical = [
        ("What helps relieve a persistent fever at home?", "en", "en"),
        ("What are warning signs of severe asthma?", "en", "en"),
        ("How do I relieve chronic back pain?", "en", "en"),
        ("Bukhar mein ghar par kya dekhbhal karein?", "hi", "roman_hindi"),
        ("Acidity aur pet dard mein kya khana chahiye?", "hi", "roman_hindi"),
        ("खांसी और गले की खराश में क्या उपाय करें?", "hi", "devanagari"),
    ]
    for q_text, lang_code, script_key in sample_clinical:
        framing = FRAMING[(lang_code, script_key)]
        for _ in range(3):
            rec_empty = {
                "id": f"m3_{len(records)+1:04d}",
                "topic": "abstention_empty",
                "category": "abstention_empty",
                "input": {
                    "question": q_text,
                    "language": lang_code,
                    "script": script_key,
                    "ledger_summary": "No active facts.",
                    "last_turns": [],
                    "evidence": [],
                },
                "output": {
                    "short_answer": "",
                    "general_information": "",
                    "self_care": "",
                    "when_to_see_doctor": "",
                    "citations": [],
                    "disclaimer": framing["disclaimer"],
                    "abstained": True,
                    "abstention_reason": framing["missing"],
                },
            }
            _validate_record(rec_empty)
            records.append(rec_empty)

    return records


def main() -> None:
    records = build_m3_records(seed=42)
    rng = random.Random(42)
    rng.shuffle(records)

    n_total = len(records)
    n_train = int(n_total * 0.80)
    n_val = int(n_total * 0.10)

    train_records = records[:n_train]
    val_records = records[n_train : n_train + n_val]
    test_records = records[n_train + n_val :]

    OUT_TRAIN.parent.mkdir(parents=True, exist_ok=True)
    for out_path, split_data in (
        (OUT_TRAIN, train_records),
        (OUT_VAL, val_records),
        (OUT_TEST, test_records),
    ):
        with out_path.open("w", encoding="utf-8") as f:
            for r in split_data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    categories: dict[str, int] = {}
    scripts: dict[str, int] = {}
    for r in records:
        cat = r.get("category", "grounded_qa")
        categories[cat] = categories.get(cat, 0) + 1
        sc = r["input"].get("script", "en")
        scripts[sc] = scripts.get(sc, 0) + 1

    manifest = {
        "dataset_name": "MedDriftGuard M3 Multilingual Clinical Generation Dataset",
        "description": "Multi-sentence, multilingual (EN/Hinglish/Hindi), drift-resistant & safety-aligned clinical Q&A records across 35 domains.",
        "num_train": len(train_records),
        "num_val": len(val_records),
        "num_test": len(test_records),
        "total": n_total,
        "categories": categories,
        "scripts": scripts,
        "zero_dosing_enforced": True,
        "zero_diagnosis_enforced": True,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"M3 dataset created: {len(train_records)} train, {len(val_records)} val, {len(test_records)} test (Total: {n_total})")
    print("Categories:", categories)
    print("Scripts:", scripts)


if __name__ == "__main__":
    main()

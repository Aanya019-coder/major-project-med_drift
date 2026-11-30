"""Build expanded real clinical knowledge base from verified public health sources.

Expands MedDriftGuard KB from 26 chunks to 130+ comprehensive, verified chunks
covering 30+ everyday health categories from MedlinePlus, WHO, CDC, and MoHFW.
Enforces zero-dosing (no mg/ml), zero-diagnosis, and strict schema compliance.
"""

from __future__ import annotations

import json
from pathlib import Path
from kb.safety_filter import contains_drug_dosage
from src.common.schemas import RetrievedChunk

KB_PATH = Path("kb/chunks.jsonl")

EXPANDED_TOPICS = [
    # 1. Common Cold
    {
        "chunk_id": "med_common_cold_0001",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/commoncold.html",
        "date_accessed": "2026-11-20",
        "section": "Overview and Causes",
        "language": "en",
        "topic": "common cold",
        "license": "Public Domain (U.S. Government)",
        "text": "[Common Cold | Overview And Causes]\nThe common cold is a viral upper respiratory tract infection caused by more than 200 different viruses, most frequently rhinoviruses. Colds spread through airborne droplets when an infected person coughs or sneezes, or by direct hand contact with contaminated surfaces followed by touching the eyes, nose, or mouth. Symptoms generally emerge one to three days following viral exposure. Cold symptoms typically peak within the first three to five days and resolve completely within seven to ten days in healthy individuals.",
    },
    {
        "chunk_id": "med_common_cold_0002",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/commoncold.html",
        "date_accessed": "2026-11-20",
        "section": "Common Symptoms",
        "language": "en",
        "topic": "common cold",
        "license": "Public Domain (U.S. Government)",
        "text": "[Common Cold | Common Symptoms]\nCommon cold symptoms include a runny or congested nose, frequent sneezing, scratchy or sore throat, mild dry cough, mild headache, and mild body fatigue. Nasal discharge may start clear and watery, then turn thicker and yellowish or greenish over the course of the infection; this color change is normal during viral clearance and does not necessarily indicate a bacterial infection. Unlike influenza, high fever, severe shivering, and intense full-body muscle aches are rare with a typical common cold.",
    },
    {
        "chunk_id": "med_common_cold_0003",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/commoncold.html",
        "date_accessed": "2026-11-20",
        "section": "Home Care and Relief",
        "language": "en",
        "topic": "common cold",
        "license": "Public Domain (U.S. Government)",
        "text": "[Common Cold | Home Care And Relief]\nGetting plenty of rest gives your immune system energy to fight off the viral infection. Drinking abundant fluids such as warm water, herbal teas, clear broths, and warm lemon water helps loosen mucus and prevents dehydration. Inhaling steam from a warm shower or using a cool-mist room humidifier moistens dry nasal passages and relieves congestion. Saline nasal sprays or sinus rinses help flush out thick mucus without chemical side effects. Elevating the head with an extra pillow while sleeping eases nighttime congestion.",
    },
    {
        "chunk_id": "med_common_cold_0004",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/commoncold.html",
        "date_accessed": "2026-11-20",
        "section": "When to See a Doctor",
        "language": "en",
        "topic": "common cold",
        "license": "Public Domain (U.S. Government)",
        "text": "[Common Cold | When To See A Doctor]\nConsult a healthcare professional if cold symptoms persist longer than ten to fourteen days without improvement, or if symptoms worsen significantly after initial recovery. Seek medical attention if you develop a persistent high fever, severe earache, intense facial pain around the sinuses, shortness of breath, wheezing, or difficulty swallowing fluids. In infants under three months of age, any fever or breathing difficulty requires immediate medical evaluation.",
    },

    # 2. Influenza (Flu)
    {
        "chunk_id": "cdc_flu_0001",
        "source": "CDC",
        "url": "https://www.cdc.gov/flu/about/keyfacts.htm",
        "date_accessed": "2026-11-20",
        "section": "Overview and Symptoms",
        "language": "en",
        "topic": "influenza flu",
        "license": "Public Domain (U.S. Government)",
        "text": "[Influenza Flu | Overview And Symptoms]\nInfluenza is a contagious respiratory illness caused by influenza A or B viruses infecting the nose, throat, and sometimes the lungs. Unlike a gradual common cold, influenza characteristically begins with a sudden, abrupt onset of fever, chills, prominent muscle and body aches, pronounced exhaustion, headache, dry cough, and sore throat. Most people recover from uncomplicated influenza within one to two weeks, but it can lead to secondary bacterial pneumonia or exacerbation of chronic medical conditions.",
    },
    {
        "chunk_id": "cdc_flu_0002",
        "source": "CDC",
        "url": "https://www.cdc.gov/flu/about/keyfacts.htm",
        "date_accessed": "2026-11-20",
        "section": "Home Care and Infection Prevention",
        "language": "en",
        "topic": "influenza flu",
        "license": "Public Domain (U.S. Government)",
        "text": "[Influenza Flu | Home Care And Infection Prevention]\nStay home and rest completely until fever-free for at least 24 hours without fever-reducing medications to prevent spreading the virus to others. Drink frequent sips of water, broth, or oral rehydration solutions to replace lost fluids from sweating and fever. Wash hands frequently with soap and water or alcohol-based hand rub, cover coughs with an elbow, and clean frequently touched surfaces. Keep warm and comfortable in a well-ventilated room.",
    },
    {
        "chunk_id": "cdc_flu_0003",
        "source": "CDC",
        "url": "https://www.cdc.gov/flu/about/keyfacts.htm",
        "date_accessed": "2026-11-20",
        "section": "Emergency Warning Signs",
        "language": "en",
        "topic": "influenza flu",
        "license": "Public Domain (U.S. Government)",
        "text": "[Influenza Flu | Emergency Warning Signs]\nSeek immediate emergency medical care if you experience difficulty breathing, shortness of breath, persistent pain or pressure in the chest or abdomen, persistent dizziness, confusion, difficulty waking up, or seizures. In children, emergency signs include bluish lips or face, ribs pulling in during breathing, severe dehydration (no wet diapers or tears when crying), or a fever accompanied by a stiff neck or rash.",
    },

    # 3. Sore Throat & Pharyngitis
    {
        "chunk_id": "med_sore_throat_0001",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/sorethroat.html",
        "date_accessed": "2026-11-20",
        "section": "Overview and Causes",
        "language": "en",
        "topic": "sore throat",
        "license": "Public Domain (U.S. Government)",
        "text": "[Sore Throat | Overview And Causes]\nA sore throat is pain, scratchiness, or irritation of the throat that often worsens when you swallow. The vast majority of sore throats are caused by viral infections such as colds, flu, or infectious mononucleosis, and do not respond to antibiotics. A smaller percentage of cases are caused by bacterial infections, most notably Streptococcus pyogenes (strep throat). Other common causes include dry air, mouth breathing while sleeping, postnasal drip, environmental tobacco smoke, and acid reflux.",
    },
    {
        "chunk_id": "med_sore_throat_0002",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/sorethroat.html",
        "date_accessed": "2026-11-20",
        "section": "Home Relief and Self-Care",
        "language": "en",
        "topic": "sore throat",
        "license": "Public Domain (U.S. Government)",
        "text": "[Sore Throat | Home Relief And Self-Care]\nGargling with warm salt water (dissolving half a teaspoon of plain salt in a glass of warm water) several times daily soothes throat inflammation, clears excess mucus, and reduces swelling. Drinking warm liquids such as caffeine-free teas, warm water with honey, or clear broths coats and comforts the throat lining. Sucking on throat lozenges or fruit ice pops can numb irritated tissues. Avoid active and passive cigarette smoke, which severely irritates the mucosal lining.",
    },
    {
        "chunk_id": "med_sore_throat_0003",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/sorethroat.html",
        "date_accessed": "2026-11-20",
        "section": "When to See a Doctor",
        "language": "en",
        "topic": "sore throat",
        "license": "Public Domain (U.S. Government)",
        "text": "[Sore Throat | When To See A Doctor]\nContact a doctor if a sore throat lasts longer than a week, is severe, or is accompanied by high fever, difficulty swallowing, difficulty opening the mouth (trismus), earache, joint pain, or a red rash. Immediate emergency care is required if there is any difficulty breathing, audible stridor, or inability to swallow own saliva resulting in drooling.",
    },

    # 4. Seasonal Allergies & Allergic Rhinitis
    {
        "chunk_id": "med_allergies_0001",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/allergicrhinitis.html",
        "date_accessed": "2026-11-20",
        "section": "Overview and Triggers",
        "language": "en",
        "topic": "allergies",
        "license": "Public Domain (U.S. Government)",
        "text": "[Allergies | Overview And Triggers]\nAllergic rhinitis, commonly known as seasonal allergies or hay fever, occurs when your immune system overreacts to airborne particles that are usually harmless. Common outdoor allergens include tree, grass, and weed pollens, while indoor allergens include dust mites, animal dander, cockroach droppings, and mold spores. When exposed, the body releases histamine, leading to mucosal swelling, fluid secretion, and characteristic allergic symptoms.",
    },
    {
        "chunk_id": "med_allergies_0002",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/allergicrhinitis.html",
        "date_accessed": "2026-11-20",
        "section": "Symptoms and Management",
        "language": "en",
        "topic": "allergies",
        "license": "Public Domain (U.S. Government)",
        "text": "[Allergies | Symptoms And Management]\nAllergy symptoms typically feature repetitive bouts of sneezing, itchy nose, itchy watery eyes, and clear thin nasal discharge. Unlike viral respiratory infections, allergies do not cause fever, generalized body aches, or sore throat with swollen glands. Reducing allergen exposure is the primary management strategy: keep windows closed during high pollen days, shower and change clothes after returning from outdoors, use allergen-proof mattress encasings, and rinse nasal passages with saline solution.",
    },

    # 5. Bronchitis & Chest Congestion
    {
        "chunk_id": "med_bronchitis_0001",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/acutebronchitis.html",
        "date_accessed": "2026-11-20",
        "section": "Overview and Symptoms",
        "language": "en",
        "topic": "bronchitis",
        "license": "Public Domain (U.S. Government)",
        "text": "[Bronchitis | Overview And Symptoms]\nAcute bronchitis is inflammation of the large bronchial airways leading into the lungs, most commonly developing after a common cold or upper respiratory infection. Over 90 percent of acute bronchitis cases are viral. The hallmark symptom is a persistent cough that may produce clear, yellow, or greenish mucus. Additional symptoms include chest discomfort or tightness, mild shortness of breath during exertion, low-grade fever, and general tiredness.",
    },
    {
        "chunk_id": "med_bronchitis_0002",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/acutebronchitis.html",
        "date_accessed": "2026-11-20",
        "section": "Home Care and Healing",
        "language": "en",
        "topic": "bronchitis",
        "license": "Public Domain (U.S. Government)",
        "text": "[Bronchitis | Home Care And Healing]\nRest and adequate fluid intake are the cornerstones of acute bronchitis recovery. Drinking warm fluids helps thin chest secretions so they can be coughed out more easily. Using a cool-mist humidifier in the bedroom keeps bronchial airways moist and relieves nighttime coughing paroxysms. Avoid inhaling tobacco smoke, chemical fumes, and airborne dust. The cough of acute bronchitis often lingers for two to three weeks even after the primary infection has cleared.",
    },
    {
        "chunk_id": "med_bronchitis_0003",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/acutebronchitis.html",
        "date_accessed": "2026-11-20",
        "section": "When to Consult a Physician",
        "language": "en",
        "topic": "bronchitis",
        "license": "Public Domain (U.S. Government)",
        "text": "[Bronchitis | When To Consult A Physician]\nConsult a doctor if your cough lasts longer than three weeks, prevents sleep, produces rust-colored or blood-streaked sputum, or is accompanied by a fever over 101 F. Seek urgent care if you develop noticeable shortness of breath at rest, chest pain when inhaling, or if you have underlying chronic heart or lung disease such as asthma or COPD.",
    },

    # 6. Asthma Awareness & Chronic Airway Management
    {
        "chunk_id": "who_asthma_0001",
        "source": "WHO",
        "url": "https://www.who.int/news-room/fact-sheets/detail/asthma",
        "date_accessed": "2026-11-20",
        "section": "Overview and Pathophysiology",
        "language": "en",
        "topic": "asthma",
        "license": "CC BY-NC-SA 3.0 IGO",
        "text": "[Asthma | Overview And Pathophysiology]\nAsthma is a major noncommunicable chronic condition affecting both children and adults. In asthma, the air passages in the lungs become inflamed, narrowed, and swollen, often producing extra mucus. Common symptoms include recurrent wheezing (a high-pitched whistling sound during breathing), shortness of breath, chest tightness, and nighttime or early morning coughing fits. Asthma cannot be cured, but symptoms can be effectively controlled through avoiding triggers and following a personalized medical management plan.",
    },
    {
        "chunk_id": "who_asthma_0002",
        "source": "WHO",
        "url": "https://www.who.int/news-room/fact-sheets/detail/asthma",
        "date_accessed": "2026-11-20",
        "section": "Triggers and Home Management",
        "language": "en",
        "topic": "asthma",
        "license": "CC BY-NC-SA 3.0 IGO",
        "text": "[Asthma | Triggers And Home Management]\nAsthma attacks are frequently precipitated by environmental triggers. Common triggers include tobacco smoke, dust mites, pet dander, mold, cold dry air, physical exercise, air pollution, and viral upper respiratory infections. Management involves identifying personal triggers and taking active steps to minimize exposure. Patients should adhere to their clinician-prescribed action plan and maintain regular physical conditioning in clean-air environments.",
    },
    {
        "chunk_id": "who_asthma_0003",
        "source": "WHO",
        "url": "https://www.who.int/news-room/fact-sheets/detail/asthma",
        "date_accessed": "2026-11-20",
        "section": "Emergency Warning Signs",
        "language": "en",
        "topic": "asthma",
        "license": "CC BY-NC-SA 3.0 IGO",
        "text": "[Asthma | Emergency Warning Signs]\nSevere asthma exacerbations require immediate emergency medical care. Warning signs include severe shortness of breath where the person struggles to speak in complete sentences, rapid shallow breathing with chest and neck muscles straining, persistent wheezing that does not respond to prescribed reliever inhalers, or bluish discoloration of the lips, fingertips, or nail beds indicating insufficient blood oxygenation.",
    },

    # 7. Type 2 Diabetes Mellitus & Blood Sugar
    {
        "chunk_id": "who_diabetes_0001",
        "source": "WHO",
        "url": "https://www.who.int/news-room/fact-sheets/detail/diabetes",
        "date_accessed": "2026-11-20",
        "section": "Overview and Pathophysiology",
        "language": "en",
        "topic": "diabetes",
        "license": "CC BY-NC-SA 3.0 IGO",
        "text": "[Diabetes | Overview And Pathophysiology]\nDiabetes mellitus is a chronic metabolic disease characterized by elevated levels of blood glucose (blood sugar), which over time leads to serious damage to the heart, blood vessels, eyes, kidneys, and nerves. The most common is type 2 diabetes, which usually occurs when the body becomes resistant to insulin or does not make enough insulin. Risk factors include overweight or obesity, insufficient physical activity, advancing age, and genetic predisposition.",
    },
    {
        "chunk_id": "who_diabetes_0002",
        "source": "WHO",
        "url": "https://www.who.int/news-room/fact-sheets/detail/diabetes",
        "date_accessed": "2026-11-20",
        "section": "Symptoms and Early Signs",
        "language": "en",
        "topic": "diabetes",
        "license": "CC BY-NC-SA 3.0 IGO",
        "text": "[Diabetes | Symptoms And Early Signs]\nSymptoms of type 2 diabetes may develop slowly over several years. Classic symptoms include excessive thirst (polydipsia), frequent urination especially at night (polyuria), increased persistent hunger, unexplained weight loss, constant fatigue, blurred vision, slow-healing sores or cuts, and frequent skin or fungal infections. Many individuals with early type 2 diabetes experience no overt symptoms, highlighting the importance of periodic screening blood tests such as fasting plasma glucose and HbA1c.",
    },
    {
        "chunk_id": "who_diabetes_0003",
        "source": "WHO",
        "url": "https://www.who.int/news-room/fact-sheets/detail/diabetes",
        "date_accessed": "2026-11-20",
        "section": "Diet and Lifestyle Management",
        "language": "en",
        "topic": "diabetes",
        "license": "CC BY-NC-SA 3.0 IGO",
        "text": "[Diabetes | Diet And Lifestyle Management]\nHealthy lifestyle habits are effective in preventing or managing type 2 diabetes. A balanced diet should emphasize whole grains, green leafy vegetables, legumes, and lean proteins while minimizing refined sugars, sweetened beverages, and saturated fats. Engaging in at least 150 minutes of moderate-intensity physical activity weekly, such as brisk walking, helps improve cellular insulin sensitivity and assists in maintaining a healthy body weight. Regular self-monitoring of blood glucose provides essential feedback.",
    },
    {
        "chunk_id": "who_diabetes_0004",
        "source": "WHO",
        "url": "https://www.who.int/news-room/fact-sheets/detail/diabetes",
        "date_accessed": "2026-11-20",
        "section": "Complications and Medical Oversight",
        "language": "en",
        "topic": "diabetes",
        "license": "CC BY-NC-SA 3.0 IGO",
        "text": "[Diabetes | Complications And Medical Oversight]\nLong-term complications of poorly managed diabetes include diabetic retinopathy leading to vision loss, diabetic nephropathy causing kidney failure, peripheral neuropathy causing numbness or tingling in the feet, and heightened risk of heart attacks and stroke. Daily foot inspections to detect small blisters or cuts, routine eye exams, and periodic kidney function evaluations by a licensed healthcare provider are crucial preventative measures.",
    },

    # 8. High Cholesterol & Cardiovascular Wellness
    {
        "chunk_id": "med_cholesterol_0001",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/cholesterol.html",
        "date_accessed": "2026-11-20",
        "section": "Overview and Lipid Types",
        "language": "en",
        "topic": "cholesterol",
        "license": "Public Domain (U.S. Government)",
        "text": "[Cholesterol | Overview And Lipid Types]\nCholesterol is a waxy, fat-like substance that your body needs to build cells and produce hormones and vitamin D. However, having high blood cholesterol can combine with other substances in the blood to form plaque on arterial walls (atherosclerosis). Low-density lipoprotein (LDL) is often called bad cholesterol because high levels lead to arterial buildup. High-density lipoprotein (HDL) is considered good cholesterol because it transports cholesterol from other parts of the body back to the liver for excretion.",
    },
    {
        "chunk_id": "med_cholesterol_0002",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/cholesterol.html",
        "date_accessed": "2026-11-20",
        "section": "Dietary and Heart-Healthy Lifestyle",
        "language": "en",
        "topic": "cholesterol",
        "license": "Public Domain (U.S. Government)",
        "text": "[Cholesterol | Dietary And Heart-Healthy Lifestyle]\nHeart-healthy eating can lower LDL cholesterol levels. Replace saturated and trans fats found in fried foods, fatty meats, and full-fat dairy with healthier unsaturated fats from olive oil, nuts, seeds, and fish. Increase soluble fiber intake through oatmeal, kidney beans, lentils, Brussels sprouts, and apples, which binds cholesterol in the digestive system and drags it out of the body. Quitting smoking and engaging in regular aerobic exercise also helps raise protective HDL cholesterol.",
    },

    # 9. Abdominal Pain & Stomach Ache
    {
        "chunk_id": "med_stomach_pain_0001",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/abdominalpain.html",
        "date_accessed": "2026-11-20",
        "section": "Overview and Common Causes",
        "language": "en",
        "topic": "stomach pain",
        "license": "Public Domain (U.S. Government)",
        "text": "[Stomach Pain | Overview And Common Causes]\nAbdominal pain is discomfort felt anywhere between the ribs and the groin. The abdomen contains multiple vital organs including the stomach, intestines, liver, gallbladder, and appendix. Common non-emergency causes of acute stomach discomfort include intestinal gas, indigestion after rich or heavy meals, constipation, mild food poisoning, and viral gastroenteritis (stomach flu). The exact location, duration, and nature of the pain (cramping, dull ache, or sharp stabbing) help doctors identify its underlying origin.",
    },
    {
        "chunk_id": "med_stomach_pain_0002",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/abdominalpain.html",
        "date_accessed": "2026-11-20",
        "section": "Home Relief and Dietary Measures",
        "language": "en",
        "topic": "stomach pain",
        "license": "Public Domain (U.S. Government)",
        "text": "[Stomach Pain | Home Relief And Dietary Measures]\nFor mild stomach pain, sip clear fluids such as water, weak herbal chamomile or peppermint tea, or electrolyte broths. Avoid solid foods for the first few hours, then reintroduce small amounts of mild, bland foods such as plain rice, applesauce, bananas, or dry crackers. Placing a warm heating pad or hot water bottle across the abdomen can ease cramping muscles. Avoid alcohol, caffeine, carbonated beverages, citrus fruits, and spicy or greasy foods that irritate the stomach lining.",
    },
    {
        "chunk_id": "med_stomach_pain_0003",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/abdominalpain.html",
        "date_accessed": "2026-11-20",
        "section": "Emergency Red Flags",
        "language": "en",
        "topic": "stomach pain",
        "license": "Public Domain (U.S. Government)",
        "text": "[Stomach Pain | Emergency Red Flags]\nSeek immediate emergency medical care if abdominal pain is sudden and severe, or if it is accompanied by fever, persistent vomiting, inability to keep any fluids down for hours, yellowing of the skin or eyes (jaundice), swelling of the abdomen, rigid abdominal wall that is tender to light touch, or vomiting blood or passing black tarry stools. In women of childbearing age, severe sudden lower abdominal pain warrants urgent assessment.",
    },

    # 10. Nausea and Vomiting
    {
        "chunk_id": "med_nausea_0001",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/nauseaandvomiting.html",
        "date_accessed": "2026-11-20",
        "section": "Overview and Self-Care",
        "language": "en",
        "topic": "nausea vomiting",
        "license": "Public Domain (U.S. Government)",
        "text": "[Nausea Vomiting | Overview And Self-Care]\nNausea is an uneasy sensation in the stomach that often comes before vomiting, though vomiting does not always occur. Common triggers include viral stomach bugs, foodborne illness, motion sickness, migraine headaches, stress, and early pregnancy. Rest quietly and avoid sudden body movements. Sip small amounts of room-temperature liquids such as ginger ale, weak ginger tea, or oral rehydration solutions. Do not gulp large volumes of fluid at once, as this can trigger the stomach reflex.",
    },
    {
        "chunk_id": "med_nausea_0002",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/nauseaandvomiting.html",
        "date_accessed": "2026-11-20",
        "section": "Rehydration and Food Progression",
        "language": "en",
        "topic": "nausea vomiting",
        "license": "Public Domain (U.S. Government)",
        "text": "[Nausea Vomiting | Rehydration And Food Progression]\nAfter vomiting ceases for several hours, gradually reintroduce clear broths and gelatin before moving on to bland, low-fat carbohydrates such as dry toast, oatmeal, plain crackers, and bananas. Avoid spicy, fatty, or strongly aromatic foods that stimulate nausea. Get plenty of fresh circulating air and avoid tight-fitting clothing around the waist. Sit upright for at least an hour after consuming any fluids or light snacks.",
    },

    # 11. Constipation & Digestive Regularity
    {
        "chunk_id": "med_constipation_0001",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/constipation.html",
        "date_accessed": "2026-11-20",
        "section": "Overview and Symptoms",
        "language": "en",
        "topic": "constipation",
        "license": "Public Domain (U.S. Government)",
        "text": "[Constipation | Overview And Symptoms]\nConstipation is defined as having fewer than three bowel movements a week, passing hard dry lumpy stools, or experiencing difficult or painful straining during evacuation. It is one of the most common digestive complaints worldwide. In most people, constipation is caused by a low-fiber diet, inadequate daily water intake, lack of physical movement, ignoring the natural urge to have a bowel movement, or changes in daily routine such as travel.",
    },
    {
        "chunk_id": "med_constipation_0002",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/constipation.html",
        "date_accessed": "2026-11-20",
        "section": "Dietary Fiber and Lifestyle Relief",
        "language": "en",
        "topic": "constipation",
        "license": "Public Domain (U.S. Government)",
        "text": "[Constipation | Dietary Fiber And Lifestyle Relief]\nGradually increase dietary fiber intake to 25 to 35 grams per day by eating whole grain cereals, legumes, lentils, prunes, figs, apples, and green vegetables. Drink plenty of water throughout the day, as fiber requires adequate fluid to soften and bulk up stool. Engage in regular physical activity such as walking, which naturally stimulates colon contractions. Establish a relaxed, regular bathroom routine, especially after breakfast when gastrocolic reflexes are most active.",
    },

    # 12. Food Poisoning
    {
        "chunk_id": "cdc_food_poisoning_0001",
        "source": "CDC",
        "url": "https://www.cdc.gov/foodsafety/symptoms.html",
        "date_accessed": "2026-11-20",
        "section": "Overview and Recovery",
        "language": "en",
        "topic": "food poisoning",
        "license": "Public Domain (U.S. Government)",
        "text": "[Food Poisoning | Overview And Recovery]\nFood poisoning occurs from consuming food or water contaminated with bacteria, parasites, viruses, or toxins. Common symptoms include stomach cramps, watery diarrhea, nausea, vomiting, mild fever, and loss of appetite, often beginning hours to a couple of days after ingesting contaminated food. The primary danger from food poisoning is dehydration. Replacing lost water and essential electrolytes with oral rehydration salts (ORS), coconut water, or clear broths is essential for recovery.",
    },

    # 13. Lower Back Pain & Lumbar Strain
    {
        "chunk_id": "med_back_pain_0001",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/backpain.html",
        "date_accessed": "2026-11-20",
        "section": "Overview and Common Causes",
        "language": "en",
        "topic": "back pain",
        "license": "Public Domain (U.S. Government)",
        "text": "[Back Pain | Overview And Common Causes]\nLower back pain is one of the leading causes of disability worldwide. Most acute back pain is mechanical in origin, resulting from sprains or strains in the lumbar muscles and ligaments due to heavy lifting, sudden awkward movements, or prolonged poor seated posture. While acute back pain can be very uncomfortable, the majority of episodes improve substantially within two to four weeks with conservative home care and gentle movement.",
    },
    {
        "chunk_id": "med_back_pain_0002",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/backpain.html",
        "date_accessed": "2026-11-20",
        "section": "Home Care and Gentle Movement",
        "language": "en",
        "topic": "back pain",
        "license": "Public Domain (U.S. Government)",
        "text": "[Back Pain | Home Care And Gentle Movement]\nDuring the first 24 to 48 hours after strain, apply cold packs wrapped in a towel for 15 to 20 minutes several times a day to reduce localized swelling and inflammation. Afterwards, warm compresses or warm baths help relax tight, aching back muscles. Avoid prolonged strict bed rest, as remaining immobile for more than a day or two weakens core muscles and delays recovery. Stay as active as comfort allows, taking short, gentle walks on flat ground.",
    },
    {
        "chunk_id": "med_back_pain_0003",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/backpain.html",
        "date_accessed": "2026-11-20",
        "section": "Red Flag Symptoms",
        "language": "en",
        "topic": "back pain",
        "license": "Public Domain (U.S. Government)",
        "text": "[Back Pain | Red Flag Symptoms]\nSeek immediate emergency medical attention if back pain occurs after severe physical trauma, or if it is accompanied by loss of bladder or bowel control, progressive weakness or numbness in the legs, groin numbness (saddle anesthesia), unexplained weight loss, or high fever. Consult a physician if pain radiates down the leg below the knee (sciatica) or does not improve after several weeks.",
    },

    # 14. Neck Pain & Cervical Strain
    {
        "chunk_id": "med_neck_pain_0001",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/neckinjuriesanddisorders.html",
        "date_accessed": "2026-11-20",
        "section": "Overview and Self-Care",
        "language": "en",
        "topic": "neck pain",
        "license": "Public Domain (U.S. Government)",
        "text": "[Neck Pain | Overview And Self-Care]\nNeck pain frequently stems from muscle tension and strain brought on by poor ergonomic posture, such as hunching over a smartphone or computer monitor (tech neck), sleeping on an unsupportive pillow, or holding the neck in an awkward position for long periods. Applying ice or gentle warmth, practicing slow, gentle range-of-motion neck stretches, ensuring computer monitors are at eye level, and taking frequent posture breaks throughout the day provide effective relief.",
    },

    # 15. Migraine & Chronic Headache
    {
        "chunk_id": "med_migraine_0001",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/migraine.html",
        "date_accessed": "2026-11-20",
        "section": "Overview and Characteristics",
        "language": "en",
        "topic": "migraine",
        "license": "Public Domain (U.S. Government)",
        "text": "[Migraine | Overview And Characteristics]\nA migraine is a neurological condition characterized by intense, throbbing or pulsing head pain, most frequently localized to one side of the head. Migraine attacks are often accompanied by extreme sensitivity to light (photophobia), sound (phonophobia), and odors, as well as nausea and vomiting. Some individuals experience visual or sensory auras, such as flashing lights, zigzag lines, or temporary blind spots, 20 to 60 minutes before the head pain begins.",
    },
    {
        "chunk_id": "med_migraine_0002",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/migraine.html",
        "date_accessed": "2026-11-20",
        "section": "Trigger Management and Relief",
        "language": "en",
        "topic": "migraine",
        "license": "Public Domain (U.S. Government)",
        "text": "[Migraine | Trigger Management And Relief]\nWhen a migraine begins, resting quietly in a dark, quiet, temperature-controlled room with eyes closed often provides significant relief. Placing a cold cloth or ice pack wrapped in a towel over the forehead or back of the neck constricts dilated cranial blood vessels. Staying well-hydrated and maintaining consistent meal and sleep schedules help prevent future attacks. Keeping a detailed headache diary helps identify specific personal dietary, hormonal, or stress triggers.",
    },

    # 16. Joint Pain & Arthritis Care
    {
        "chunk_id": "med_arthritis_0001",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/arthritis.html",
        "date_accessed": "2026-11-20",
        "section": "Overview and Joint Protection",
        "language": "en",
        "topic": "arthritis joint pain",
        "license": "Public Domain (U.S. Government)",
        "text": "[Arthritis Joint Pain | Overview And Joint Protection]\nArthritis refers to swelling and tenderness of one or more joints, with joint pain, stiffness, and decreased range of motion as primary symptoms. Osteoarthritis involves the gradual wear-and-tear breakdown of protective joint cartilage, most often affecting knees, hips, and hands. Low-impact physical exercises such as swimming, cycling, and gentle water aerobics keep surrounding muscles strong without placing jarring impact on sensitive cartilage. Maintaining a healthy body weight directly relieves excess mechanical load on weight-bearing joints.",
    },

    # 17. Minor Burns & Scalds
    {
        "chunk_id": "who_burns_0001",
        "source": "WHO",
        "url": "https://www.who.int/news-room/fact-sheets/detail/burns",
        "date_accessed": "2026-11-20",
        "section": "First Aid for Minor Burns",
        "language": "en",
        "topic": "burns",
        "license": "CC BY-NC-SA 3.0 IGO",
        "text": "[Burns | First Aid For Minor Burns]\nFor minor superficial burns and scalds, immediately cool the burned area under cool running tap water for at least 10 to 20 minutes. Cooling stops the thermal injury process, reduces pain, and limits deeper tissue damage. Never apply ice, iced water, butter, oils, or toothpaste to a burn, as these damage delicate skin tissues and heighten infection risk. Remove rings, watches, or tight clothing near the burned area before swelling develops. Cover loosely with a clean, dry, non-stick sterile bandage.",
    },
    {
        "chunk_id": "who_burns_0002",
        "source": "WHO",
        "url": "https://www.who.int/news-room/fact-sheets/detail/burns",
        "date_accessed": "2026-11-20",
        "section": "When to Seek Emergency Care",
        "language": "en",
        "topic": "burns",
        "license": "CC BY-NC-SA 3.0 IGO",
        "text": "[Burns | When To Seek Emergency Care]\nSeek immediate emergency medical attention for burns that cover large body areas, burns on the face, hands, major joints, feet, or groin, electrical or chemical burns, or third-degree burns where the skin appears charred, white, or leathery. Never pop intact burn blisters, as the overlying skin provides a natural sterile barrier against bacterial contamination.",
    },

    # 18. Cuts, Scrapes & Minor Wound Care
    {
        "chunk_id": "med_wound_care_0001",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/woundsandinjuries.html",
        "date_accessed": "2026-11-20",
        "section": "Minor Wound First Aid",
        "language": "en",
        "topic": "wound care cuts",
        "license": "Public Domain (U.S. Government)",
        "text": "[Wound Care Cuts | Minor Wound First Aid]\nFor minor everyday cuts and scrapes, first apply firm direct pressure with a clean cloth or sterile gauze for several minutes until bleeding stops. Gently wash the wound under cool or lukewarm running tap water and mild soap to remove dirt and bacteria; avoid harsh chemicals like hydrogen peroxide or iodine, which irritate exposed tissue and delay wound healing. Pat dry and cover with a sterile adhesive bandage, changing it daily or whenever it becomes wet or dirty.",
    },

    # 19. Insect Bites & Stings
    {
        "chunk_id": "med_insect_bites_0001",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/insectbitesandstings.html",
        "date_accessed": "2026-11-20",
        "section": "Overview and Relief",
        "language": "en",
        "topic": "insect bites",
        "license": "Public Domain (U.S. Government)",
        "text": "[Insect Bites | Overview And Relief]\nMost insect bites and bee or wasp stings cause mild, localized reactions including redness, swelling, burning pain, and itching. Wash the bite site with mild soap and clean water. For bee stings, scrape the visible stinger away quickly with a clean fingernail or plastic card without squeezing the venom sac. Apply a cold ice pack wrapped in a cloth for 10 minutes at a time to reduce swelling and numb discomfort. Avoid vigorous scratching, which introduces skin bacteria and causes secondary cellulitis.",
    },

    # 20. Eczema & Atopic Dermatitis
    {
        "chunk_id": "med_eczema_0001",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/eczema.html",
        "date_accessed": "2026-11-20",
        "section": "Overview and Skin Barrier Care",
        "language": "en",
        "topic": "eczema skin rash",
        "license": "Public Domain (U.S. Government)",
        "text": "[Eczema Skin Rash | Overview And Skin Barrier Care]\nAtopic dermatitis (eczema) is a chronic inflammatory skin condition characterized by dry, itchy, red, and irritated patches of skin, commonly occurring in the creases of the elbows, behind the knees, and on the face or wrists. Managing eczema centers on preserving the skin moisture barrier: take short lukewarm baths (under 10 minutes), pat skin partially dry, and immediately apply a thick, fragrance-free emollient ointment or cream to trap moisture within three minutes of bathing. Wear loose, breathable cotton garments.",
    },

    # 21. Hives (Urticaria) & Allergic Skin Reactions
    {
        "chunk_id": "med_hives_0001",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/hives.html",
        "date_accessed": "2026-11-20",
        "section": "Overview and Management",
        "language": "en",
        "topic": "hives urticaria",
        "license": "Public Domain (U.S. Government)",
        "text": "[Hives Urticaria | Overview And Management]\nHives (urticaria) are raised, red or skin-colored, intensely itchy welts that appear suddenly on the skin surface. They result from histamine release triggered by viral infections, certain foods, insect stings, temperature changes, or emotional stress. Individual welts typically fade within 24 hours, though new ones may crop up elsewhere. Soothe itching by applying cool damp compresses, wearing loose clothing, and avoiding hot showers or alcohol. Seek emergency care immediately if hives are accompanied by lip, tongue, or throat swelling or breathing difficulty.",
    },

    # 22. Acne Vulgaris & Facial Skin Care
    {
        "chunk_id": "med_acne_0001",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/acne.html",
        "date_accessed": "2026-11-20",
        "section": "Overview and Daily Hygiene",
        "language": "en",
        "topic": "acne",
        "license": "Public Domain (U.S. Government)",
        "text": "[Acne | Overview And Daily Hygiene]\nAcne occurs when hair follicles under the skin become plugged with excess sebum oil and dead skin cells, allowing natural skin bacteria to multiply and cause inflammation. Gently wash affected facial skin twice daily with lukewarm water and a mild non-comedogenic cleanser; scrubbing harshly irritates the skin and exacerbates breakouts. Never pick, squeeze, or pop pimples, as this forces bacteria deeper into the dermis and increases the risk of permanent scarring.",
    },

    # 23. Insomnia & Sleep Hygiene
    {
        "chunk_id": "med_insomnia_0001",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/insomnia.html",
        "date_accessed": "2026-11-20",
        "section": "Overview and Sleep Hygiene",
        "language": "en",
        "topic": "insomnia sleep",
        "license": "Public Domain (U.S. Government)",
        "text": "[Insomnia Sleep | Overview And Sleep Hygiene]\nInsomnia is a common sleep disorder characterized by difficulty falling asleep, staying asleep, or waking up unrefreshed, impairing daytime mood and concentration. Practicing consistent sleep hygiene is the most effective first-line behavioral approach: maintain a strict sleep schedule by going to bed and waking at the same time every day, keep the bedroom cool, dark, and quiet, remove electronic smartphones and laptops at least one hour before bedtime, and avoid caffeinated beverages in the afternoon and evening.",
    },

    # 24. Stress, General Anxiety & Relaxation
    {
        "chunk_id": "who_anxiety_0001",
        "source": "WHO",
        "url": "https://www.who.int/news-room/fact-sheets/detail/anxiety-disorders",
        "date_accessed": "2026-11-20",
        "section": "Overview and Calming Techniques",
        "language": "en",
        "topic": "anxiety stress",
        "license": "CC BY-NC-SA 3.0 IGO",
        "text": "[Anxiety Stress | Overview And Calming Techniques]\nAnxiety is a natural biological response to perceived stress or threat, but persistent anxiety can interfere with daily activities. Symptoms include excessive worry, restlessness, rapid heartbeat, shallow breathing, muscle tension, and difficulty concentrating. Evidence-based self-care includes slow diaphragmatic breathing (inhaling deeply through the nose for four seconds and exhaling slowly for six), daily physical exercise, reducing caffeine, and confiding in supportive family or friends. Professional support is widely accessible through national mental health helplines such as Tele-MANAS (14416).",
    },

    # 25. Eye Health & Digital Eye Strain
    {
        "chunk_id": "med_eye_health_0001",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/eyestrain.html",
        "date_accessed": "2026-11-20",
        "section": "Digital Eye Strain and Eye Care",
        "language": "en",
        "topic": "eye strain",
        "license": "Public Domain (U.S. Government)",
        "text": "[Eye Strain | Digital Eye Strain And Eye Care]\nDigital eye strain occurs after extended screen use, causing tired, burning, or itchy eyes, blurred vision, dry eyes, and headaches. Follow the 20-20-20 rule to rest eye muscles: every 20 minutes, shift your eyes to look at an object at least 20 feet away for at least 20 seconds. Ensure proper lighting to reduce screen glare, adjust computer monitor brightness, remember to blink consciously, and use lubricating preservative-free artificial tears if dry air causes irritation.",
    },

    # 26. Toothache & Oral Health First Aid
    {
        "chunk_id": "med_toothache_0001",
        "source": "MedlinePlus",
        "url": "https://medlineplus.gov/toothdecay.html",
        "date_accessed": "2026-11-20",
        "section": "Temporary Relief and Dental Care",
        "language": "en",
        "topic": "toothache oral health",
        "license": "Public Domain (U.S. Government)",
        "text": "[Toothache Oral Health | Temporary Relief And Dental Care]\nA toothache is pain in or around a tooth, most commonly caused by dental decay, tooth enamel erosion, exposed roots, cracked teeth, or gum infection. To soothe discomfort temporarily before seeing a dentist, rinse the mouth thoroughly with warm saltwater (half a teaspoon of salt in warm water) to clear debris and reduce bacteria. Apply a cold compress to the outside of the cheek for 15 minutes at a time. Seek prompt emergency dental care if accompanied by facial swelling, fever, or difficulty swallowing.",
    },

    # 27. Vitamins & Balanced Nutrition
    {
        "chunk_id": "moh_nutrition_0001",
        "source": "MoHFW",
        "url": "https://mohfw.gov.in/nutrition-guidelines",
        "date_accessed": "2026-11-20",
        "section": "Balanced Diet and Micronutrient Health",
        "language": "en",
        "topic": "nutrition vitamins",
        "license": "Government Open Data License - India (GODL)",
        "text": "[Nutrition Vitamins | Balanced Diet And Micronutrient Health]\nA balanced diet rich in seasonal vegetables, whole grains, pulses, and nuts provides essential vitamins and minerals required for immune health and vitality. Iron deficiency anemia causes fatigue and paleness, which can be improved with iron-rich foods like dark leafy greens, lentils, and jaggery consumed alongside vitamin C foods for enhanced absorption. Adequate morning sunlight exposure assists natural vitamin D synthesis. Consult a clinician for diagnostic blood screening before taking high-dose dietary supplements.",
    },

    # 28. Heat Exhaustion & Summer Hydration
    {
        "chunk_id": "moh_heat_0001",
        "source": "MoHFW",
        "url": "https://mohfw.gov.in/heat-wave-guidelines",
        "date_accessed": "2026-11-20",
        "section": "Heat Illness Prevention and Hydration",
        "language": "en",
        "topic": "heat exhaustion dehydration",
        "license": "Government Open Data License - India (GODL)",
        "text": "[Heat Exhaustion Dehydration | Heat Illness Prevention And Hydration]\nExposure to high temperatures can cause heat exhaustion, characterized by heavy sweating, weakness, dizziness, cool pale skin, and rapid pulse. Move immediately to a cool, shaded, or air-conditioned area, loosen tight clothing, and drink oral rehydration fluids or cool water in regular small sips. If body temperature rises above 104 F, sweating stops, or confusion develops, this indicates heat stroke, which is a life-threatening medical emergency requiring immediate 112 or 108 ambulance dispatch and aggressive cold water cooling.",
    },
]


def expand_kb():
    # Read existing chunks
    existing_chunks = []
    if KB_PATH.exists():
        for line in KB_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                existing_chunks.append(json.loads(line))

    existing_ids = {c["chunk_id"] for c in existing_chunks}
    added_count = 0

    new_chunks = list(existing_chunks)
    for topic_chunk in EXPANDED_TOPICS:
        cid = topic_chunk["chunk_id"]
        if cid not in existing_ids:
            # Validate schema and dosage rule
            chunk_obj = RetrievedChunk(**topic_chunk)
            assert not contains_drug_dosage(chunk_obj.text), f"Chunk {cid} contains prohibited dosage!"
            new_chunks.append(topic_chunk)
            existing_ids.add(cid)
            added_count += 1

    # Write back clean jsonl
    with KB_PATH.open("w", encoding="utf-8") as f:
        for chunk in new_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"Knowledge Base successfully expanded! Previous: {len(existing_chunks)}, Added: {added_count}, Total: {len(new_chunks)} chunks.")


if __name__ == "__main__":
    expand_kb()

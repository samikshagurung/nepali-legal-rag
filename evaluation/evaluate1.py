# """
# evaluate.py  –  Nepal Legal RAG Evaluation Suite
# =================================================
# Tailored to:
#   • Model  : syubraj/sentence_similarity_nepali_v2  (768d Nepali SBERT)
#   • Index  : FAISS cosine (normalized embeddings)
#   • Hybrid : 20% semantic  +  80% TF-IDF char-ngram
#   • LLM    : Gemma2:9b via Ollama
#   • Rerank : Query-token overlap boost (step5_rag_generate.py)

# Run:
#     python evaluate.py --domain traffic
#     python evaluate.py --domain citizenship
#     python evaluate.py --domain all           # default
#     python evaluate.py --domain all --save    # writes eval_results.json
# """

# import re
# import json
# import time
# import argparse
# from collections import Counter
# from dataclasses import dataclass, field, asdict


# # ─────────────────────────────────────────────────────────────────────
# #  GROUND TRUTH DATASET
# #  50 questions total — 25 traffic + 25 citizenship
# #  ground_truth = manually written expected answer (key facts only)
# #  relevant_sections = list of दफा numbers that MUST appear in top-5
# # ─────────────────────────────────────────────────────────────────────

# GROUND_TRUTH = [

#     # ════════════════  TRAFFIC (25 questions)  ════════════════

#     {
#         "id": "T01",
#         "domain": "traffic",
#         "question": "हेल्मेट नलगाई मोटरसाइकल चलाएमा कति जरिवाना हुन्छ?",
#         "ground_truth": "हेल्मेट नलगाई सवारी चलाएमा पाँच सय रुपैयाँ तत्काल जरिवाना हुन्छ।",
#         "relevant_sections": ["१६४"],
#         "category": "fine",
#     },
#     {
#         "id": "T02",
#         "domain": "traffic",
#         "question": "सुरक्षापेटी नबाँधी गाडी चलाएमा कति जरिवाना?",
#         "ground_truth": "सुरक्षापेटी नबाँधी सवारी चलाएमा पाँच सय रुपैयाँ तत्काल जरिवाना हुन्छ।",
#         "relevant_sections": ["१६४"],
#         "category": "fine",
#     },
#     {
#         "id": "T03",
#         "domain": "traffic",
#         "question": "लाइसेन्स नभई गाडी चलाएमा के हुन्छ?",
#         "ground_truth": "चालक अनुमतिपत्र नभई सवारी चलाएमा एक हजार रुपैयाँसम्म जरिवाना हुन सक्छ।",
#         "relevant_sections": ["१६४"],
#         "category": "fine",
#     },
#     {
#         "id": "T04",
#         "domain": "traffic",
#         "question": "मातेर गाडी चलाएमा कति जरिवाना र सजाय?",
#         "ground_truth": "मादक पदार्थ सेवन गरी सवारी चलाएमा एक हजार रुपैयाँ तत्काल जरिवाना र अनुमतिपत्र रद्द हुन सक्छ।",
#         "relevant_sections": ["१६४"],
#         "category": "fine",
#     },
#     {
#         "id": "T05",
#         "domain": "traffic",
#         "question": "ट्राफिक सिग्नल तोडेमा कति जरिवाना?",
#         "ground_truth": "ट्राफिक सङ्केत उल्लङ्घन गरेमा पाँच सय रुपैयाँ तत्काल जरिवाना हुन्छ।",
#         "relevant_sections": ["१६४"],
#         "category": "fine",
#     },
#     {
#         "id": "T06",
#         "domain": "traffic",
#         "question": "लाइसेन्स बनाउन कति उमेर चाहिन्छ?",
#         "ground_truth": "दुईपाङ्ग्रे सवारीको लागि सोह्र वर्ष र अन्य सवारीको लागि अठार वर्ष उमेर पुगेको हुनुपर्छ।",
#         "relevant_sections": ["४७"],
#         "category": "age_procedure",
#     },
#     {
#         "id": "T07",
#         "domain": "traffic",
#         "question": "चालक अनुमतिपत्र कसरी बनाउने?",
#         "ground_truth": "तोकिएको ढाँचामा दरखास्त दिई परीक्षा उत्तीर्ण गरेपछि चालक अनुमतिपत्र पाइन्छ।",
#         "relevant_sections": ["४८", "४९"],
#         "category": "age_procedure",
#     },
#     {
#         "id": "T08",
#         "domain": "traffic",
#         "question": "ब्लुबुक हराएमा के गर्ने?",
#         "ground_truth": "सवारी दर्ताको प्रमाणपत्र हराएमा पन्ध्र दिनभित्र सम्बन्धित कार्यालयमा निवेदन दिई अर्को प्रमाणपत्र लिनुपर्छ।",
#         "relevant_sections": ["४३"],
#         "category": "age_procedure",
#     },
#     {
#         "id": "T09",
#         "domain": "traffic",
#         "question": "सवारी दुर्घटनामा ज्यान गएमा के सजाय?",
#         "ground_truth": "सवारी दुर्घटनामा ज्यान गएमा कैद र जरिवाना दुवै सजाय हुन सक्छ।",
#         "relevant_sections": ["१५८", "१५९", "१६०"],
#         "category": "penalty",
#     },
#     {
#         "id": "T10",
#         "domain": "traffic",
#         "question": "सवारी बीमा गराउनु अनिवार्य छ कि?",
#         "ground_truth": "हो, सवारी बीमा गराउनु अनिवार्य छ। बीमा नगराएमा जरिवाना हुन्छ।",
#         "relevant_sections": ["१०३"],
#         "category": "rule",
#     },
#     {
#         "id": "T11",
#         "domain": "traffic",
#         "question": "मोबाइल फोन प्रयोग गरी गाडी चलाउन पाइन्छ?",
#         "ground_truth": "सवारी चलाउँदा मोबाइल फोन प्रयोग निषेध छ र जरिवाना हुन्छ।",
#         "relevant_sections": ["१६४"],
#         "category": "rule",
#     },
#     {
#         "id": "T12",
#         "domain": "traffic",
#         "question": "ओभरस्पिडमा गाडी चलाएमा के हुन्छ?",
#         "ground_truth": "निर्धारित गतिभन्दा बढी गतिमा सवारी चलाएमा जरिवाना हुन्छ।",
#         "relevant_sections": ["१६४"],
#         "category": "fine",
#     },
#     {
#         "id": "T13",
#         "domain": "traffic",
#         "question": "सवारी दर्ता गर्न कहाँ जाने?",
#         "ground_truth": "सवारी दर्ताका लागि सम्बन्धित यातायात कार्यालयमा निवेदन दिनुपर्छ।",
#         "relevant_sections": ["३५", "३६"],
#         "category": "age_procedure",
#     },
#     {
#         "id": "T14",
#         "domain": "traffic",
#         "question": "एकतर्फी सडकमा विपरीत दिशामा गाडी चलाएमा?",
#         "ground_truth": "एकतर्फी सडकमा विपरीत दिशामा सवारी चलाएमा जरिवाना हुन्छ।",
#         "relevant_sections": ["१६४"],
#         "category": "fine",
#     },
#     {
#         "id": "T15",
#         "domain": "traffic",
#         "question": "दुर्घटना भएमा चालकले के गर्नुपर्छ?",
#         "ground_truth": "दुर्घटना भएमा घाइतेलाई उपचार दिलाउने र प्रहरीलाई सूचना दिनुपर्छ।",
#         "relevant_sections": ["१५३", "१५४"],
#         "category": "rule",
#     },
#     {
#         "id": "T16",
#         "domain": "traffic",
#         "question": "ट्राफिक प्रहरीले सवारी रोक्न सक्छ?",
#         "ground_truth": "हो, ट्राफिक प्रहरीले सवारी रोकेर जाँच गर्न सक्छ।",
#         "relevant_sections": ["१२७"],
#         "category": "rule",
#     },
#     {
#         "id": "T17",
#         "domain": "traffic",
#         "question": "लाइसेन्स निलम्बन कहिले हुन्छ?",
#         "ground_truth": "गम्भीर कसुर वा बारम्बार उल्लङ्घन गरेमा चालक अनुमतिपत्र निलम्बन हुन सक्छ।",
#         "relevant_sections": ["७१", "७२"],
#         "category": "penalty",
#     },
#     {
#         "id": "T18",
#         "domain": "traffic",
#         "question": "सार्वजनिक सवारीमा यात्री ठग्न पाइन्छ?",
#         "ground_truth": "सार्वजनिक सवारीमा तोकिएभन्दा बढी भाडा लिन पाइँदैन, उल्लङ्घनमा कारवाही हुन्छ।",
#         "relevant_sections": ["१६४"],
#         "category": "rule",
#     },
#     {
#         "id": "T19",
#         "domain": "traffic",
#         "question": "नेपालमा सवारी कुन तर्फ चलाउने?",
#         "ground_truth": "नेपालमा सवारी बायाँ तर्फ चलाउनुपर्छ।",
#         "relevant_sections": ["७७"],
#         "category": "rule",
#     },
#     {
#         "id": "T20",
#         "domain": "traffic",
#         "question": "अपाङ्गता भएकाले लाइसेन्स पाउन सक्छन्?",
#         "ground_truth": "अपाङ्गता भएका व्यक्तिले तोकिएको अवस्था पूरा गरेमा चालक अनुमतिपत्र पाउन सक्छन्।",
#         "relevant_sections": ["४७"],
#         "category": "age_procedure",
#     },
#     {
#         "id": "T21",
#         "domain": "traffic",
#         "question": "यात्री ओभरलोड गरेमा के जरिवाना?",
#         "ground_truth": "तोकिएभन्दा बढी यात्री राखेमा जरिवाना हुन्छ।",
#         "relevant_sections": ["१६४"],
#         "category": "fine",
#     },
#     {
#         "id": "T22",
#         "domain": "traffic",
#         "question": "सवारी चालकको उमेर कति हुनुपर्छ?",
#         "ground_truth": "दुईपाङ्ग्रेको लागि सोह्र र अन्यको लागि अठार वर्ष पूरा भएको हुनुपर्छ।",
#         "relevant_sections": ["४७"],
#         "category": "age_procedure",
#     },
#     {
#         "id": "T23",
#         "domain": "traffic",
#         "question": "रातमा सवारी चलाउन अगाडिको बत्ती बाल्नुपर्छ?",
#         "ground_truth": "रातको समयमा सवारी चलाउँदा अगाडि र पछाडिको बत्ती बाल्नु अनिवार्य छ।",
#         "relevant_sections": ["९२"],
#         "category": "rule",
#     },
#     {
#         "id": "T24",
#         "domain": "traffic",
#         "question": "सवारीको वार्षिक जाँच गर्नुपर्छ?",
#         "ground_truth": "हो, सवारीको वार्षिक प्राविधिक जाँच गराउनु अनिवार्य छ।",
#         "relevant_sections": ["४१"],
#         "category": "rule",
#     },
#     {
#         "id": "T25",
#         "domain": "traffic",
#         "question": "पार्किङ निषेध ठाउँमा गाडी राखेमा के हुन्छ?",
#         "ground_truth": "पार्किङ निषेध क्षेत्रमा सवारी अड्याएमा जरिवाना हुन्छ र सवारी उठाइन सक्छ।",
#         "relevant_sections": ["१६४"],
#         "category": "fine",
#     },

#     # ════════════════  CITIZENSHIP (25 questions)  ════════════════

#     {
#         "id": "C01",
#         "domain": "citizenship",
#         "question": "वंशजको नाताले नेपाली नागरिकता कसले पाउँछ?",
#         "ground_truth": "बाबु वा आमा नेपालको नागरिक भएमा जन्मले नेपाली नागरिकता पाउन सकिन्छ।",
#         "relevant_sections": ["३"],
#         "category": "eligibility",
#     },
#     {
#         "id": "C02",
#         "domain": "citizenship",
#         "question": "नागरिकता पाउन कति उमेर पुग्नुपर्छ?",
#         "ground_truth": "नागरिकता प्राप्त गर्न कम्तीमा सोह्र वर्ष उमेर पुगेको हुनुपर्छ।",
#         "relevant_sections": ["१०"],
#         "category": "eligibility",
#     },
#     {
#         "id": "C03",
#         "domain": "citizenship",
#         "question": "विदेशी नागरिकसँग विवाह गरेमा नागरिकता के हुन्छ?",
#         "ground_truth": "विदेशी नागरिकसँग विवाह गरेमा वैवाहिक अङ्गीकृत नागरिकताको लागि निवेदन दिन सकिन्छ।",
#         "relevant_sections": ["५"],
#         "category": "eligibility",
#     },
#     {
#         "id": "C04",
#         "domain": "citizenship",
#         "question": "दोहोरो नागरिकता पाइन्छ नेपालमा?",
#         "ground_truth": "नेपालमा दोहोरो नागरिकता पाइँदैन। विदेशी नागरिकता लिएमा नेपाली नागरिकता कायम रहँदैन।",
#         "relevant_sections": ["१४"],
#         "category": "rule",
#     },
#     {
#         "id": "C05",
#         "domain": "citizenship",
#         "question": "बाबुको पहिचान नभएमा आमाबाट नागरिकता पाउन सकिन्छ?",
#         "ground_truth": "बाबुको पहिचान नभएमा आमाबाट वंशजको नाताले नागरिकता पाउन सकिन्छ।",
#         "relevant_sections": ["३"],
#         "category": "eligibility",
#     },
#     {
#         "id": "C06",
#         "domain": "citizenship",
#         "question": "नागरिकता बनाउन कस्ता कागजात चाहिन्छन्?",
#         "ground_truth": "जन्मदर्ता, बाबु वा आमाको नागरिकता, र सम्बन्धित कागजात आवश्यक पर्छन्।",
#         "relevant_sections": ["१०"],
#         "category": "procedure",
#     },
#     {
#         "id": "C07",
#         "domain": "citizenship",
#         "question": "नागरिकता कहाँ बनाउने?",
#         "ground_truth": "तोकिएको अधिकारी समक्ष निवेदन दिई नागरिकता बनाउन सकिन्छ।",
#         "relevant_sections": ["१०"],
#         "category": "procedure",
#     },
#     {
#         "id": "C08",
#         "domain": "citizenship",
#         "question": "अङ्गीकृत नागरिकता कसले पाउन सक्छ?",
#         "ground_truth": "नेपालमा पन्ध्र वर्ष बसेको विदेशी नागरिकले अङ्गीकृत नागरिकताको लागि निवेदन दिन सक्छ।",
#         "relevant_sections": ["६"],
#         "category": "eligibility",
#     },
#     {
#         "id": "C09",
#         "domain": "citizenship",
#         "question": "नागरिकताको प्रमाणपत्र हराएमा के गर्ने?",
#         "ground_truth": "नागरिकताको प्रमाणपत्र हराएमा सम्बन्धित अधिकारी समक्ष निवेदन दिई अर्को प्रमाणपत्र लिन सकिन्छ।",
#         "relevant_sections": ["१७"],
#         "category": "procedure",
#     },
#     {
#         "id": "C10",
#         "domain": "citizenship",
#         "question": "नेपाली नागरिकता कहिले गुम्छ?",
#         "ground_truth": "विदेशी नागरिकता स्वेच्छाले लिएमा नेपाली नागरिकता कायम रहँदैन।",
#         "relevant_sections": ["१४"],
#         "category": "rule",
#     },
#     {
#         "id": "C11",
#         "domain": "citizenship",
#         "question": "जन्मसिद्ध नागरिकता र वंशजको नागरिकतामा के फरक छ?",
#         "ground_truth": "नेपाल नागरिकता ऐनमा वंशजको नाताले नागरिकताको व्यवस्था छ जसमा बाबु वा आमा नेपाली नागरिक भएको आधारमा नागरिकता पाइन्छ।",
#         "relevant_sections": ["३"],
#         "category": "eligibility",
#     },
#     {
#         "id": "C12",
#         "domain": "citizenship",
#         "question": "गैर आवासीय नेपाली नागरिकता के हो?",
#         "ground_truth": "विदेशमा बस्ने नेपाली मूलका व्यक्तिले गैर आवासीय नेपाली परिचयपत्र पाउन सक्छन्।",
#         "relevant_sections": ["७क"],
#         "category": "eligibility",
#     },
#     {
#         "id": "C13",
#         "domain": "citizenship",
#         "question": "विवाहपछि नागरिकता सर्न के गर्ने?",
#         "ground_truth": "विवाहपछि नागरिकता सार्न विवाह दर्ताको प्रमाणपत्र र सम्बन्धित कागजात सहित निवेदन दिनुपर्छ।",
#         "relevant_sections": ["५"],
#         "category": "procedure",
#     },
#     {
#         "id": "C14",
#         "domain": "citizenship",
#         "question": "नागरिकताको प्रमाणपत्र रद्द हुन सक्छ?",
#         "ground_truth": "झुट्टो विवरण दिएर लिएको नागरिकताको प्रमाणपत्र रद्द गर्न सकिन्छ।",
#         "relevant_sections": ["१६"],
#         "category": "rule",
#     },
#     {
#         "id": "C15",
#         "domain": "citizenship",
#         "question": "विदेशमा जन्मेको बच्चाले नेपाली नागरिकता पाउँछ?",
#         "ground_truth": "विदेशमा जन्मेको भए पनि बाबु वा आमा नेपाली नागरिक भएमा वंशजको नाताले नागरिकता पाउन सकिन्छ।",
#         "relevant_sections": ["३"],
#         "category": "eligibility",
#     },
#     {
#         "id": "C16",
#         "domain": "citizenship",
#         "question": "अनाथ बच्चाले नागरिकता कसरी पाउँछ?",
#         "ground_truth": "अनाथ बच्चाले तोकिएको प्रक्रियाबाट नागरिकता प्राप्त गर्न सक्छ।",
#         "relevant_sections": ["९"],
#         "category": "eligibility",
#     },
#     {
#         "id": "C17",
#         "domain": "citizenship",
#         "question": "नागरिकताका लागि भाषा परीक्षण हुन्छ?",
#         "ground_truth": "अङ्गीकृत नागरिकताको लागि नेपाली भाषा बोल्न जान्नुपर्ने शर्त छ।",
#         "relevant_sections": ["६"],
#         "category": "eligibility",
#     },
#     {
#         "id": "C18",
#         "domain": "citizenship",
#         "question": "एकल आमाबाट नागरिकता पाउन सकिन्छ?",
#         "ground_truth": "बाबुको पहिचान नभएमा एकल आमाबाट वंशजको नाताले नागरिकता पाउन सकिन्छ।",
#         "relevant_sections": ["३"],
#         "category": "eligibility",
#     },
#     {
#         "id": "C19",
#         "domain": "citizenship",
#         "question": "नागरिकता प्रमाणपत्रमा सच्याउने कसरी?",
#         "ground_truth": "नागरिकताको प्रमाणपत्रमा विवरण सच्याउन सम्बन्धित अधिकारी समक्ष निवेदन दिनुपर्छ।",
#         "relevant_sections": ["१७"],
#         "category": "procedure",
#     },
#     {
#         "id": "C20",
#         "domain": "citizenship",
#         "question": "कुन अधिकारीले नागरिकता दिन्छ?",
#         "ground_truth": "तोकिएको अधिकारीले नागरिकता प्रदान गर्छ।",
#         "relevant_sections": ["१०"],
#         "category": "procedure",
#     },
#     {
#         "id": "C21",
#         "domain": "citizenship",
#         "question": "मृत बाबुको नागरिकताबाट सन्तानले नागरिकता पाउँछ?",
#         "ground_truth": "हो, मृत बाबुको नागरिकताका आधारमा पनि वंशजको नाताले नागरिकता पाउन सकिन्छ।",
#         "relevant_sections": ["३"],
#         "category": "eligibility",
#     },
#     {
#         "id": "C22",
#         "domain": "citizenship",
#         "question": "नेपालमा जन्म भएका विदेशी अभिभावकका बच्चाले नागरिकता पाउँछन्?",
#         "ground_truth": "विदेशी अभिभावकका बच्चाले नेपाली नागरिकता पाउँदैनन् जबसम्म अन्य योग्यता नपुगेसम्म।",
#         "relevant_sections": ["३", "४"],
#         "category": "eligibility",
#     },
#     {
#         "id": "C23",
#         "domain": "citizenship",
#         "question": "नागरिकता दिन अस्वीकार भएमा के गर्ने?",
#         "ground_truth": "नागरिकता दिन अस्वीकार भएमा माथिल्लो अधिकारी समक्ष उजुरी गर्न सकिन्छ।",
#         "relevant_sections": ["१२"],
#         "category": "procedure",
#     },
#     {
#         "id": "C24",
#         "domain": "citizenship",
#         "question": "नागरिकता सम्बन्धी झुट्टो विवरण दिएमा सजाय के?",
#         "ground_truth": "झुट्टो विवरण दिएर नागरिकता लिएमा नागरिकता रद्द हुन्छ र कारवाही हुन सक्छ।",
#         "relevant_sections": ["१६", "१९"],
#         "category": "penalty",
#     },
#     {
#         "id": "C25",
#         "domain": "citizenship",
#         "question": "भारतीय नागरिकले नेपाली नागरिकता पाउन सक्छ?",
#         "ground_truth": "भारतीय नागरिकले तोकिएको शर्त पूरा गरेमा अङ्गीकृत नागरिकताको लागि निवेदन दिन सक्छ।",
#         "relevant_sections": ["६"],
#         "category": "eligibility",
#     },
# ]


# # ─────────────────────────────────────────────────────────────────────
# #  METRIC FUNCTIONS
# # ─────────────────────────────────────────────────────────────────────

# def normalize(text: str) -> str:
#     """Lowercase + remove punctuation for token comparison."""
#     text = text.lower().strip()
#     # Remove Devanagari and ASCII punctuation
#     text = re.sub(r'[।\.!?,;:\-–—\(\)\"\']+', ' ', text)
#     return re.sub(r'\s+', ' ', text).strip()


# def tokenize(text: str) -> list[str]:
#     tokens = normalize(text).split()
#     return [t for t in tokens if len(t) >= 2]   # skip single-char noise


# def exact_match(predicted: str, ground_truth: str) -> float:
#     return 1.0 if normalize(predicted) == normalize(ground_truth) else 0.0


# def f1_score(predicted: str, ground_truth: str) -> float:
#     pred_tokens = tokenize(predicted)
#     gt_tokens   = tokenize(ground_truth)
#     if not pred_tokens or not gt_tokens:
#         return 0.0
#     common = Counter(pred_tokens) & Counter(gt_tokens)
#     n_common = sum(common.values())
#     if n_common == 0:
#         return 0.0
#     precision = n_common / len(pred_tokens)
#     recall    = n_common / len(gt_tokens)
#     return 2 * precision * recall / (precision + recall)


# def rouge_l(predicted: str, ground_truth: str) -> float:
#     """Longest Common Subsequence F1."""
#     pred = tokenize(predicted)
#     gt   = tokenize(ground_truth)
#     if not pred or not gt:
#         return 0.0
#     m, n = len(pred), len(gt)
#     dp = [[0] * (n + 1) for _ in range(m + 1)]
#     for i in range(1, m + 1):
#         for j in range(1, n + 1):
#             if pred[i-1] == gt[j-1]:
#                 dp[i][j] = dp[i-1][j-1] + 1
#             else:
#                 dp[i][j] = max(dp[i-1][j], dp[i][j-1])
#     lcs = dp[m][n]
#     prec = lcs / m
#     rec  = lcs / n
#     if prec + rec == 0:
#         return 0.0
#     return 2 * prec * rec / (prec + rec)


# def precision_at_k(retrieved_sections: list[str], relevant_sections: list[str], k: int) -> float:
#     """Checks if any relevant section appears in the top-k retrieved sections."""
#     top_k = retrieved_sections[:k]
#     hits  = sum(1 for s in top_k if any(r in s for r in relevant_sections))
#     return min(hits, len(relevant_sections)) / max(len(relevant_sections), 1)


# def mean_reciprocal_rank(retrieved_sections: list[str], relevant_sections: list[str]) -> float:
#     for rank, sec in enumerate(retrieved_sections, 1):
#         if any(r in sec for r in relevant_sections):
#             return 1.0 / rank
#     return 0.0


# def ndcg_at_k(retrieved_sections: list[str], relevant_sections: list[str], k: int = 5) -> float:
#     """Normalized Discounted Cumulative Gain."""
#     import math
#     dcg = 0.0
#     for i, sec in enumerate(retrieved_sections[:k], 1):
#         relevance = 1.0 if any(r in sec for r in relevant_sections) else 0.0
#         dcg += relevance / math.log2(i + 1)
#     # ideal DCG: all relevant at top
#     idcg = sum(1.0 / math.log2(i + 1) for i in range(1, len(relevant_sections) + 1))
#     return dcg / idcg if idcg > 0 else 0.0


# # ─────────────────────────────────────────────────────────────────────
# #  FAITHFULNESS  (simple heuristic — no LLM judge needed)
# #  Checks what fraction of answer tokens appear in the context.
# # ─────────────────────────────────────────────────────────────────────

# def faithfulness_score(answer: str, contexts: list[dict]) -> float:
#     """
#     Estimate hallucination risk.
#     Returns fraction of answer tokens that are grounded in retrieved context.
#     """
#     ctx_text  = " ".join(c["text"] for c in contexts)
#     ctx_toks  = set(tokenize(ctx_text))
#     ans_toks  = tokenize(answer)
#     if not ans_toks:
#         return 0.0
#     grounded = sum(1 for t in ans_toks if t in ctx_toks)
#     return grounded / len(ans_toks)


# # ─────────────────────────────────────────────────────────────────────
# #  MAIN EVALUATOR
# # ─────────────────────────────────────────────────────────────────────

# @dataclass
# class QuestionResult:
#     id:            str
#     domain:        str
#     category:      str
#     question:      str
#     predicted:     str
#     ground_truth:  str
#     f1:            float = 0.0
#     em:            float = 0.0
#     rouge_l:       float = 0.0
#     precision_3:   float = 0.0
#     precision_5:   float = 0.0
#     mrr:           float = 0.0
#     ndcg_5:        float = 0.0
#     faithfulness:  float = 0.0
#     confidence:    float = 0.0
#     elapsed_s:     float = 0.0
#     retrieved_sections: list = field(default_factory=list)
#     error:         str  = ""


# def run_evaluation(domain_filter: str = "all", verbose: bool = True) -> dict:
#     """
#     Run full evaluation.  Returns a dict with per-question results + aggregates.
#     """
#     # Late import so the script can be read even without the RAG deps installed
#     from step5_rag_generate import generate_answer, get_embedder, get_client, load_dataset

#     get_embedder()
#     get_client()
#     for d in ("traffic", "citizenship"):
#         load_dataset(d)

#     questions = GROUND_TRUTH
#     if domain_filter != "all":
#         questions = [q for q in questions if q["domain"] == domain_filter]

#     results: list[QuestionResult] = []
#     total = len(questions)

#     print(f"\n{'='*70}")
#     print(f"  Nepal Legal RAG — Evaluation  ({total} questions)")
#     print(f"{'='*70}\n")

#     for i, item in enumerate(questions, 1):
#         if verbose:
#             print(f"[{i:02d}/{total}] {item['id']}  {item['question'][:55]}…")

#         t0 = time.perf_counter()
#         try:
#             answer, confidence, contexts, scores = generate_answer(
#                 item["question"], item["domain"]
#             )
#             elapsed = time.perf_counter() - t0
#             error   = ""
#         except Exception as e:
#             answer     = ""
#             confidence = 0.0
#             contexts   = []
#             scores     = []
#             elapsed    = time.perf_counter() - t0
#             error      = str(e)
#             print(f"     ⚠ ERROR: {e}")

#         # Extract दफा numbers from retrieved chunk metadata
#         ret_sections = [
#             c["metadata"].get("section_no", "")
#             for c in contexts
#         ]

#         result = QuestionResult(
#             id            = item["id"],
#             domain        = item["domain"],
#             category      = item["category"],
#             question      = item["question"],
#             predicted     = answer,
#             ground_truth  = item["ground_truth"],
#             f1            = round(f1_score(answer, item["ground_truth"]), 4),
#             em            = exact_match(answer, item["ground_truth"]),
#             rouge_l       = round(rouge_l(answer, item["ground_truth"]), 4),
#             precision_3   = round(precision_at_k(ret_sections, item["relevant_sections"], 3), 4),
#             precision_5   = round(precision_at_k(ret_sections, item["relevant_sections"], 5), 4),
#             mrr           = round(mean_reciprocal_rank(ret_sections, item["relevant_sections"]), 4),
#             ndcg_5        = round(ndcg_at_k(ret_sections, item["relevant_sections"], 5), 4),
#             faithfulness  = round(faithfulness_score(answer, contexts), 4),
#             confidence    = round(float(confidence), 4),
#             elapsed_s     = round(elapsed, 3),
#             retrieved_sections = ret_sections,
#             error         = error,
#         )
#         results.append(result)

#         if verbose:
#             print(f"     F1={result.f1:.2f}  EM={result.em:.0f}  "
#                   f"ROUGE-L={result.rouge_l:.2f}  P@3={result.precision_3:.2f}  "
#                   f"MRR={result.mrr:.2f}  Faith={result.faithfulness:.2f}  "
#                   f"⏱{result.elapsed_s}s")

#     # ── Aggregates ────────────────────────────────────────────────────
#     def avg(key):
#         vals = [getattr(r, key) for r in results if not r.error]
#         return round(sum(vals) / len(vals), 4) if vals else 0.0

#     summary = {
#         "total_questions":   total,
#         "domains_evaluated": list({r.domain for r in results}),
#         "avg_f1":            avg("f1"),
#         "avg_em":            avg("em"),
#         "avg_rouge_l":       avg("rouge_l"),
#         "avg_precision_3":   avg("precision_3"),
#         "avg_precision_5":   avg("precision_5"),
#         "avg_mrr":           avg("mrr"),
#         "avg_ndcg_5":        avg("ndcg_5"),
#         "avg_faithfulness":  avg("faithfulness"),
#         "avg_confidence":    avg("confidence"),
#         "avg_elapsed_s":     avg("elapsed_s"),
#     }

#     # Per-domain breakdown
#     for d in ("traffic", "citizenship"):
#         dr = [r for r in results if r.domain == d and not r.error]
#         if dr:
#             summary[f"{d}_f1"]   = round(sum(r.f1    for r in dr) / len(dr), 4)
#             summary[f"{d}_mrr"]  = round(sum(r.mrr   for r in dr) / len(dr), 4)
#             summary[f"{d}_p3"]   = round(sum(r.precision_3 for r in dr) / len(dr), 4)

#     # Per-category breakdown
#     categories = {r.category for r in results}
#     category_f1 = {}
#     for cat in categories:
#         cr = [r for r in results if r.category == cat and not r.error]
#         if cr:
#             category_f1[cat] = round(sum(r.f1 for r in cr) / len(cr), 4)
#     summary["category_f1"] = category_f1

#     # F1 distribution buckets
#     f1_vals = [r.f1 for r in results if not r.error]
#     summary["f1_distribution"] = {
#         "poor_0_0.3":   sum(1 for v in f1_vals if v < 0.3),
#         "fair_0.3_0.5": sum(1 for v in f1_vals if 0.3 <= v < 0.5),
#         "ok_0.5_0.7":   sum(1 for v in f1_vals if 0.5 <= v < 0.7),
#         "good_0.7_0.9": sum(1 for v in f1_vals if 0.7 <= v < 0.9),
#         "excellent_0.9_1.0": sum(1 for v in f1_vals if v >= 0.9),
#     }

#     # ── Print summary ──────────────────────────────────────────────────
#     print(f"\n{'='*70}")
#     print(f"  EVALUATION SUMMARY")
#     print(f"{'='*70}")
#     print(f"  Questions evaluated : {total}")
#     print(f"\n  Answer quality:")
#     print(f"    Avg F1 score      : {summary['avg_f1']:.4f}")
#     print(f"    Avg Exact Match   : {summary['avg_em']:.4f}")
#     print(f"    Avg ROUGE-L       : {summary['avg_rouge_l']:.4f}")
#     print(f"    Avg Faithfulness  : {summary['avg_faithfulness']:.4f}")
#     print(f"\n  Retrieval quality (S-BERT + FAISS + TF-IDF hybrid):")
#     print(f"    Avg Precision@3   : {summary['avg_precision_3']:.4f}")
#     print(f"    Avg Precision@5   : {summary['avg_precision_5']:.4f}")
#     print(f"    Avg MRR           : {summary['avg_mrr']:.4f}")
#     print(f"    Avg NDCG@5        : {summary['avg_ndcg_5']:.4f}")
#     print(f"\n  Performance:")
#     print(f"    Avg response time : {summary['avg_elapsed_s']:.3f}s")
#     print(f"    Avg confidence    : {summary['avg_confidence']:.4f}")
#     print(f"\n  Domain breakdown:")
#     for d in ("traffic", "citizenship"):
#         if f"{d}_f1" in summary:
#             print(f"    {d:15s}  F1={summary[f'{d}_f1']:.3f}  "
#                   f"MRR={summary[f'{d}_mrr']:.3f}  P@3={summary[f'{d}_p3']:.3f}")
#     print(f"\n  Category F1:")
#     for cat, score in sorted(summary["category_f1"].items(), key=lambda x: -x[1]):
#         bar = "█" * int(score * 20)
#         print(f"    {cat:20s} : {score:.3f}  {bar}")
#     print(f"\n  F1 distribution:")
#     for bucket, count in summary["f1_distribution"].items():
#         bar = "█" * count
#         print(f"    {bucket:25s} : {count:3d}  {bar}")
#     print(f"{'='*70}\n")

#     return {
#         "summary": summary,
#         "results": [asdict(r) for r in results],
#     }


# # ─────────────────────────────────────────────────────────────────────
# #  CLI
# # ─────────────────────────────────────────────────────────────────────

# if __name__ == "__main__":
#     ap = argparse.ArgumentParser(description="Nepal Legal RAG — Full Evaluation")
#     ap.add_argument("--domain", default="all",
#                     choices=["all", "traffic", "citizenship"])
#     ap.add_argument("--save", action="store_true",
#                     help="Save results to eval_results.json")
#     ap.add_argument("--quiet", action="store_true",
#                     help="Suppress per-question output")
#     args = ap.parse_args()

#     output = run_evaluation(
#         domain_filter=args.domain,
#         verbose=not args.quiet,
#     )

#     if args.save:
#         import os
#         out_path = "eval_results.json"
#         with open(out_path, "w", encoding="utf-8") as f:
#             json.dump(output, f, ensure_ascii=False, indent=2)
#         print(f"💾 Results saved → {os.path.abspath(out_path)}")
#         print("   Open eval_dashboard.html to visualize the results.")

"""
evaluate.py  –  Nepal Legal RAG Evaluation Suite  (CORRECTED ground truth)
==========================================================================
Fixed wrong relevant_sections references:
  Citizenship: C02, C04, C08, C10, C14, C16, C17, C23, C24
  Traffic:     T10, T16, T17, T23
"""

import re
import json
import time
import argparse
from collections import Counter
from dataclasses import dataclass, field, asdict


GROUND_TRUTH = [

    # ════════════════  TRAFFIC (25 questions)  ════════════════

    {
        "id": "T01", "domain": "traffic", "category": "fine",
        "question": "हेल्मेट नलगाई मोटरसाइकल चलाएमा कति जरिवाना हुन्छ?",
        "ground_truth": "हेल्मेट नलगाई सवारी चलाएमा पाँच सय रुपैयाँ तत्काल जरिवाना हुन्छ।",
        "relevant_sections": ["१६४"],
    },
    {
        "id": "T02", "domain": "traffic", "category": "fine",
        "question": "सुरक्षापेटी नबाँधी गाडी चलाएमा कति जरिवाना?",
        "ground_truth": "सुरक्षापेटी नबाँधी सवारी चलाएमा पाँच सय रुपैयाँ तत्काल जरिवाना हुन्छ।",
        "relevant_sections": ["१६४"],
    },
    {
        "id": "T03", "domain": "traffic", "category": "fine",
        "question": "लाइसेन्स नभई गाडी चलाएमा के हुन्छ?",
        "ground_truth": "चालक अनुमतिपत्र नभई सवारी चलाएमा एक हजार रुपैयाँसम्म जरिवाना हुन सक्छ।",
        "relevant_sections": ["१६४"],
    },
    {
        "id": "T04", "domain": "traffic", "category": "fine",
        "question": "मातेर गाडी चलाएमा कति जरिवाना र सजाय?",
        "ground_truth": "मादक पदार्थ सेवन गरी सवारी चलाएमा एक हजार रुपैयाँ तत्काल जरिवाना र अनुमतिपत्र रद्द हुन सक्छ।",
        "relevant_sections": ["१६४"],
    },
    {
        "id": "T05", "domain": "traffic", "category": "fine",
        "question": "ट्राफिक सिग्नल तोडेमा कति जरिवाना?",
        "ground_truth": "ट्राफिक सङ्केत उल्लङ्घन गरेमा पाँच सय रुपैयाँ तत्काल जरिवाना हुन्छ।",
        "relevant_sections": ["१६४"],
    },
    {
        "id": "T06", "domain": "traffic", "category": "age_procedure",
        "question": "लाइसेन्स बनाउन कति उमेर चाहिन्छ?",
        "ground_truth": "दुईपाङ्ग्रे सवारीको लागि सोह्र वर्ष र अन्य सवारीको लागि अठार वर्ष उमेर पुगेको हुनुपर्छ।",
        "relevant_sections": ["४७"],
    },
    {
        "id": "T07", "domain": "traffic", "category": "age_procedure",
        "question": "चालक अनुमतिपत्र कसरी बनाउने?",
        "ground_truth": "तोकिएको ढाँचामा दरखास्त दिई परीक्षा उत्तीर्ण गरेपछि चालक अनुमतिपत्र पाइन्छ।",
        "relevant_sections": ["४८", "४९"],
    },
    {
        "id": "T08", "domain": "traffic", "category": "age_procedure",
        "question": "ब्लुबुक हराएमा के गर्ने?",
        "ground_truth": "सवारी दर्ताको प्रमाणपत्र हराएमा पन्ध्र दिनभित्र सम्बन्धित कार्यालयमा निवेदन दिई अर्को प्रमाणपत्र लिनुपर्छ।",
        "relevant_sections": ["४३"],
    },
    {
        "id": "T09", "domain": "traffic", "category": "penalty",
        "question": "सवारी दुर्घटनामा ज्यान गएमा के सजाय?",
        "ground_truth": "सवारी दुर्घटनामा ज्यान गएमा कैद र जरिवाना दुवै सजाय हुन सक्छ।",
        "relevant_sections": ["१५८", "१५९", "१६०"],
    },
    # ── FIXED T10: दफा १०३ = rest stops; दफा १५२ = third-party insurance ──
    {
        "id": "T10", "domain": "traffic", "category": "rule",
        "question": "सवारी बीमा गराउनु अनिवार्य छ कि?",
        "ground_truth": "हो, सवारी बीमा गराउनु अनिवार्य छ। बीमा नगराएमा जरिवाना हुन्छ।",
        "relevant_sections": ["१५२"],          # was: ["१०३"]
    },
    {
        "id": "T11", "domain": "traffic", "category": "rule",
        "question": "मोबाइल फोन प्रयोग गरी गाडी चलाउन पाइन्छ?",
        "ground_truth": "सवारी चलाउँदा मोबाइल फोन प्रयोग निषेध छ र जरिवाना हुन्छ।",
        "relevant_sections": ["१६४"],
    },
    {
        "id": "T12", "domain": "traffic", "category": "fine",
        "question": "ओभरस्पिडमा गाडी चलाएमा के हुन्छ?",
        "ground_truth": "निर्धारित गतिभन्दा बढी गतिमा सवारी चलाएमा जरिवाना हुन्छ।",
        "relevant_sections": ["१६४"],
    },
    {
        "id": "T13", "domain": "traffic", "category": "age_procedure",
        "question": "सवारी दर्ता गर्न कहाँ जाने?",
        "ground_truth": "सवारी दर्ताका लागि सम्बन्धित यातायात कार्यालयमा निवेदन दिनुपर्छ।",
        "relevant_sections": ["३५", "३६"],
    },
    {
        "id": "T14", "domain": "traffic", "category": "fine",
        "question": "एकतर्फी सडकमा विपरीत दिशामा गाडी चलाएमा?",
        "ground_truth": "एकतर्फी सडकमा विपरीत दिशामा सवारी चलाएमा जरिवाना हुन्छ।",
        "relevant_sections": ["१६४"],
    },
    {
        "id": "T15", "domain": "traffic", "category": "rule",
        "question": "दुर्घटना भएमा चालकले के गर्नुपर्छ?",
        "ground_truth": "दुर्घटना भएमा घाइतेलाई उपचार दिलाउने र प्रहरीलाई सूचना दिनुपर्छ।",
        "relevant_sections": ["१५३", "१५४"],
    },
    # ── FIXED T16: दफा १२७ = hazard markings; दफा १६४ = police fine powers ──
    {
        "id": "T16", "domain": "traffic", "category": "rule",
        "question": "ट्राफिक प्रहरीले सवारी रोक्न सक्छ?",
        "ground_truth": "हो, ट्राफिक प्रहरीले सवारी रोकेर जाँच गर्न सक्छ।",
        "relevant_sections": ["१६४"],          # was: ["१२७"]
    },
    # ── FIXED T17: दफा ७१/७२ = conductor; दफा ६०/६१ = driver licence suspension ──
    {
        "id": "T17", "domain": "traffic", "category": "penalty",
        "question": "लाइसेन्स निलम्बन कहिले हुन्छ?",
        "ground_truth": "गम्भीर कसुर वा बारम्बार उल्लङ्घन गरेमा चालक अनुमतिपत्र निलम्बन हुन सक्छ।",
        "relevant_sections": ["६०", "६१"],     # was: ["७१", "७२"]
    },
    {
        "id": "T18", "domain": "traffic", "category": "rule",
        "question": "सार्वजनिक सवारीमा यात्री ठग्न पाइन्छ?",
        "ground_truth": "सार्वजनिक सवारीमा तोकिएभन्दा बढी भाडा लिन पाइँदैन, उल्लङ्घनमा कारवाही हुन्छ।",
        "relevant_sections": ["१६४"],
    },
    {
        "id": "T19", "domain": "traffic", "category": "rule",
        "question": "नेपालमा सवारी कुन तर्फ चलाउने?",
        "ground_truth": "नेपालमा सवारी बायाँ तर्फ चलाउनुपर्छ।",
        "relevant_sections": ["७७"],
    },
    {
        "id": "T20", "domain": "traffic", "category": "age_procedure",
        "question": "अपाङ्गता भएकाले लाइसेन्स पाउन सक्छन्?",
        "ground_truth": "अपाङ्गता भएका व्यक्तिले तोकिएको अवस्था पूरा गरेमा चालक अनुमतिपत्र पाउन सक्छन्।",
        "relevant_sections": ["४७"],
    },
    {
        "id": "T21", "domain": "traffic", "category": "fine",
        "question": "यात्री ओभरलोड गरेमा के जरिवाना?",
        "ground_truth": "तोकिएभन्दा बढी यात्री राखेमा जरिवाना हुन्छ।",
        "relevant_sections": ["१६४"],
    },
    {
        "id": "T22", "domain": "traffic", "category": "age_procedure",
        "question": "सवारी चालकको उमेर कति हुनुपर्छ?",
        "ground_truth": "दुईपाङ्ग्रेको लागि सोह्र र अन्यको लागि अठार वर्ष पूरा भएको हुनुपर्छ।",
        "relevant_sections": ["४७"],
    },
    # ── FIXED T23: दफा ९२ = re-testing; दफा १६४(ज) = night lights fine ──
    {
        "id": "T23", "domain": "traffic", "category": "rule",
        "question": "रातमा सवारी चलाउन अगाडिको बत्ती बाल्नुपर्छ?",
        "ground_truth": "रातको समयमा सवारी चलाउँदा अगाडि र पछाडिको बत्ती बाल्नु अनिवार्य छ।",
        "relevant_sections": ["१६४"],          # was: ["९२"]
    },
    {
        "id": "T24", "domain": "traffic", "category": "rule",
        "question": "सवारीको वार्षिक जाँच गर्नुपर्छ?",
        "ground_truth": "हो, सवारीको वार्षिक प्राविधिक जाँच गराउनु अनिवार्य छ।",
        "relevant_sections": ["४१"],
    },
    {
        "id": "T25", "domain": "traffic", "category": "fine",
        "question": "पार्किङ निषेध ठाउँमा गाडी राखेमा के हुन्छ?",
        "ground_truth": "पार्किङ निषेध क्षेत्रमा सवारी अड्याएमा जरिवाना हुन्छ र सवारी उठाइन सक्छ।",
        "relevant_sections": ["१६४"],
    },

    # ════════════════  CITIZENSHIP (25 questions)  ════════════════

    {
        "id": "C01", "domain": "citizenship", "category": "eligibility",
        "question": "वंशजको नाताले नेपाली नागरिकता कसले पाउँछ?",
        "ground_truth": "बाबु वा आमा नेपालको नागरिक भएमा जन्मले नेपाली नागरिकता पाउन सकिन्छ।",
        "relevant_sections": ["३"],
    },
    # ── FIXED C02: दफा १० = application procedure; दफा ८(१) has the 16-yr rule ──
    {
        "id": "C02", "domain": "citizenship", "category": "eligibility",
        "question": "नागरिकता पाउन कति उमेर पुग्नुपर्छ?",
        "ground_truth": "नागरिकता प्राप्त गर्न कम्तीमा सोह्र वर्ष उमेर पुगेको हुनुपर्छ।",
        "relevant_sections": ["८"],            # was: ["१०"]
    },
    {
        "id": "C03", "domain": "citizenship", "category": "eligibility",
        "question": "विदेशी नागरिकसँग विवाह गरेमा नागरिकता के हुन्छ?",
        "ground_truth": "विदेशी नागरिकसँग विवाह गरेमा वैवाहिक अङ्गीकृत नागरिकताको लागि निवेदन दिन सकिन्छ।",
        "relevant_sections": ["५"],
    },
    # ── FIXED C04: दफा १४ = loss; दफा १३ = prohibition on dual citizenship ──
    {
        "id": "C04", "domain": "citizenship", "category": "rule",
        "question": "दोहोरो नागरिकता पाइन्छ नेपालमा?",
        "ground_truth": "नेपालमा दोहोरो नागरिकता पाइँदैन। विदेशी नागरिकता लिएमा नेपाली नागरिकता कायम रहँदैन।",
        "relevant_sections": ["१३"],           # was: ["१४"]
    },
    {
        "id": "C05", "domain": "citizenship", "category": "eligibility",
        "question": "बाबुको पहिचान नभएमा आमाबाट नागरिकता पाउन सकिन्छ?",
        "ground_truth": "बाबुको पहिचान नभएमा आमाबाट वंशजको नाताले नागरिकता पाउन सकिन्छ।",
        "relevant_sections": ["३"],
    },
    {
        "id": "C06", "domain": "citizenship", "category": "procedure",
        "question": "नागरिकता बनाउन कस्ता कागजात चाहिन्छन्?",
        "ground_truth": "जन्मदर्ता, बाबु वा आमाको नागरिकता, र सम्बन्धित कागजात आवश्यक पर्छन्।",
        "relevant_sections": ["१०"],
    },
    {
        "id": "C07", "domain": "citizenship", "category": "procedure",
        "question": "नागरिकता कहाँ बनाउने?",
        "ground_truth": "तोकिएको अधिकारी समक्ष निवेदन दिई नागरिकता बनाउन सकिन्छ।",
        "relevant_sections": ["१०"],
    },
    # ── FIXED C08: दफा ६ = honorary; दफा ५(४)(घ) has the 15-yr residence rule ──
    {
        "id": "C08", "domain": "citizenship", "category": "eligibility",
        "question": "अङ्गीकृत नागरिकता कसले पाउन सक्छ?",
        "ground_truth": "नेपालमा पन्ध्र वर्ष बसेको विदेशी नागरिकले अङ्गीकृत नागरिकताको लागि निवेदन दिन सक्छ।",
        "relevant_sections": ["५"],            # was: ["६"]
    },
    {
        "id": "C09", "domain": "citizenship", "category": "procedure",
        "question": "नागरिकताको प्रमाणपत्र हराएमा के गर्ने?",
        "ground_truth": "नागरिकताको प्रमाणपत्र हराएमा सम्बन्धित अधिकारी समक्ष निवेदन दिई अर्को प्रमाणपत्र लिन सकिन्छ।",
        "relevant_sections": ["१७"],
    },
    # ── FIXED C10: दफा १४ = method of loss; दफा १० = citizenship ceasing ──
    {
        "id": "C10", "domain": "citizenship", "category": "rule",
        "question": "नेपाली नागरिकता कहिले गुम्छ?",
        "ground_truth": "विदेशी नागरिकता स्वेच्छाले लिएमा नेपाली नागरिकता कायम रहँदैन।",
        "relevant_sections": ["१०"],           # was: ["१४"]  (दफा १० = नागरिकता कायम नरहने)
    },
    {
        "id": "C11", "domain": "citizenship", "category": "eligibility",
        "question": "जन्मसिद्ध नागरिकता र वंशजको नागरिकतामा के फरक छ?",
        "ground_truth": "नेपाल नागरिकता ऐनमा वंशजको नाताले नागरिकताको व्यवस्था छ जसमा बाबु वा आमा नेपाली नागरिक भएको आधारमा नागरिकता पाइन्छ।",
        "relevant_sections": ["३"],
    },
    {
        "id": "C12", "domain": "citizenship", "category": "eligibility",
        "question": "गैर आवासीय नेपाली नागरिकता के हो?",
        "ground_truth": "विदेशमा बस्ने नेपाली मूलका व्यक्तिले गैर आवासीय नेपाली परिचयपत्र पाउन सक्छन्।",
        "relevant_sections": ["७क"],
    },
    {
        "id": "C13", "domain": "citizenship", "category": "procedure",
        "question": "विवाहपछि नागरिकता सर्न के गर्ने?",
        "ground_truth": "विवाहपछि नागरिकता सार्न विवाह दर्ताको प्रमाणपत्र र सम्बन्धित कागजात सहित निवेदन दिनुपर्छ।",
        "relevant_sections": ["५"],
    },
    # ── FIXED C14: दफा १६ = rights/duties; दफा १२ = revocation of certificate ──
    {
        "id": "C14", "domain": "citizenship", "category": "rule",
        "question": "नागरिकताको प्रमाणपत्र रद्द हुन सक्छ?",
        "ground_truth": "झुट्टो विवरण दिएर लिएको नागरिकताको प्रमाणपत्र रद्द गर्न सकिन्छ।",
        "relevant_sections": ["१२"],           # was: ["१६"]
    },
    {
        "id": "C15", "domain": "citizenship", "category": "eligibility",
        "question": "विदेशमा जन्मेको बच्चाले नेपाली नागरिकता पाउँछ?",
        "ground_truth": "विदेशमा जन्मेको भए पनि बाबु वा आमा नेपाली नागरिक भएमा वंशजको नाताले नागरिकता पाउन सकिन्छ।",
        "relevant_sections": ["३"],
    },
    # ── FIXED C16: दफा ९ = issuing authority; दफा ८(१)(ग) covers orphan/foundling ──
    {
        "id": "C16", "domain": "citizenship", "category": "eligibility",
        "question": "अनाथ बच्चाले नागरिकता कसरी पाउँछ?",
        "ground_truth": "अनाथ बच्चाले तोकिएको प्रक्रियाबाट नागरिकता प्राप्त गर्न सक्छ।",
        "relevant_sections": ["८"],            # was: ["९"]
    },
    # ── FIXED C17: दफा ६ = honorary; दफा ५(४)(क) = Nepali language requirement ──
    {
        "id": "C17", "domain": "citizenship", "category": "eligibility",
        "question": "नागरिकताका लागि भाषा परीक्षण हुन्छ?",
        "ground_truth": "अङ्गीकृत नागरिकताको लागि नेपाली भाषा बोल्न जान्नुपर्ने शर्त छ।",
        "relevant_sections": ["५"],            # was: ["६"]
    },
    {
        "id": "C18", "domain": "citizenship", "category": "eligibility",
        "question": "एकल आमाबाट नागरिकता पाउन सकिन्छ?",
        "ground_truth": "बाबुको पहिचान नभएमा एकल आमाबाट वंशजको नाताले नागरिकता पाउन सकिन्छ।",
        "relevant_sections": ["३"],
    },
    {
        "id": "C19", "domain": "citizenship", "category": "procedure",
        "question": "नागरिकता प्रमाणपत्रमा सच्याउने कसरी?",
        "ground_truth": "नागरिकताको प्रमाणपत्रमा विवरण सच्याउन सम्बन्धित अधिकारी समक्ष निवेदन दिनुपर्छ।",
        "relevant_sections": ["१७"],
    },
    {
        "id": "C20", "domain": "citizenship", "category": "procedure",
        "question": "कुन अधिकारीले नागरिकता दिन्छ?",
        "ground_truth": "तोकिएको अधिकारीले नागरिकता प्रदान गर्छ।",
        "relevant_sections": ["१०"],
    },
    {
        "id": "C21", "domain": "citizenship", "category": "eligibility",
        "question": "मृत बाबुको नागरिकताबाट सन्तानले नागरिकता पाउँछ?",
        "ground_truth": "हो, मृत बाबुको नागरिकताका आधारमा पनि वंशजको नाताले नागरिकता पाउन सकिन्छ।",
        "relevant_sections": ["३"],
    },
    {
        "id": "C22", "domain": "citizenship", "category": "eligibility",
        "question": "नेपालमा जन्म भएका विदेशी अभिभावकका बच्चाले नागरिकता पाउँछन्?",
        "ground_truth": "विदेशी अभिभावकका बच्चाले नेपाली नागरिकता पाउँदैनन् जबसम्म अन्य योग्यता नपुगेसम्म।",
        "relevant_sections": ["३", "४"],
    },
    # ── FIXED C23: दफा १२ = revocation; दफा १८ = दोहर्याई हेर्ने (appeal/review) ──
    {
        "id": "C23", "domain": "citizenship", "category": "procedure",
        "question": "नागरिकता दिन अस्वीकार भएमा के गर्ने?",
        "ground_truth": "नागरिकता दिन अस्वीकार भएमा माथिल्लो अधिकारी समक्ष उजुरी गर्न सकिन्छ।",
        "relevant_sections": ["१८"],           # was: ["१२"]
    },
    # ── FIXED C24: दफा १६,१९ = general; दफा २१ = दण्ड सजाय with jail/fine amounts ──
    {
        "id": "C24", "domain": "citizenship", "category": "penalty",
        "question": "नागरिकता सम्बन्धी झुट्टो विवरण दिएमा सजाय के?",
        "ground_truth": "झुट्टो विवरण दिएर नागरिकता लिएमा नागरिकता रद्द हुन्छ र कारवाही हुन सक्छ।",
        "relevant_sections": ["२१"],           # was: ["१६", "१९"]
    },
    {
        "id": "C25", "domain": "citizenship", "category": "eligibility",
        "question": "भारतीय नागरिकले नेपाली नागरिकता पाउन सक्छ?",
        "ground_truth": "भारतीय नागरिकले तोकिएको शर्त पूरा गरेमा अङ्गीकृत नागरिकताको लागि निवेदन दिन सक्छ।",
        "relevant_sections": ["५"],            # note: दफा ५ = angikrit; दफा ६ = honorary only
    },
]


# ─────────────────────────────────────────────────────────────────────
#  METRIC FUNCTIONS  (unchanged from original)
# ─────────────────────────────────────────────────────────────────────

def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r'[।\.!?,;:\-–—\(\)\"\']+', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

def tokenize(text: str) -> list:
    tokens = normalize(text).split()
    return [t for t in tokens if len(t) >= 2]

def exact_match(predicted: str, ground_truth: str) -> float:
    return 1.0 if normalize(predicted) == normalize(ground_truth) else 0.0

def f1_score(predicted: str, ground_truth: str) -> float:
    pred_tokens = tokenize(predicted)
    gt_tokens   = tokenize(ground_truth)
    if not pred_tokens or not gt_tokens:
        return 0.0
    common   = Counter(pred_tokens) & Counter(gt_tokens)
    n_common = sum(common.values())
    if n_common == 0:
        return 0.0
    precision = n_common / len(pred_tokens)
    recall    = n_common / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)

def rouge_l(predicted: str, ground_truth: str) -> float:
    pred = tokenize(predicted)
    gt   = tokenize(ground_truth)
    if not pred or not gt:
        return 0.0
    m, n = len(pred), len(gt)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if pred[i-1] == gt[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    lcs  = dp[m][n]
    prec = lcs / m
    rec  = lcs / n
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)

def precision_at_k(retrieved_sections: list, relevant_sections: list, k: int) -> float:
    top_k = retrieved_sections[:k]
    hits  = sum(1 for s in top_k if any(r in s for r in relevant_sections))
    return min(hits, len(relevant_sections)) / max(len(relevant_sections), 1)

def mean_reciprocal_rank(retrieved_sections: list, relevant_sections: list) -> float:
    for rank, sec in enumerate(retrieved_sections, 1):
        if any(r in sec for r in relevant_sections):
            return 1.0 / rank
    return 0.0

def ndcg_at_k(retrieved_sections: list, relevant_sections: list, k: int = 5) -> float:
    import math
    dcg = 0.0
    for i, sec in enumerate(retrieved_sections[:k], 1):
        relevance = 1.0 if any(r in sec for r in relevant_sections) else 0.0
        dcg += relevance / math.log2(i + 1)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, len(relevant_sections) + 1))
    return dcg / idcg if idcg > 0 else 0.0

def faithfulness_score(answer: str, contexts: list) -> float:
    ctx_text = " ".join(c["text"] for c in contexts)
    ctx_toks = set(tokenize(ctx_text))
    ans_toks = tokenize(answer)
    if not ans_toks:
        return 0.0
    grounded = sum(1 for t in ans_toks if t in ctx_toks)
    return grounded / len(ans_toks)


# ─────────────────────────────────────────────────────────────────────
#  MAIN EVALUATOR
# ─────────────────────────────────────────────────────────────────────

@dataclass
class QuestionResult:
    id: str; domain: str; category: str; question: str
    predicted: str; ground_truth: str
    f1: float = 0.0; em: float = 0.0; rouge_l: float = 0.0
    precision_3: float = 0.0; precision_5: float = 0.0
    mrr: float = 0.0; ndcg_5: float = 0.0
    faithfulness: float = 0.0; confidence: float = 0.0
    elapsed_s: float = 0.0
    retrieved_sections: list = field(default_factory=list)
    error: str = ""


def run_evaluation(domain_filter: str = "all", verbose: bool = True) -> dict:
    from step5_rag_generate import generate_answer, get_embedder, get_client, load_dataset

    get_embedder(); get_client()
    for d in ("traffic", "citizenship"):
        load_dataset(d)

    questions = GROUND_TRUTH
    if domain_filter != "all":
        questions = [q for q in questions if q["domain"] == domain_filter]

    results = []
    total   = len(questions)

    print(f"\n{'='*70}")
    print(f"  Nepal Legal RAG — Evaluation  ({total} questions)")
    print(f"{'='*70}\n")

    for i, item in enumerate(questions, 1):
        if verbose:
            print(f"[{i:02d}/{total}] {item['id']}  {item['question'][:55]}…")

        t0 = time.perf_counter()
        try:
            answer, confidence, contexts, scores = generate_answer(item["question"], item["domain"])
            elapsed = time.perf_counter() - t0
            error   = ""
        except Exception as e:
            answer = ""; confidence = 0.0; contexts = []; scores = []
            elapsed = time.perf_counter() - t0; error = str(e)
            print(f"     ERROR: {e}")

        ret_sections = [c["metadata"].get("section_no", "") for c in contexts]

        result = QuestionResult(
            id=item["id"], domain=item["domain"], category=item["category"],
            question=item["question"], predicted=answer,
            ground_truth=item["ground_truth"],
            f1=round(f1_score(answer, item["ground_truth"]), 4),
            em=exact_match(answer, item["ground_truth"]),
            rouge_l=round(rouge_l(answer, item["ground_truth"]), 4),
            precision_3=round(precision_at_k(ret_sections, item["relevant_sections"], 3), 4),
            precision_5=round(precision_at_k(ret_sections, item["relevant_sections"], 5), 4),
            mrr=round(mean_reciprocal_rank(ret_sections, item["relevant_sections"]), 4),
            ndcg_5=round(ndcg_at_k(ret_sections, item["relevant_sections"], 5), 4),
            faithfulness=round(faithfulness_score(answer, contexts), 4),
            confidence=round(float(confidence), 4),
            elapsed_s=round(elapsed, 3),
            retrieved_sections=ret_sections,
            error=error,
        )
        results.append(result)

        if verbose:
            print(f"     F1={result.f1:.2f}  EM={result.em:.0f}  "
                  f"ROUGE-L={result.rouge_l:.2f}  P@3={result.precision_3:.2f}  "
                  f"MRR={result.mrr:.2f}  Faith={result.faithfulness:.2f}  "
                  f"time={result.elapsed_s}s")

    def avg(key):
        vals = [getattr(r, key) for r in results if not r.error]
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    summary = {
        "total_questions": total,
        "avg_f1": avg("f1"), "avg_em": avg("em"), "avg_rouge_l": avg("rouge_l"),
        "avg_precision_3": avg("precision_3"), "avg_precision_5": avg("precision_5"),
        "avg_mrr": avg("mrr"), "avg_ndcg_5": avg("ndcg_5"),
        "avg_faithfulness": avg("faithfulness"),
        "avg_confidence": avg("confidence"), "avg_elapsed_s": avg("elapsed_s"),
    }

    for d in ("traffic", "citizenship"):
        dr = [r for r in results if r.domain == d and not r.error]
        if dr:
            summary[f"{d}_f1"]  = round(sum(r.f1 for r in dr) / len(dr), 4)
            summary[f"{d}_mrr"] = round(sum(r.mrr for r in dr) / len(dr), 4)
            summary[f"{d}_p3"]  = round(sum(r.precision_3 for r in dr) / len(dr), 4)

    cats = {r.category for r in results}
    summary["category_f1"] = {
        cat: round(sum(r.f1 for r in results if r.category == cat and not r.error) /
                   max(sum(1 for r in results if r.category == cat and not r.error), 1), 4)
        for cat in cats
    }

    f1_vals = [r.f1 for r in results if not r.error]
    summary["f1_distribution"] = {
        "poor_0_0.3":        sum(1 for v in f1_vals if v < 0.3),
        "fair_0.3_0.5":      sum(1 for v in f1_vals if 0.3 <= v < 0.5),
        "ok_0.5_0.7":        sum(1 for v in f1_vals if 0.5 <= v < 0.7),
        "good_0.7_0.9":      sum(1 for v in f1_vals if 0.7 <= v < 0.9),
        "excellent_0.9_1.0": sum(1 for v in f1_vals if v >= 0.9),
    }

    print(f"\n{'='*70}")
    print(f"  EVALUATION SUMMARY")
    print(f"{'='*70}")
    print(f"  Questions evaluated : {total}")
    print(f"\n  Answer quality:")
    print(f"    Avg F1 score      : {summary['avg_f1']:.4f}")
    print(f"    Avg Exact Match   : {summary['avg_em']:.4f}")
    print(f"    Avg ROUGE-L       : {summary['avg_rouge_l']:.4f}")
    print(f"    Avg Faithfulness  : {summary['avg_faithfulness']:.4f}")
    print(f"\n  Retrieval quality (S-BERT + FAISS + TF-IDF hybrid):")
    print(f"    Avg Precision@3   : {summary['avg_precision_3']:.4f}")
    print(f"    Avg Precision@5   : {summary['avg_precision_5']:.4f}")
    print(f"    Avg MRR           : {summary['avg_mrr']:.4f}")
    print(f"    Avg NDCG@5        : {summary['avg_ndcg_5']:.4f}")
    print(f"\n  Performance:")
    print(f"    Avg response time : {summary['avg_elapsed_s']:.3f}s")
    print(f"    Avg confidence    : {summary['avg_confidence']:.4f}")
    print(f"\n  Domain breakdown:")
    for d in ("traffic", "citizenship"):
        if f"{d}_f1" in summary:
            print(f"    {d:15s}  F1={summary[f'{d}_f1']:.3f}  "
                  f"MRR={summary[f'{d}_mrr']:.3f}  P@3={summary[f'{d}_p3']:.3f}")
    print(f"\n  Category F1:")
    for cat, score in sorted(summary["category_f1"].items(), key=lambda x: -x[1]):
        bar = "█" * int(score * 20)
        print(f"    {cat:20s} : {score:.3f}  {bar}")
    print(f"\n  F1 distribution:")
    for bucket, count in summary["f1_distribution"].items():
        bar = "█" * count
        print(f"    {bucket:25s} : {count:3d}  {bar}")
    print(f"{'='*70}\n")

    return {"summary": summary, "results": [asdict(r) for r in results]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="all", choices=["all", "traffic", "citizenship"])
    ap.add_argument("--save",  action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    output = run_evaluation(domain_filter=args.domain, verbose=not args.quiet)

    if args.save:
        import os
        with open("eval_results.json", "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        print(f"Results saved → eval_results.json")
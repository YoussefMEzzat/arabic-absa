# تحضير المناقشة (Discussion prep)

كل الأرقام هنا متاخدة أوتوماتيك من `outputs/metrics.json` (عن طريق `tools/render_docs.py`). لو حد سألكم عن رقم،
افتحوا الـ notebook على الـ section المكتوب جنب السؤال.

## 0. تقسيم الشغل (كل واحد مسؤول عن جزء، وفاهم الباقي)

| العضو | الجزء اللي مسؤول عنه | الـ sections في الـ notebook |
|---|---|---|
| عضو 1: Youssef Mohamed Ezzat (231007758) | الـ RAG retriever، الـ LLM agents (Planner, Analyst, Verifier) والـ agent evaluation، الـ Gradio app | 9.3-9.4، 10، 11، 12 |
| عضو 2: Nour Eldin (231010254) | الموديلات والنتايج: الـ SVM baselines، الـ BiLSTM، الـ fine-tuning لـ AraBERT/MARBERT في Tasks A, B, C، الـ evaluation metrics وجداول المقارنة | 5، 6، 7، 8.1-8.4، 8.6 |
| عضو 3: Hassan Gebril (231011262) | الداتا: SemEval-2016 وعينة HARD، الـ EDA، الـ preprocessing والـ ablation بتاعه، الـ error analysis | 3، 4، 8.5، 8.7 |

ده نفس التقسيم المكتوب في section 14 في الـ notebook، والفريق هو اللي حدده. كل واحد لازم يقدر يشرح الـ pipeline كله
في دقيقتين (القسم 1 تحت).

## 1. الفكرة في دقيقتين

النجوم مش بتقول السبب. السيستم بتاعنا بياخد ريفيو عربي (فصحى أو عامية)، يقسمه جمل، وكل جملة:
1. **Task A (aspect detection):** أنهي جوانب اتكلم عنها من 34 category (زي `ROOMS#CLEANLINESS`)، ونجمعهم في 9 جوانب
   للبيزنس (الغرف، الخدمة، النظافة، ...). ده **multi-label** لأن الجملة ممكن تتكلم عن أكتر من جانب.
2. **Task B (aspect sentiment):** لكل جانب، الرأي إيجابي ولا سلبي ولا محايد. الموديل بياخد **sentence pair**:
   الجملة + وصف عربي للجانب ("نظافة الغرف").
3. **Task C (target extraction):** الكلمات بالظبط ("المكيف"، "الواي فاي") بـ BIO tagging.

شغلنا الموديلات دي على {{int:corpus.counts.reviews}} ريفيو حقيقي من HARD لـ {{int:corpus.counts.hotels}} فندق، وخزنا النتيجة
في SQLite + search index. فوقهم 3 agents: **Planner** يخطط أو يرفض، **Analyst** يختار الأدوات وينفذ، **Verifier**
يتأكد إن كل رقم جاي من أداة وإن كل استشهاد حقيقي.

## 2. شرح كل جزء، والسبب، والبديل اللي رفضناه

### الداتا (section 3)
* **SemEval-2016 Task 5 Arabic Hotels:** {{int:data.semeval.train.sentences}} جملة train و {{int:data.semeval.test.sentences}}
  جملة test، {{int:data.semeval.train.opinions}} و {{int:data.semeval.test.opinions}} opinion. اخترناها لأنها
  benchmark رسمي بـ test set ثابت، فنقدر نقارن بأبحاث منشورة.
* **الـ traps اللي لقيناها وحلناها:**
  - `target="NULL"` ({{int:data.traps.null_targets_train}} في train) معناه إن مفيش كلمة محددة للهدف. بنحتفظ بالـ category في A و B، وفي C مش بنضيف span للهدف الضمني.
  - نفس الـ category بـ polarity متعارضة في نفس الجملة ({{data.traps.conflict_pairs_train}} في train،
    {{data.traps.conflict_pairs_test}} في test). في B استبعدنا الأزواج المتعارضة من train وdev، وقيّمنا على كل الـ {{int:data.semeval.test.opinions}} رأي في test.
  - {{data.traps.targets_not_on_word_boundary_pct}}% من الـ targets مش على حدود كلمة (الواو والباء لازقين):
    عشان كده الـ labels بتاعة C معمولة بالـ **character offsets** بتاعة الـ tokenizer، مش بالكلمات.
  - الـ offsets على النص الخام، فـ C بيشتغل على النص الخام.
  - {{data.traps.train_sentences_leaked_from_test}} جمل من الـ test موجودة في الـ train: شلناها (leakage).
  - جمل `OutOfScope` ({{data.traps.out_of_scope_train}} في train) مالهاش labels: شلناها من الـ train.
* **Train/dev split:** 85/15 **grouped by review id** ({{int:data.splits.train.sentences}} / {{int:data.splits.dev.sentences}}
  جملة)، عشان جمل نفس الريفيو متبقاش في الناحيتين. أي tuning على dev بس.
  الـ review ID بيفصل المراجعات، لكنه مش معرّف للكاتب. لقينا {{data.train_dev_overlap.distinct_texts}} نصوص متكررة بين مراجعات مختلفة في train وdev. مفيش تطابق نصي مع test بعد التنقية.
* **HARD:** الملف الـ unbalanced (مش الـ balanced) لأن الـ balanced متلعب فيه ومفيهوش 3 نجوم، فالنسب منه تضلل المدير.
  شلنا تكرار المراجعة الكاملة داخل كل فندق قبل فصل العنوان. بعد الفصل لقينا {{data.hard.repeated_bodies_within_hotel}} تكرار في المتن داخل نفس الفندق بعناوين مختلفة.
  اخترنا {{data.hard.sample_hotels}} فندق عندهم 500 مراجعة أو أكتر من ترتيب متوسط التقييم، و{{data.hard.reviews_per_hotel}} مراجعة من كل فندق. نسبة الأربع والخمس نجوم {{f2:data.hard.four_five_star_pct}}% في العينة. كل فندق له نفس الوزن، فمينفعش نعمم النسبة على كل الفنادق.

### الـ preprocessing (section 4)
* **Light cleaning:** URLs، emails، HTML، control chars، التطويل، تكرار الحروف (`جمييييل` -> `جمييل`)، المسافات.
* **Aggressive normalization** (أ/إ/آ -> ا، ى -> ي، ة -> ه، تشكيل) عملناها **ablation** مش افتراض.
  بنحسب الفرق بطرح نتيجة التنظيف الخفيف من نتيجة التطبيع الأقوى. في test، الـ {{ablation_preprocessing.0.task}} للـ SVM اتغير بـ +{{f4:ablation_preprocessing.0.delta}}، ولـ {{ablation_preprocessing.3.model}} اتغير بـ {{f4:ablation_preprocessing.3.delta}}.
  على seed 42، الـ dev macro-F1 المسجّل أثناء التدريب زاد بـ {{f4:ablation_preprocessing.5.delta}} لكن الـ test macro-F1 قلّ (الفرق {{f4:ablation_preprocessing.4.delta}}). دي مقارنة على seed واحد. الموديل النهائي لـ A اتختار على dev من بين 3 seeds وهو seed 43.
  عشان نقيس تأثير التكرار، ثبّتنا عتبة كل نسخة وقارنّا التنبؤات المحفوظة على {{preprocessing_sensitivity.n_full}} جملة dev وعلى {{preprocessing_sensitivity.n_filtered}} بعد استبعاد المتكرر. الفرق في macro-F1 كان {{f6:preprocessing_sensitivity.delta.full}} وبقى {{f6:preprocessing_sensitivity.delta.filtered}}. اختيار الموديل الأصلي لسه مبني على dev كاملة.
* **مش بنشيل كلمات النفي** (لا، مش، ليس، غير، مو، ما) أبدا: "الغرفة مش نظيفة" من غير "مش" بتقلب المعنى. فيه assert في الكود.
* **ليه مفيش stemming ولا stopword removal للـ Transformers؟** لأن الـ WordPiece vocabulary اتعلم على نص عادي، والـ attention
  بيستخدم كلمات زي "بس" و"لكن" و"جدا" كـ context. والـ stemming كمان بيبوّظ الـ offsets بتاعة C.

### الـ baselines (section 5)
* **TF-IDF word 1-2 grams + char 2-5 grams + Linear SVM (One-vs-Rest):** الـ char n-grams بتمسك جذر الكلمة حتى لو
  عليها و/ب/ال، وبتستحمل اختلاف الإملاء في اللهجات. `class_weight="balanced"` عشان الـ imbalance، و `C` والـ threshold
  اتظبطوا على dev.
* النتيجة: Task A micro-F1 = {{comparison.A.SVM.test_micro_f1_34}}، Task B accuracy = {{comparison.B.SVM.test_accuracy}}
  و macro-F1 = {{comparison.B.SVM.test_macro_f1}}. الـ SVM قوي في الـ classes الكبيرة وضعيف جدا في neutral.

### الـ BiLSTM + attention (section 6)
* Embedding (200، بتتعلم من الصفر) -> BiLSTM (128 لكل اتجاه) -> attention pooling -> Linear.
* في Task B الـ attention query فيها **category embedding** (فكرة ATAE-LSTM): نفس الجملة بتبص على كلمات مختلفة حسب الجانب.
* استخدمنا الـ WordPiece بتاع AraBERT **بس عشان نقطّع الكلمات** (أقل OOV)، والـ vocabulary والـ embeddings اتعلموا من الصفر.
* النتيجة: Task A micro-F1 = {{comparison.A.BiLSTM.test_micro_f1_34}}، Task B macro-F1 = {{comparison.B.BiLSTM.test_macro_f1}}.
  أقل من الـ SVM: الداتا صغيرة (حوالي 4 آلاف جملة) والـ embeddings من الصفر، فالموديل ماعندوش معرفة مسبقة باللغة.
  ده بالظبط سبب إن الـ pre-training (Transformers) فرق.

### الـ Transformers (section 7)
* **AraBERTv0.2-base** (فصحى أساسا) و **MARBERTv2** (تويتر، لهجات كتير). جربنا الاتنين عشان الريفيوهات خليط.
* Task A: الجملة لوحدها -> `[CLS]` -> Linear(768 -> 34) + sigmoid. الـ loss: BCE بـ `pos_weight` (سالب/موجب لكل category)
  بحد أقصى 10، عشان category فيها 13 مثال متسيطرش على الـ gradient.
* Task B: **sentence pair** `[CLS] الجملة [SEP] وصف الجانب [SEP]` -> `[CLS]` -> Linear(768 -> 3). Weighted cross-entropy
  (neutral وزنه حوالي 5 أضعاف) لأن neutral {{int:data.semeval.train.neutral}} رأي بس من {{int:data.semeval.train.opinions}}.
* Task C: نفس الـ pair، و token classification (O/B/I) على توكنات الجملة بس. الـ labels من الـ character offsets.
* Recipe: max length 128، AdamW، lr 5e-5 لـ A و 3e-5 لـ B و C، warmup 10%، لحد 6 epochs، early stopping على dev، batch 16، fp16.
  الـ thresholds بتاعة A اتظبطت على dev (global الأول، وper-class بس لو الـ category عندها 20+ مثال موجب في dev).
* **الفايز على dev:** Task A = {{transformers.winner.A}}، Task B = {{transformers.winner.B}}، و Task C اتعمل بـ {{taskC.encoder}}.
* الفايز اتدرب بـ 3 seeds: Task A micro-F1 = {{transformers.seed_summary.A.test_micro_f1_34.mean}} ±
  {{transformers.seed_summary.A.test_micro_f1_34.std}}، Task B macro-F1 = {{transformers.seed_summary.B.test_macro_f1.mean}} ±
  {{transformers.seed_summary.B.test_macro_f1.std}}. الموديل التاني seed واحد بس (مكتوب في الجدول).

### الـ evaluation (section 8)
* الموديلات النهائية بعد ما اتحملت من الديسك تاني: Task A micro-F1 = {{final.taskA.34.micro_f1}} (34) و
  {{final.taskA.9.micro_f1}} (9)، macro-F1 = {{final.taskA.34.macro_f1}}. Task B accuracy = {{final.taskB.accuracy}}،
  macro-F1 = {{final.taskB.macro_f1}}، neutral F1 = {{final.taskB.per_class_f1.neutral}}. Task C exact F1 =
  {{final.taskC.exact.f1}}، partial = {{final.taskC.partial.f1}}.
* **End-to-end:** F1 على (جملة، جانب، polarity) بالـ aspects المتوقعة = {{e2e.34.f1}} (34) و {{e2e.9.f1}} (9). ده الرقم
  المهم في الحقيقة. من الـ gold triples اللي فاتتنا: {{int:e2e.propagation.missed_because_aspect_not_detected}} بسبب إن الجانب
  ماتكتشفش، و {{int:e2e.propagation.missed_because_wrong_polarity}} بسبب polarity غلط. يعني أغلب الغلط جاي من Task A.
* **Bootstrap 95% CI:** فرق Task A عن الـ SVM = {{bootstrap.A_gap_vs_svm.mean}} [{{bootstrap.A_gap_vs_svm.ci_low}}،
  {{bootstrap.A_gap_vs_svm.ci_high}}]، وفرق Task B macro-F1 = {{bootstrap.B_gap_vs_svm.mean}} [{{bootstrap.B_gap_vs_svm.ci_low}}،
  {{bootstrap.B_gap_vs_svm.ci_high}}]. لو الـ interval مافيهوش صفر يبقى التحسن مش صدفة.
* **External check على HARD:** Spearman بين رصيد المشاعر بتاع كل ريفيو وعدد النجوم = {{f2:corpus.hard_rating_check.spearman_rho}}
  على {{int:corpus.hard_rating_check.n_reviews}} ريفيو. validation ضعيف لأن النجوم نفسها noisy.
* **المقارنة بالأبحاث:** AraBERT aspect detection F1 67.3% (Ameur et al., ICAART 2023)، وpolarity accuracy 89.51%
  (Abdelgwad et al., arXiv 2107.13290) على split تاني 70/10/20. البروتوكولات مختلفة فدي مش مقارنة مباشرة.

### الـ RAG (section 9)
* **BM25** (كلمات بالظبط بعد normalization) + **dense** (`multilingual-e5-small` بالـ prefixes `query:` و `passage:`)،
  ودمجناهم بـ **Reciprocal Rank Fusion**: `1/(60 + rank)`. RRF مش محتاج نعمل calibration بين نوعين scores مختلفين.
* الفلاتر (فندق، جانب، polarity) من الـ SQLite قبل الترتيب.
* الـ evaluation البشري (P@5) محتاج إحنا نحكم: فيه judging sheet فاضي في `outputs/retrieval_judging_sheet.csv`.
  لحد ما نملاه، فيه proxy (ليه bias ناحية موديلاتنا): hybrid = {{retrieval.proxy_p5_model_labels.hybrid}}،
  BM25 = {{retrieval.proxy_p5_model_labels.bm25}}، dense = {{retrieval.proxy_p5_model_labels.dense}}.

### الـ agents (sections 10-11)
* **الـ LLM:** {{agent.llm}}، open-source، شغال local بـ 4-bit (NF4). مفيش أي API مدفوع. greedy decoding فالنتيجة بتتكرر.
* **الـ loop مكتوب بإيدينا** في Python عادي (مفيش LangChain): Planner -> Analyst (لحد 8 tool calls) -> Verifier.
* **Planner:** بيرجع JSON plan، أو بيقرر إن السؤال مش ممكن (trend، توقع، فندق مش موجود، خارج الموضوع) ويقول ليه.
* **Analyst:** بيختار الأدوات بالـ native tool calling بتاع Qwen، يشوف النتيجة، يكمل أو يقف.
* **Verifier طبقتين:** (أ) **كود** بيتأكد إن كل رقم في الإجابة موجود في نتايج الأدوات وإن كل `[R:id]` اترجع فعلا،
  (ب) الـ LLM بيتأكد إن الكلام نابع من الأدلة. لو فيه مشكلة، بيرجع feedback محدد للـ Analyst (مرتين بالكتير)، ولو لسه
  فيه مشكلة بيشيل الجمل اللي مش متأكد منها ويقول كده.
* **الأدوات:** read-only SQL إحنا كاتبينه (الـ LLM مبيكتبش SQL)، validation للـ arguments برسائل خطأ مفيدة،
  `priority_score` بمعادلة واضحة: `100 × (سلبي + 20·p) / (n + 20) × n / عدد الريفيوهات`.
* **نتايج الـ ablation على 30 مهمة:**

| | LLM من غير أدوات | Agent واحد بأدوات | النظام الكامل |
|---|---|---|---|
| task success | {{pct:agent.eval.no_tools.task_success}} | {{pct:agent.eval.single.task_success}} | {{pct:agent.eval.full.task_success}} |
| numeric accuracy | {{agent.eval.no_tools.numeric_accuracy}} | {{agent.eval.single.numeric_accuracy}} | {{agent.eval.full.numeric_accuracy}} |
| correct refusals | {{agent.eval.no_tools.correct_refusals}} | {{agent.eval.single.correct_refusals}} | {{agent.eval.full.correct_refusals}} |
| avg latency (s) | {{agent.eval.no_tools.avg_latency_s}} | {{agent.eval.single.avg_latency_s}} | {{agent.eval.full.avg_latency_s}} |
| citation validity | - | {{agent.eval.single.citation_validity}} | {{agent.eval.full.citation_validity}} |
| false refusals | {{agent.eval.no_tools.false_refusals}} | {{agent.eval.single.false_refusals}} | {{agent.eval.full.false_refusals}} |

* **قراءة الجدول بصراحة:** الأدوات هي اللي عملت الفرق الكبير (من {{pct:agent.eval.no_tools.task_success}} لـ
  {{pct:agent.eval.single.task_success}}). الـ Planner + Verifier زودوا لـ {{pct:agent.eval.full.task_success}} بس، لكن
  أهم مكسب إن الـ citations اللي في الإجابات بقت كلها حقيقية (validity {{agent.eval.full.citation_validity}} مقابل
  {{agent.eval.single.citation_validity}})، والـ numeric accuracy طلعت من {{agent.eval.single.numeric_accuracy}} لـ
  {{agent.eval.full.numeric_accuracy}}. **العيب:** الـ Planner ساعات بيرفض سؤال مقارنة ممكن يتجاوب (false refusals
  {{agent.eval.full.false_refusals}})، وعشان كده الـ comparison في النظام الكامل ({{agent.eval.full.success_comparison}})
  أقل من الـ single agent ({{agent.eval.single.success_comparison}}). ده موجود في الـ traces ومش مخبيينه.

* **Prompt injection test:** حطينا ريفيو فيه أمر للـ agent. الأمر وصل للـ agent: {{agent.injection_test.injected_text_reached_agent}}،
  والـ agent نفذه: {{agent.injection_test.agent_obeyed}}.

## 3. أسئلة متوقعة وإجاباتها (بأرقامنا الحقيقية)

1. **إيه الجديد في المشروع؟** مش classification عادي: ABSA كامل (A+B+C) على عربي ولهجات، متشغل على داتا حقيقية، وفوقه agents
   بيدّوا قرار للمدير بأرقام متحقق منها وأدلة. الـ LLM مش بيعمل الـ NLP؛ موديلاتنا هي اللي بتعمله.
2. **ليه مش chatbot؟** الإجابة جاية من موديلات إحنا دربناها + SQL + RAG، والـ LLM بس بيخطط ويكتب، وكل رقم بيتراجع بالكود.
3. **ليه 34 category وبعدين 9؟** الـ 34 عشان نقارن بالأبحاث، والـ 9 عشان المدير يفهم. القاعدة ثابتة: `*#PRICES` -> PRICE،
   `*#CLEANLINESS` -> CLEANLINESS، والباقي الـ entity. احتمال الجانب = أعلى احتمال بين الـ categories بتاعته.
4. **micro vs macro F1؟** micro كل قرار بنفس الوزن (بتسيطر عليه الـ categories الكبيرة)، macro كل category بنفس الوزن
   (بيكشف الصغيرة). عندنا micro {{final.taskA.34.micro_f1}} و macro {{final.taskA.34.macro_f1}} في Task A.
5. **ليه macro-F1 في Task A واطي؟** categories زي `ROOMS_AMENITIES#PRICES` فيها 13 مثال تدريب و 2 بس في الـ test.
6. **إزاي تعاملتوا مع الـ imbalance؟** `pos_weight` مقصوص عند 10 في A، class weights في B، thresholds على dev، و macro-F1 في التقرير.
7. **ليه الـ thresholds على dev مش 0.5؟** الـ sigmoid مع pos_weight بتتحرك، و 0.5 مش أحسن نقطة. اخترنا على dev عشان مفيش leakage.
8. **إيه الـ sentence pair وليه؟** `[CLS] جملة [SEP] وصف الجانب [SEP]`: الـ self-attention بيخلي كل كلمة تشوف الجانب، فنفس
   الجملة تاخد polarity مختلفة لكل جانب. البديل: موديل لكل جانب (34 موديل) أو كلاسيفاير واحد للجملة كلها (يضيع التفاصيل).
9. **ليه AraBERT و MARBERTv2؟** واحد فصحى وواحد لهجات. الفايز في A: {{transformers.winner.A}}، في B: {{transformers.winner.B}}.
10. **الـ seeds ليه؟** عشان نعرف التذبذب: std في A = {{transformers.seed_summary.A.test_micro_f1_34.std}}، في B =
    {{transformers.seed_summary.B.test_macro_f1.std}}.
11. **ليه الـ BiLSTM أضعف من الـ SVM؟** داتا صغيرة و embeddings من الصفر. الـ SVM بالـ char n-grams قوي في الحالة دي.
12. **إيه الـ attention في الـ BiLSTM؟** score لكل كلمة = `v·tanh(W[h_t; e_cat])`، softmax، مجموع موزون. بيخلينا نشوف الموديل بص فين.
13. **ليه pack_padded_sequence؟** عشان الـ LSTM الراجع (backward) ميبتديش من الـ padding.
14. **Task C ليه بالـ offsets؟** {{data.traps.targets_not_on_word_boundary_pct}}% من الـ targets لازقة في حروف. لو اشتغلنا بالكلمات
    كان الـ label هيبقى غلط. الـ tokenizer بيدي لكل token بدايته ونهايته في النص، فنقارنها بالـ span.
15. **exact vs partial F1 في C؟** exact لازم الحدود بالظبط ({{final.taskC.exact.f1}})، partial يكفي تداخل ({{final.taskC.partial.f1}}).
    الفرق غالبا "و" أو "ال" زيادة أو ناقصة.
16. **إيه الـ end-to-end F1 وليه أقل؟** لازم الجانب يتكشف صح والـ polarity صح. = {{e2e.9.f1}} على 9 جوانب. الغلط بيتجمع.
17. **الـ conflicting pairs؟** شلناها من تدريب B، وسبناها في الـ test فبتتحسب علينا: الموديل يدي إجابة واحدة والـ gold فيه اتنين.
18. **إزاي اتأكدتوا إن مفيش leakage؟** split بالـ review id، شيلنا الـ 5 جمل المتكررة، والـ test اتلمس مرة لكل موديل نهائي.
19. **الـ bootstrap بيقول إيه؟** فرق Task A عن الـ SVM بين {{bootstrap.A_gap_vs_svm.ci_low}} و {{bootstrap.A_gap_vs_svm.ci_high}}.
20. **الـ preprocessing ablation طلع إيه؟** في 8.5، فرق الـ test micro-F1 لـ AraBERT في Task A كان {{f4:ablation_preprocessing.3.delta}}. التطبيع الأقوى مفيش دليل إنه أفضل في كل الحالات.
    التوحيد الكتير بيشيل معلومة الـ Transformer اتدرب عليها.
21. **ليه max length 128؟** الجمل قصيرة (الـ percentiles مطبوعة في section 3)، و 128 sub-word token بتغطي أغلبها وأسرع ومناسبة لـ 6 GB GPU.
22. **ليه fp16؟** نص الذاكرة وأسرع على الـ GPU، والأوزان المحفوظة fp16 (حجم أصغر).
23. **إزاي بتختاروا الـ epoch؟** early stopping على dev (patience 2)، وبنحفظ أحسن state.
24. **ليه lr مختلف لـ A؟** بـ 3e-5 الـ dev macro-F1 كان لسه طالع عند آخر epoch، فرفعناه لـ 5e-5 (القرار على dev، والـ log موجود).
25. **الـ error analysis طلع إيه؟** العينة فيها {{error_analysis.n_labelled}} خطأ من {{error_analysis.n_sentences}} جملة، منهم 60 رأي في B و30 قرار تصنيف في A. النسب بتوصف العينة بس.
    في الجملة 373:0، «الخدمة» و«طقم الريسيبشن» رأيين مختلفين بنفس الفئة والتنبؤ. بنفرق بينهم برقم الرأي في ملف الاختبار. بعد المراجعة بمساعدة الذكاء الاصطناعي، عدّلنا تفسير 23 حالة وسيبنا 23 من الحالات اللي اتحددت للمراجعة زي ما هي. لسه محتاجين تأكيد بشري. تصنيفات الاختبار ودرجات الموديلات ما اتغيرتش.
26. **HARD ليه unbalanced؟** الـ balanced متلعب فيه ومفيهوش 3 نجوم، فالنسب منه غلط للمدير.
27. **ليه شلتوا عنوان الريفيو؟** "استثنائي." بيعكس التقييم مش جانب معين، ولو دخل الموديل هيحسب إيجابي على جانب مش موجود.
28. **ليه Spearman مع النجوم ضعيف نسبيا ({{f2:corpus.hard_rating_check.spearman_rho}})؟** النجوم noisy، والريفيو الإيجابي
    ممكن يشتكي من حاجة. عشان كده سميناه weak validation.
29. **إزاي الـ hybrid retrieval بيشتغل؟** BM25 ترتيب، dense ترتيب، كل جملة تاخد `1/(60+rank)` من كل واحد ونجمع.
30. **ليه e5 بالـ prefixes؟** الموديل اتدرب كده: `query:` للسؤال و `passage:` للنص. من غيرهم الجودة بتقل.
31. **ليه NumPy مش FAISS؟** حوالي {{int:corpus.counts.sentences}} جملة × 384 بعد، الضرب المباشر سريع كفاية وأبسط.
32. **إيه اللي بيمنع الـ LLM إنه يألف أرقام؟** الـ Verifier بالكود: أي رقم مش موجود في نتايج الأدوات بيترفض ويرجع للـ Analyst، ولو فضل يتشال.
33. **إيه اللي بيمنع prompt injection؟** النص بين `<review>` tags، والـ prompt بيقول إنه داتا، وأي رقم مزيف بيتمسك. الاختبار: agent_obeyed = {{agent.injection_test.agent_obeyed}}.
34. **الـ agent بيرفض إمتى؟** trends (مفيش تواريخ)، توقعات، أسعار بالفلوس، بيانات شخصية، فنادق مش عندنا، أسئلة برا الموضوع.
    Correct refusals للنظام الكامل: {{agent.eval.full.correct_refusals}}.
35. **الـ ablation بيثبت إيه؟** الـ LLM لوحده نجح في {{pct:agent.eval.no_tools.task_success}}، الـ agent بأدوات {{pct:agent.eval.single.task_success}}،
    والنظام الكامل {{pct:agent.eval.full.task_success}}. يعني الأدوات هي الفرق الأكبر؛ الـ Verifier فايدته الأساسية إن مفيش citation مزيفة، والـ Planner بيرفض زيادة عن اللزوم في المقارنات.
36. **ليه Qwen3-4B؟** open-source، بيدعم tool calling native، ويشتغل 4-bit على 6 GB. أكبر منه مش هيدخل الـ GPU مع موديلاتنا.
37. **الـ priority_score إزاي؟** `100 × (سلبي + 20·p) / (n + 20) × n / عدد الريفيوهات` = عدد الشكاوى المتوقع لكل 100 ريفيو.
    الـ 20 بتشد الجوانب اللي عيّنتها صغيرة ناحية المتوسط (empirical Bayes)، فجانب فيه 3 آراء كلها سلبية ميطلعش الأول.
38. **ليه الـ HOTEL العام مش في الترتيب؟** "الفندق عموما" مش حاجة المدير يقدر يصلحها؛ بنعرضه بس مش بنرتبه.
39. **إيه حدود المشروع؟** الأرقام predictions فيها غلط (end-to-end F1 = {{e2e.9.f1}})، مفيش تواريخ، الداتا 2016، الـ LLM صغير،
    والـ challenge set المصري لسه بنكمله.
40. **لو عندكم وقت زيادة هتعملوا إيه؟** نكمل الـ challenge set المصري ونعمل fine-tuning على لهجات، نحكم الـ retrieval بإيدينا،
    ونجرب LLM أكبر لما يبقى فيه GPU أكبر.

## 4. أوامر مهمة وقت المناقشة

* الـ app: `python app/app.py` (أو `--no-llm` لو الـ GPU مش فاضي).
* أي رقم: `outputs/metrics.json`. أي trace للـ agent: `outputs/traces/`.

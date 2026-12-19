# Demo video script (4-5 minutes)

The local ZIP contains a separate silent, captioned replay of saved results. These directions are
for an optional live team recording. When demonstrating a fresh prediction, describe the labels
actually shown. Section 12 contains the saved outputs used to check the examples below.

Record the screen at 1080p and use a headset microphone. Before recording, start the app with
`python app/app.py` and wait for "Running on local URL". If the GPU is busy or the LLM is slow, use the
**saved runs** in tab 3, which are clearly labelled as saved in the UI, and say so on camera.
Narration is in Egyptian Arabic. Speakers follow the split in notebook section 14.

## Check the numbers before presenting

For Dar Al Naeem cleanliness, count the model-labelled opinions in SQLite. There are 93 negative,
10 positive and 1 mixed out of 104. A concise answer in Egyptian Arabic is

> من ١٠٤ آراء عن النظافة في فندق دار النعيم، الموديل صنّف ٩٣ رأي سلبي (٨٩٫٤٪)، و١٠ إيجابي (٩٫٦٪)، ورأي واحد مختلط (١٪). دي آراء، وممكن نزيل واحد يكون له أكتر من رأي.

In a separate two-question CPU check with Qwen3-4B-Instruct-2507 (Q4_K_M, llama.cpp), the agent
correctly declined a year-over-year comparison and returned 89.4% for the negative share. All four
quotes matched the reviews. The verifier accepted two misleading descriptions in the answer.
The 9.6% share is **positive**. The nine-aspect end-to-end score is **F1 = {{f4:e2e.9.f1}}**.
Sentiment accuracy given gold aspects is **{{f4:final.taskB.accuracy}}**. Check the meaning of
each figure against the tool output even after a verifier pass. This CPU check used a different
inference backend from the 30-task evaluation and leaves those scores unchanged.

## Recording sequence

| # | Time | On screen | Narration (Egyptian Arabic) | Speaker |
|---|---|---|---|---|
| 1 | 0:00-0:30 | Title slide or notebook section 1 | "التقييم بالنجوم مش بيقول السبب. فندق 3 نجوم ممكن موقعه ممتاز وأوضه وحشة. إحنا عملنا سيستم بيقرا ريفيوهات الفنادق بالعربي، فصحى وعامية، ويطلع كل جانب اتكلموا عنه، رأيهم فيه إيه، والكلمة بالظبط اللي اشتكوا منها. وفوقه فريق agents بيجاوب مدير الفندق." | Member 3 (Hassan) |
| 2 | 0:30-1:00 | Notebook 3.5 + 3.3 (EDA figure, traps table) | "الداتا: SemEval-2016 فنادق عربي، {{int:data.semeval.train.sentences}} جملة تدريب و {{int:data.semeval.test.sentences}} جملة test، 34 category. الداتا imbalanced جدا، وفيها مشاكل زي الـ targets اللي لازقة في حروف زي الواو والباء، فاشتغلنا بالـ character offsets." | Member 3 (Hassan) |
| 3 | 1:00-1:45 | In حلل ريفيو paste `الفطار حلو جدا والموقع ممتاز قريب من كل حاجة، بس السعر غالي شوية`. Compare with the first saved example in section 12. | "هنا الموديل لقط الفطار والموقع كإيجابي، والسعر كسلبي، وحدد الكلمات اللي اتقال عليها الرأي. بس في مثال الأوضة والتكييف، فهم إن فيه مشكلة في التكييف وفاته مدح النظافة، وحط الريسبشن مع تجهيزات الغرفة. ده مثال على إن الخطأ في تحديد الجانب بيأثر على النتيجة النهائية." | Member 2 (Nour) |
| 4 | 1:45-2:20 | App tab "لوحة الفندق": choose فندق دار النعيم | "دي لوحة الفندق من {{int:corpus.counts.reviews}} ريفيو حقيقي من HARD. الأخضر نسبة الإيجابي والأحمر السلبي، وجنب كل جانب عدد الآراء n. تحت: ترتيب الأولويات بمعادلة واضحة: حجم الكلام عن الجانب × نسبة السلبية مع تصحيح للعينات الصغيرة، وأكتر الشكاوى وأمثلة من كلام النزلاء." | Member 1 (Youssef) |
| 5 | 2:20-3:30 | App tab "اسأل الوكيل": ask `ليه نزلاء فندق دار النعيم زعلانين وأصلح إيه الأول؟`, open the trace | "هنا الـ agents. الـ Planner عمل خطة، الـ Analyst اختار الأدوات بنفسه: priority_score وبعدين top_complaints للجانب رقم 1 عشان يجيب أدلة، والـ Verifier اتأكد إن كل رقم في الإجابة موجود في نتايج الأدوات وإن كل ريفيو متستشهد بيه اترجع فعلا. الأرقام كلها من الأدوات، مش من دماغ الـ LLM، والـ LLM نفسه Qwen 4B شغال local من غير أي API مدفوع." | Member 1 (Youssef) |
| 6 | 3:30-3:55 | Same tab: ask `هل النظافة في فندق دار النعيم اتحسنت الشهر ده مقارنة بالسنة اللي فاتت؟` | "سؤال عن trend. الداتا مفيهاش تواريخ، فالـ Planner رفض وقال السبب بدل ما يألف إجابة." | Member 1 (Youssef) |
| 7 | 3:55-4:40 | Notebook 8.6 comparison table + 8.3 end-to-end + 11 ablation chart | "النتايج: أحسن موديل لـ Task A هو {{transformers.winner.A}} بـ micro-F1 {{final.taskA.34.micro_f1}} على 34 category، والـ SVM كان {{comparison.A.SVM.test_micro_f1_34}}. Task B: accuracy {{final.taskB.accuracy}} و macro-F1 {{final.taskB.macro_f1}} على كل الـ {{int:data.semeval.test.opinions}} رأي. الـ end-to-end F1 على 9 جوانب {{e2e.9.f1}}، ودي أصدق نمرة لأنها بتجمع غلط الخطوتين. في الـ agents: النظام الكامل نجح في {{pct:agent.eval.full.task_success}} من 30 مهمة، مقابل {{pct:agent.eval.no_tools.task_success}} للـ LLM لوحده من غير أدوات." | Member 2 (Nour) |
| 8 | 4:40-5:00 | Notebook section 13 | "حدودنا: الأرقام predictions فيها نسبة غلط بنقولها في كل تقرير، ومفيش تواريخ، والـ challenge set المصري لسه هنكمله. شكرا." | Member 3 (Hassan) |

Checklist before upload: the video shows the analyser, dashboard, an agent run with its trace, one refusal and the
results table. Length 4-5 minutes. Upload as MP4.

# Arabic hotel reviews · Error analysis

**Section 8.7 · 46 flagged cases reviewed · 23 groups revised, 23 retained**

[23 revisions](#revisions) · [23 retained cases](#retained-cases) · [Review sheet](data/error_analysis_review.csv) · [Reproduction notes](docs/HASSAN_VALIDATION.md)

The [working labels](data/error_analysis_labels.csv) now use the revised explanations. The SemEval reference annotations, model predictions and reported scores remain unchanged. The explanations are AI-assisted and have not received human sign-off.

## What the sample shows

The two tasks count different things. Task A checks whether a category appears in a sentence. Task B predicts sentiment for a sentence and category, so two targets with different reference polarities can receive the same prediction. That explains several apparent annotation problems, including the two service mentions in case 03.

| Task | All test errors | Sampled | Flagged | Revisions |
|---|---:|---:|---:|---:|
| A · Aspect detection | 1,739 | 30 | 13 | 8 |
| B · Sentiment | 282 | 60 | 33 | 15 |

The 90 sampled errors span 85 sentences. Task A includes 10 missed and 20 extra categories. Sampling used seed 42 and separate quotas for the two tasks. The proportions below describe the sample only. The remaining 44 cases kept their groups. All 90 cases are in the review sheet.

| Error group | Original count | Revised count | Change |
|---|---:|---:|---:|
| Annotation noise | 24 | 18 | -6 |
| Dialect | 2 | 2 | 0 |
| Implicit aspect | 8 | 3 | -5 |
| Mixed sentiment | 17 | 21 | +4 |
| Negation | 4 | 5 | +1 |
| Other | 35 | 41 | +6 |
| **Total** | **90** | **90** | **0** |

Nine of the 24 cases initially labelled annotation noise have another plausible explanation. Three other cases warrant a closer look at the reference annotation. Even where the wording strongly suggests a mismatch, the gold label stays in place for evaluation.

## How to read a case

- **Gold** is the dataset reference. **Model** is the final prediction. **Confidence** refers to the assigned error group.
- **Mixed sentiment** includes competing judgments across targets, even when one is neutral. **Implicit aspect** requires an unexpressed gold target. **Other** includes category disagreements, indirect opinions about named targets and list structure.
- The Arabic excerpt comes from the [test sentences](data/semeval_parsed/test_sentences.csv). Expand a case for the full text and its [gold opinions](data/semeval_parsed/test_opinions.csv). Bold text in the full sentence marks the scored target when one exists. Offsets use the original text with an exclusive end.
- Case numbers 01–23 cover revisions and 24–46 cover retained explanations. CSV data rows start at 1 after the header. Use the unique `case_id` when joining files. In Task B, `op` gives the one-based opinion position in the test XML.
- The [review sheet](data/error_analysis_review.csv) preserves the initial flag and original group. `ai_revised` and `ai_retained` describe the AI audit. Only Hassan should fill `hassan_group` and `hassan_note`. The [HARD review](docs/HASSAN_VALIDATION.md#hard-corpus-audit) is separate.

## Revisions

### 01 · Two location labels

**Other → mixed sentiment** · Medium confidence

Task B · `LOCATION#GENERAL` · Gold **positive** · Model **neutral**

<p dir="rtl" lang="ar">الفندق موقع جيد و النظافة المكان ممتاز</p>

The earlier الفندق is neutral and المكان is positive in the same location category. The model gives both mentions the same neutral answer. I’d group this as competing labels, although the wording itself sounds positive. The link between المكان and cleanliness makes the gold category worth discussing.

<details>
<summary>Full Arabic text and reference opinions · sentence 1536:0 · CSV row 7</summary>

<p dir="rtl" lang="ar">منتجع وردة الصحراء أنا ذهب الى هذا الفندق من الفترة 17-11-2014 الى 21-11-2014 الفندق موقع جيد و النظافة <strong>المكان</strong> ممتاز و الانيميشن شباب ممتاز و حمامات السباحة رائع و الاكوبارك ايضا ...</p>

Gold target <bdi>المكان</bdi> at `[104, 110)`. Case ID `B|1536:0|LOCATION#GENERAL|op732`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 731 | الفندق | `LOCATION#GENERAL` | neutral |
| **732** | المكان | `LOCATION#GENERAL` | positive |
| 733 | حمامات السباحة | `ROOMS_AMENITIES#GENERAL` | positive |

</details>

### 02 · The wrong phrase was cited

**Mixed sentiment → other** · High confidence

Task B · `ROOMS#DESIGN_FEATURES` · Gold **positive** · Model **neutral**

<p dir="rtl" lang="ar">الحمام كبير والشرفة جميلة</p>

The earlier contrast بسيطة وعادية ولكن جميلة describes the rooms. The scored target is الحمام. Its only size cue is كبير, which the annotator treated as praise. The neutral prediction may reflect a descriptive reading of size.

<details>
<summary>Full Arabic text and reference opinions · sentence 340:1 · CSV row 8</summary>

<p dir="rtl" lang="ar">كان الفندق نظيفًا وفريق العمل ودودًا وساعة سعيدة جيدة .... كانت منطقة حمام السباحة لطيفة وهادئة .... الغرف بسيطة وعادية ولكن جميلة ونظيفة ... <strong>الحمام</strong> كبير والشرفة جميلة تطل على البحر....</p>

Gold target <bdi>الحمام</bdi> at `[142, 148)`. Case ID `B|340:1|ROOMS#DESIGN_FEATURES|op151`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 147 | الفندق | `HOTEL#CLEANLINESS` | positive |
| 148 | فريق العمل | `SERVICE#GENERAL` | positive |
| 149 | حمام السباحة | `FACILITIES#GENERAL` | positive |
| 150 | الغرف | `ROOMS#CLEANLINESS` | positive |
| **151** | الحمام | `ROOMS#DESIGN_FEATURES` | positive |
| 152 | الشرفة | `ROOMS_AMENITIES#GENERAL` | positive |

</details>

### 03 · Different services

**Annotation noise → mixed sentiment** · High confidence

Task B · `SERVICE#GENERAL` · Gold **neutral** · Model **positive**

<p dir="rtl" lang="ar">الخدمة فيه رائعة أحببته جدا النظافة ممتازة وخدمة الغرف فيه يومية</p>

الخدمة فيه رائعة praises general service. The actual target خدمة الغرف is described as يومية, a frequency. Both mentions share a category, so the same positive prediction fits the first and misses the second. The neutral label has a defensible reading.

<details>
<summary>Full Arabic text and reference opinions · sentence 1642:0 · CSV row 13</summary>

<p dir="rtl" lang="ar">فندق رائع جدا فندق جميل جدا جوه رومنسي وهادئ الخدمة فيه رائعة أحببته جدا النظافة ممتازة و<strong>خدمة الغرف</strong> فيه يومية كل العاملين فيه دائما مبتسمين موقعه قريب على المناطق الجيدة في اسطنبول مثل الأسواق ومحطة المترو ومحطة الترامواي لن تجد أي مشكل في هذا الفندق فعلا أحببته أكثر ما أحببت فندق 5 نجوم لأنه بسيط ويحسسك براحة</p>

Gold target <bdi>خدمة الغرف</bdi> at `[89, 99)`. Case ID `B|1642:0|SERVICE#GENERAL|op2404`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 2401 | فندق | `HOTEL#GENERAL` | positive |
| 2402 | فندق | `HOTEL#GENERAL` | positive |
| 2403 | الخدمة | `SERVICE#GENERAL` | positive |
| **2404** | خدمة الغرف | `SERVICE#GENERAL` | neutral |
| 2405 | العاملين | `SERVICE#GENERAL` | positive |

</details>

### 04 · Price versus the booking problem

**Annotation noise → mixed sentiment** · Medium confidence

Task B · `ROOMS#PRICES` · Gold **positive** · Model **negative**

<p dir="rtl" lang="ar">لم يعطنا الفندق نوعية الغرف التى قمنا بحجزها ولكن تم تخصيص غرف ذات سعر أقل</p>

The customer objects to receiving a different room type. The lower price can separately be favourable. I lean toward competing judgments because the complaint concerns the booking. A lower rate alone does not prove the guest was happy, so the positive price label is debatable.

<details>
<summary>Full Arabic text and reference opinions · sentence 1961:1 · CSV row 20</summary>

<p dir="rtl" lang="ar">لم يعطنا الفندق نوعية ال<strong>غرف</strong> التى قمنا بحجزها ولكن تم تخصيص غرف ذات سعر أقل.</p>

Gold target <bdi>غرف</bdi> at `[24, 27)`. Case ID `B|1961:1|ROOMS#PRICES|op2364`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 2363 | الفندق | `HOTEL#MISCELLANEOUS` | negative |
| **2364** | غرف | `ROOMS#PRICES` | positive |

</details>

### 05 · A list heading supplies the judgment

**Implicit aspect → other** · High confidence

Task B · `ROOMS_AMENITIES#MISCELLANEOUS` · Gold **negative** · Model **neutral**

<p dir="rtl" lang="ar">السلبيات - حجم الغرفة، النظافة، جودة التكييف</p>

The reviewer names التكييف explicitly. السلبيات makes the whole list negative, including جودة التكييف. The key difficulty is applying the heading to the items underneath it.

<details>
<summary>Full Arabic text and reference opinions · sentence 422:0 · CSV row 25</summary>

<p dir="rtl" lang="ar">تجربة سيئة الإيجابيات-- علي أن أعصر تفكيري...ربما الموقع فقط. السلبيات - حجم الغرفة، النظافة، جودة <strong>التكييف</strong>،</p>

Gold target <bdi>التكييف</bdi> at `[99, 106)`. Case ID `B|422:0|ROOMS_AMENITIES#MISCELLANEOUS|op2587`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 2584 | الموقع | `LOCATION#GENERAL` | positive |
| 2585 | الغرفة | `ROOMS#DESIGN_FEATURES` | negative |
| 2586 | النظافة | `ROOMS#CLEANLINESS` | negative |
| **2587** | التكييف | `ROOMS_AMENITIES#MISCELLANEOUS` | negative |

</details>

### 06 · The negative label needs checking

**Other → annotation noise** · Medium confidence

Task B · `SERVICE#GENERAL` · Gold **negative** · Model **positive**

<p dir="rtl" lang="ar">احترم طاقم الفندق كثيرا خاصة عمال الفندق</p>

احترم طاقم الفندق كثيرا expresses respect. Refusing tips until the guest insists can be praise for the staff. The earlier note assumes sarcasm without a clear signal. I’d flag the negative label as questionable and leave open the possibility of irony.

<details>
<summary>Full Arabic text and reference opinions · sentence 815:2 · CSV row 38</summary>

<p dir="rtl" lang="ar">احترم <strong>طاقم الفندق</strong> كثيرا خاصة عمال الفندق كلما قدمت اكرامية يرفضون استلامها الا بعد الحاح</p>

Gold target <bdi>طاقم الفندق</bdi> at `[6, 17)`. Case ID `B|815:2|SERVICE#GENERAL|op1118`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| **1118** | طاقم الفندق | `SERVICE#GENERAL` | negative |
| 1119 | عمال الفندق | `SERVICE#GENERAL` | negative |

</details>

### 07 · Indirect criticism of a named target

**Implicit aspect → other** · High confidence

Task B · `HOTEL#GENERAL` · Gold **negative** · Model **neutral**

<p dir="rtl" lang="ar">تتم إدارته لراحة الملاك ويستهدف تحقيق الربح فقط</p>

The XML identifies إدارته as the target. Prioritising the owners’ comfort and profit implies criticism. The negative attitude is indirect, while management is explicitly mentioned.

<details>
<summary>Full Arabic text and reference opinions · sentence 2164:0 · CSV row 39</summary>

<p dir="rtl" lang="ar">فندق تتم <strong>إدارته</strong> لراحة الملاك ويستهدف تحقيق الربح فقط.</p>

Gold target <bdi>إدارته</bdi> at `[9, 15)`. Case ID `B|2164:0|HOTEL#GENERAL|op307`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| **307** | إدارته | `HOTEL#GENERAL` | negative |
| 308 | NULL | `HOTEL#PRICES` | negative |

</details>

### 08 · Two mentions of the hotel

**Annotation noise → mixed sentiment** · High confidence

Task B · `HOTEL#GENERAL` · Gold **neutral** · Model **positive**

<p dir="rtl" lang="ar">هذا الفندق قدم لنا كل وسائل الراحة اللازمة للإقامة الجيدة</p>

The opening فندق رائع is already labelled positive. The scored mention is the second الفندق, in a description of the amenities provided. It is labelled neutral. The previous note used the first mention to challenge the second.

<details>
<summary>Full Arabic text and reference opinions · sentence 567:0 · CSV row 41</summary>

<p dir="rtl" lang="ar">فندق رائع في ميدان كونوت  على الرغم من أننا كنا هناك لليلة واحدة فقط، هذا <strong>الفندق</strong> قدم لنا كل وسائل الراحة اللازمة للإقامة الجيدة. أعجبتني الصالة واللوبي كثيرا.</p>

Gold target <bdi>الفندق</bdi> at `[74, 80)`. Case ID `B|567:0|HOTEL#GENERAL|op277`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 276 | فندق | `HOTEL#GENERAL` | positive |
| **277** | الفندق | `HOTEL#GENERAL` | neutral |
| 278 | الصالة واللوبي | `FACILITIES#GENERAL` | positive |

</details>

### 09 · Cleanliness inferred from a clue

**Other → implicit aspect** · High confidence

Task B · `ROOMS#CLEANLINESS` · Gold **positive** · Model **negative**

<p dir="rtl" lang="ar">أرضيتهم الجميلة اللامعة</p>

The official room-cleanliness target is NULL. أرضيتهم الجميلة اللامعة suggests a clean floor, while the illness story contains negative language. Inferring cleanliness from that clue is the central difficulty.

<details>
<summary>Full Arabic text and reference opinions · sentence 1681:2 · CSV row 44</summary>

<p dir="rtl" lang="ar">ملابس مغسولة ومجففة ومكوية تجهز بالليل لخمسة منا. ابني كان مريضاً وكانوا ممتازين (بعدما تقيأ على أرضيتهم الجميلة اللامعة).</p>

The reference has an implicit target (`NULL`). Case ID `B|1681:2|ROOMS#CLEANLINESS|op2076`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| **2076** | NULL | `ROOMS#CLEANLINESS` | positive |

</details>

### 10 · One category with two gold labels

**Other → mixed sentiment** · High confidence

Task B · `SERVICE#GENERAL` · Gold **positive** · Model **neutral**

<p dir="rtl" lang="ar">يقدم خدمات جيدة، طاقم العاملين رائع للغاية</p>

The staff are explicitly praised in طاقم العاملين رائع للغاية. The earlier خدمات is labelled neutral under the same service category. One neutral prediction cannot match both. The phrase خدمات جيدة also sounds positive, so the earlier annotation is worth checking.

<details>
<summary>Full Arabic text and reference opinions · sentence 678:0 · CSV row 45</summary>

<p dir="rtl" lang="ar">فندق جيد هذا الفندق يقدم خدمات جيدة، <strong>طاقم العاملين</strong> رائع للغاية. من الممكن أن تحصل على البيرة أو المشروبات في بار زوربا و الملهى الليلي. و الموسيقى موجودة في كلاً منهما. و المتاجر موجودة في الجوار حول الفندق. متجر لولو على بعد 300 متر من الفندق. أو يمكنك أن تستقل سيارة الأجرة إلى مركز سيتي حيث يتواجد متجر كارفور و المحلات التجارية الأخرى.</p>

Gold target <bdi>طاقم العاملين</bdi> at `[37, 50)`. Case ID `B|678:0|SERVICE#GENERAL|op1500`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 1497 | فندق | `HOTEL#GENERAL` | neutral |
| 1498 | الفندق | `HOTEL#GENERAL` | neutral |
| 1499 | خدمات | `SERVICE#GENERAL` | neutral |
| **1500** | طاقم العاملين | `SERVICE#GENERAL` | positive |

</details>

### 11 · Availability versus praise

**Annotation noise → mixed sentiment** · High confidence

Task B · `SERVICE#GENERAL` · Gold **neutral** · Model **positive**

<p dir="rtl" lang="ar">بالنسبة للمطعم طبخ مميز والخدمات متوفرة</p>

The first mention للخدمات المميزة is positive. The scored one is الخدمات in والخدمات متوفرة, which says services are available. The neutral label is plausible there. A single category prediction mixes these judgments.

<details>
<summary>Full Arabic text and reference opinions · sentence 51:0 · CSV row 51</summary>

<p dir="rtl" lang="ar">فندق راقي مدة إقامتي داخل الفندق كانت ثلاث أيام كفيله بلفت نظري للخدمات المميزة والاستقبال الجيد بالنسبة للمطعم طبخ مميز و<strong>الخدمات</strong> متوفرة ويكفي انه علي الشاطئ بس ياليت يهتمو بالجلسات علي البحر وان شاء الله عن قريب اجدد فيه الذكريات مرة أخرى</p>

Gold target <bdi>الخدمات</bdi> at `[122, 129)`. Case ID `B|51:0|SERVICE#GENERAL|op118`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 114 | فندق | `HOTEL#GENERAL` | positive |
| 115 | خدمات | `SERVICE#GENERAL` | positive |
| 116 | الاستقبال | `SERVICE#GENERAL` | neutral |
| 117 | طبخ | `FOOD_DRINKS#QUALITY` | positive |
| **118** | الخدمات | `SERVICE#GENERAL` | neutral |
| 119 | الشاطئ | `LOCATION#GENERAL` | positive |

</details>

### 12 · Possible target alignment problem

**Mixed sentiment → annotation noise** · Medium confidence

Task B · `HOTEL#GENERAL` · Gold **positive** · Model **neutral**

<p dir="rtl" lang="ar">لا توجد ثلاجات هناك في جانب الفندق</p>

قضيت وقتًا جيدا supports a positive overall stay. The gold positive hotel opinion points to ثلاجات inside لا توجد ثلاجات. The span and category look misaligned. This deserves checking even though the sentence contains several opinions.

<details>
<summary>Full Arabic text and reference opinions · sentence 1280:1 · CSV row 52</summary>

<p dir="rtl" lang="ar">ذهبت الى 1830 ولم أكن أتوقع الكثير بسبب المشاركات التي قرأتها قبل مغادرتنا. قضيت وقتًا جيدا ولكن أوصي بالذهاب بنظام الإقامة المجهزة بدلاً من المبيت والإفطار حيث لا توجد <strong>ثلاجات</strong> هناك في جانب الفندق ولكن كانت تتوافر في الشقق والغرف الأكبر.</p>

Gold target <bdi>ثلاجات</bdi> at `[169, 175)`. Case ID `B|1280:1|HOTEL#GENERAL|op682`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| **682** | ثلاجات | `HOTEL#GENERAL` | positive |
| 683 | NULL | `ROOMS_AMENITIES#GENERAL` | negative |

</details>

### 13 · Availability versus room quality

**Annotation noise → mixed sentiment** · High confidence

Task B · `ROOMS#GENERAL` · Gold **positive** · Model **neutral**

<p dir="rtl" lang="ar">جيدٌ من حيث توفر الغرفة مبكرًا لكن الغرف كانت متوسطة المستوى</p>

The scored singular الغرفة refers to getting the room early, introduced by جيدٌ. The later plural الغرف gets an average quality judgment under a different category. The first note incorrectly used the second phrase as evidence against the positive label.

<details>
<summary>Full Arabic text and reference opinions · sentence 2197:2 · CSV row 53</summary>

<p dir="rtl" lang="ar">جيدٌ من حيث توفر <strong>الغرفة</strong> مبكرًا لكن الغرف كانت متوسطة المستوى.</p>

Gold target <bdi>الغرفة</bdi> at `[17, 23)`. Case ID `B|2197:2|ROOMS#GENERAL|op2264`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| **2264** | الغرفة | `ROOMS#GENERAL` | positive |
| 2265 | الغرف | `ROOMS#QUALITY` | neutral |

</details>

### 14 · Breakfast versus the lounge buffet

**Mixed sentiment → annotation noise** · High confidence

Task B · `FOOD_DRINKS#QUALITY` · Gold **negative** · Model **positive**

<p dir="rtl" lang="ar">الإفطار كان ممتاز و منوع</p>

الإفطار كان ممتاز و منوع explicitly praises breakfast. The later ضعيف جدا criticises the business-lounge buffet. Both are marked negative. The breakfast label itself appears inconsistent with its own phrase, even after separating the two targets.

<details>
<summary>Full Arabic text and reference opinions · sentence 738:2 · CSV row 55</summary>

<p dir="rtl" lang="ar">و <strong>الإفطار</strong> كان ممتاز و منوع و لكن قدرات الفندق أكبر بكثير و البوفيه في جناح رجال الأعمال ضعيف جدا</p>

Gold target <bdi>الإفطار</bdi> at `[2, 9)`. Case ID `B|738:2|FOOD_DRINKS#QUALITY|op581`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| **581** | الإفطار | `FOOD_DRINKS#QUALITY` | negative |
| 582 | البوفيه | `FOOD_DRINKS#QUALITY` | negative |

</details>

### 15 · An explicit living area

**Implicit aspect → other** · Medium confidence

Task B · `ROOMS#GENERAL` · Gold **positive** · Model **neutral**

<p dir="rtl" lang="ar">مطبخ منفصل ومكان للمعيشة وشرفة</p>

The gold target مكان appears in مكان للمعيشة. The list says that a living area is available. A reader can take this as a benefit or a neutral inventory. The ambiguity is the sentiment attached to an explicit mention.

<details>
<summary>Full Arabic text and reference opinions · sentence 1277:2 · CSV row 59</summary>

<p dir="rtl" lang="ar">كما كان متوافر مطبخ منفصل و<strong>مكان</strong> للمعيشة وشرفة ومكواة وموقد وغسالة ملابس.</p>

Gold target <bdi>مكان</bdi> at `[27, 31)`. Case ID `B|1277:2|ROOMS#GENERAL|op1821`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 1820 | مطبخ | `FACILITIES#GENERAL` | positive |
| **1821** | مكان | `ROOMS#GENERAL` | positive |
| 1822 | شرفة | `ROOMS_AMENITIES#GENERAL` | positive |
| 1823 | مكواة | `ROOMS_AMENITIES#GENERAL` | positive |
| 1824 | موقد | `ROOMS_AMENITIES#GENERAL` | positive |
| 1825 | غسالة | `ROOMS_AMENITIES#GENERAL` | positive |

</details>

### 16 · The quality cue is present

**Implicit aspect → other** · High confidence

Task A · `HOTEL#QUALITY` · Gold **present** · Model **absent**

<p dir="rtl" lang="ar">إقامة ذات جودة وخدمة ممتازة بأسعار مناسبة</p>

The annotation points to إقامة and the phrase ذات جودة explicitly identifies quality. The model misses this category among several coordinated features. There is no missing target to infer.

<details>
<summary>Full Arabic text and reference opinions · sentence 1817:4 · CSV row 61</summary>

<p dir="rtl" lang="ar">أوصي بزيارته في أي وقت لأي شخص يريد <strong>إقامة</strong> ذات جودة وخدمة ممتازة بأسعار مناسبة. كل مرة أعود إلى هناك أشعر وكأنني في بيتي.</p>

Gold target <bdi>إقامة</bdi> at `[36, 41)`. Case ID `A|1817:4|HOTEL#QUALITY`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| **712** | إقامة | `HOTEL#QUALITY` | positive |
| 713 | خدمة | `SERVICE#GENERAL` | positive |
| 714 | بأسعار | `HOTEL#PRICES` | positive |
| 715 | NULL | `HOTEL#COMFORT` | positive |

</details>

### 17 · The shower was annotated

**Annotation noise → other** · High confidence

Task A · `ROOMS_AMENITIES#QUALITY` · Gold **absent** · Model **present**

<p dir="rtl" lang="ar">الدش مكسور</p>

The XML already labels الدش under FACILITIES#MISCELLANEOUS. The model predicts ROOMS_AMENITIES#QUALITY. The disagreement is how to classify a broken shower. The earlier note treated the mention as missing.

<details>
<summary>Full Arabic text and reference opinions · sentence 914:1 · CSV row 63</summary>

<p dir="rtl" lang="ar">الحمام ليس نظيفًا جدًا الدش مكسور</p>

The predicted category has no matching gold opinion in this sentence. Case ID `A|914:1|ROOMS_AMENITIES#QUALITY`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 1425 | الحمام | `FACILITIES#CLEANLINESS` | negative |
| 1426 | الدش | `FACILITIES#MISCELLANEOUS` | negative |

</details>

### 18 · Same comfort cue, different entity

**Annotation noise → other** · High confidence

Task A · `ROOMS_AMENITIES#COMFORT` · Gold **absent** · Model **present**

<p dir="rtl" lang="ar">بسرير مريح</p>

سرير is already labelled ROOMS#COMFORT. The extra prediction is ROOMS_AMENITIES#COMFORT. The comfort attribute agrees, but the two categories place the bed under different entities.

<details>
<summary>Full Arabic text and reference opinions · sentence 1328:2 · CSV row 65</summary>

<p dir="rtl" lang="ar">كانت الغرفة كبيرة بسرير مريح وتلفاز مع قنوات قليلة. كان الحمام غير صحي والحائط كانت ترشح والحمام متسخ. اطلب غرفة هادئة لأنه يوجد 4 أماكن رقص في الفندق.</p>

The predicted category has no matching gold opinion in this sentence. Case ID `A|1328:2|ROOMS_AMENITIES#COMFORT`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 1086 | الغرفة | `ROOMS#DESIGN_FEATURES` | positive |
| 1087 | سرير | `ROOMS#COMFORT` | positive |
| 1088 | تلفاز | `ROOMS_AMENITIES#MISCELLANEOUS` | negative |
| 1089 | الحمام | `ROOMS#QUALITY` | negative |
| 1090 | الحائط | `ROOMS_AMENITIES#QUALITY` | negative |
| 1091 | الحمام | `ROOMS_AMENITIES#CLEANLINESS` | negative |
| 1092 | الفندق | `HOTEL#MISCELLANEOUS` | negative |

</details>

### 19 · A competing lift category

**Annotation noise → other** · High confidence

Task A · `FACILITIES#GENERAL` · Gold **absent** · Model **present**

<p dir="rtl" lang="ar">الصعود عبر الأصنصير</p>

The lift الأصنصير is present in the gold data under HOTEL#MISCELLANEOUS. The model adds FACILITIES#GENERAL. The issue is the category assignment, even if the predicted category sounds reasonable.

<details>
<summary>Full Arabic text and reference opinions · sentence 2256:3 · CSV row 69</summary>

<p dir="rtl" lang="ar">أن تستخدم الدرج أفضل و أسرع من الصعود عبر الأصنصير</p>

The predicted category has no matching gold opinion in this sentence. Case ID `A|2256:3|FACILITIES#GENERAL`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 1735 | الأصنصير | `HOTEL#MISCELLANEOUS` | negative |

</details>

### 20 · An explicit landmark

**Implicit aspect → other** · High confidence

Task A · `LOCATION#GENERAL` · Gold **present** · Model **absent**

<p dir="rtl" lang="ar">وتقع مدرسة أوركا للغوص في نفس المبنى</p>

The XML marks مدرسة أوركا as the target. تقع and في نفس المبنى express where the diving school is. The model misses the location category even though the landmark is named.

<details>
<summary>Full Arabic text and reference opinions · sentence 1061:4 · CSV row 72</summary>

<p dir="rtl" lang="ar">وتقع <strong>مدرسة أوركا</strong> للغوص في نفس المبنى</p>

Gold target <bdi>مدرسة أوركا</bdi> at `[5, 16)`. Case ID `A|1061:4|LOCATION#GENERAL`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| **1663** | مدرسة أوركا | `LOCATION#GENERAL` | positive |

</details>

### 21 · A negator attached to a verb

**Other → negation** · Medium confidence

Task A · `ROOMS_AMENITIES#MISCELLANEOUS` · Gold **present** · Model **absent**

<p dir="rtl" lang="ar">التكييف لايعمل</p>

In لايعمل, لا is joined to يعمل. The fault is expressed through that negation, which makes it a useful diagnostic tag. Task A only tests category presence. The missed category alone cannot tell us whether tokenization or attribute selection caused the error.

<details>
<summary>Full Arabic text and reference opinions · sentence 1027:1 · CSV row 77</summary>

<p dir="rtl" lang="ar">اولاً <strong>التكييف</strong> لايعمل من باب توفير الكهرباء وكما تعلمون اجواء انطاليا حارة جداً ورطوبة عليه</p>

Gold target <bdi>التكييف</bdi> at `[6, 13)`. Case ID `A|1027:1|ROOMS_AMENITIES#MISCELLANEOUS`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| **97** | التكييف | `ROOMS_AMENITIES#MISCELLANEOUS` | negative |

</details>

### 22 · A difficult price mapping

**Implicit aspect → other** · Medium confidence

Task A · `HOTEL#PRICES` · Gold **present** · Model **absent**

<p dir="rtl" lang="ar">فندق تجاري يعمل بفلسفة الربح أولاً</p>

The price annotation has the explicit target فندق. الربح أولاً suggests a profit motive without stating a price. The NULL annotation here belongs to service. I’d flag the link between profit and pricing as debatable under the project’s strict definition of implicit target.

<details>
<summary>Full Arabic text and reference opinions · sentence 2164:3 · CSV row 87</summary>

<p dir="rtl" lang="ar">والإفطار متوسط على أفضل تقدير، وهو <strong>فندق</strong> تجاري يعمل بفلسفة الربح أولاً والعميل يأتي بعد ذلك.</p>

Gold target <bdi>فندق</bdi> at `[35, 39)`. Case ID `A|2164:3|HOTEL#PRICES`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 312 | الإفطار | `FOOD_DRINKS#QUALITY` | neutral |
| **313** | فندق | `HOTEL#PRICES` | negative |
| 314 | NULL | `SERVICE#GENERAL` | negative |

</details>

### 23 · The AC is already in the gold data

**Annotation noise → other** · High confidence

Task A · `ROOMS_AMENITIES#QUALITY` · Gold **absent** · Model **present**

<p dir="rtl" lang="ar">لم يكن التكييف يعمل في أي منها</p>

The gold label for بتكييف هواء is ROOMS_AMENITIES#GENERAL. The extra predicted ROOMS_AMENITIES#QUALITY is plausible because the AC failed. This is an attribute disagreement, with the AC already annotated.

<details>
<summary>Full Arabic text and reference opinions · sentence 1084:0 · CSV row 90</summary>

<p dir="rtl" lang="ar">احصل على غرفة مزودة بتكييف هواء يعمل إذا كنت ستقيم في منتصف الصيف!  حجزت ثلاث غرف ولم يكن التكييف يعمل في أي منها.</p>

The predicted category has no matching gold opinion in this sentence. Case ID `A|1084:0|ROOMS_AMENITIES#QUALITY`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 2462 | بتكييف هواء | `ROOMS_AMENITIES#GENERAL` | negative |

</details>

## Retained cases

### 24 · Praise and a leak

**Keep mixed sentiment** · Medium confidence

Task B · `ROOMS_AMENITIES#QUALITY` · Gold **negative** · Model **neutral**

<p dir="rtl" lang="ar">كان الحمام غير صحي والحائط كانت ترشح</p>

The wall leaks despite earlier praise of the bed. Check the attachment of the wall to room amenities.

<details>
<summary>Full Arabic text and reference opinions · sentence 1328:2 · CSV row 4</summary>

<p dir="rtl" lang="ar">كانت الغرفة كبيرة بسرير مريح وتلفاز مع قنوات قليلة. كان الحمام غير صحي و<strong>الحائط</strong> كانت ترشح والحمام متسخ. اطلب غرفة هادئة لأنه يوجد 4 أماكن رقص في الفندق.</p>

Gold target <bdi>الحائط</bdi> at `[72, 78)`. Case ID `B|1328:2|ROOMS_AMENITIES#QUALITY|op1090`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 1086 | الغرفة | `ROOMS#DESIGN_FEATURES` | positive |
| 1087 | سرير | `ROOMS#COMFORT` | positive |
| 1088 | تلفاز | `ROOMS_AMENITIES#MISCELLANEOUS` | negative |
| 1089 | الحمام | `ROOMS#QUALITY` | negative |
| **1090** | الحائط | `ROOMS_AMENITIES#QUALITY` | negative |
| 1091 | الحمام | `ROOMS_AMENITIES#CLEANLINESS` | negative |
| 1092 | الفندق | `HOTEL#MISCELLANEOUS` | negative |

</details>

### 25 · Scope of praise

**Keep annotation noise** · Medium confidence

Task B · `SERVICE#GENERAL` · Gold **neutral** · Model **positive**

<p dir="rtl" lang="ar">خدمات ومرافق الفندق جيده</p>

The adjective appears to praise both services and facilities. Check whether the neutral label was meant for the joint mention.

<details>
<summary>Full Arabic text and reference opinions · sentence 613:1 · CSV row 6</summary>

<p dir="rtl" lang="ar">الفندق له أطلاله رائعه <strong>خدمات ومرافق</strong> الفندق جيده يمكنك الحصول على ألمساعده من موظفي الفندق</p>

Gold target <bdi>خدمات ومرافق</bdi> at `[23, 35)`. Case ID `B|613:1|SERVICE#GENERAL|op2222`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 2221 | الفندق | `HOTEL#GENERAL` | positive |
| **2222** | خدمات ومرافق | `SERVICE#GENERAL` | neutral |

</details>

### 26 · Qualified praise

**Keep mixed sentiment** · Medium confidence

Task B · `HOTEL#GENERAL` · Gold **neutral** · Model **positive**

<p dir="rtl" lang="ar">جيد لإقامة قصيرة والموقع ليس جيداً</p>

A qualified recommendation for a short stay is followed by a negative location judgment. The gold stay label is neutral.

<details>
<summary>Full Arabic text and reference opinions · sentence 1014:0 · CSV row 9</summary>

<p dir="rtl" lang="ar">جيد ل<strong>إقامة</strong> قصيرة والموقع ليس جيداً</p>

Gold target <bdi>إقامة</bdi> at `[5, 10)`. Case ID `B|1014:0|HOTEL#GENERAL|op2406`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| **2406** | إقامة | `HOTEL#GENERAL` | neutral |
| 2407 | الموقع | `LOCATION#GENERAL` | negative |

</details>

### 27 · Crowding affects two places

**Keep annotation noise** · Medium confidence

Task B · `FACILITIES#MISCELLANEOUS` · Gold **neutral** · Model **negative**

<p dir="rtl" lang="ar">الاكتضاض الذي يشهده الحمام التركي وصالة الرياضة</p>

Crowding appears to apply to the gym as well as the bath. Verify whether the gym is simply a factual mention.

<details>
<summary>Full Arabic text and reference opinions · sentence 1472:1 · CSV row 10</summary>

<p dir="rtl" lang="ar">بعض النواقص وعلى قلتها: ضعف الانترنت في الغرف، بالاضافة الى الاكتضاض الذي يشهده الحمام التركي و<strong>صالة الرياضة</strong></p>

Gold target <bdi>صالة الرياضة</bdi> at `[95, 107)`. Case ID `B|1472:1|FACILITIES#MISCELLANEOUS|op2500`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 2498 | الانترنت | `ROOMS_AMENITIES#QUALITY` | negative |
| 2499 | الحمام التركي | `FACILITIES#MISCELLANEOUS` | neutral |
| **2500** | صالة الرياضة | `FACILITIES#MISCELLANEOUS` | neutral |

</details>

### 28 · Staff criticism versus location

**Keep annotation noise** · High confidence

Task B · `LOCATION#GENERAL` · Gold **negative** · Model **positive**

<p dir="rtl" lang="ar">الفندق مكانه رائع ولكن للأسف طاقم الضيافة ضعيف</p>

The location is explicitly praised. The criticism after ولكن concerns the staff, so the negative location annotation merits review.

<details>
<summary>Full Arabic text and reference opinions · sentence 1424:0 · CSV row 12</summary>

<p dir="rtl" lang="ar">معظم طاقم الضيافة في الفندق ضعيف المستوي ولايجيدون التعامل بلياقه الفندق <strong>مكانه</strong> رائع ولكن للأسف طاقم الضيافة ضعيف المستوي كما ان السعر مرتفع قليلا بالمقارنه بمستوي الفندق</p>

Gold target <bdi>مكانه</bdi> at `[73, 78)`. Case ID `B|1424:0|LOCATION#GENERAL|op2545`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 2544 | طاقم الضيافة | `SERVICE#GENERAL` | negative |
| **2545** | مكانه | `LOCATION#GENERAL` | negative |
| 2546 | طاقم الضيافة | `SERVICE#GENERAL` | negative |

</details>

### 29 · A direct superlative

**Keep annotation noise** · High confidence

Task B · `LOCATION#GENERAL` · Gold **neutral** · Model **negative**

<p dir="rtl" lang="ar">أسوأ شيء هنا هو موقع الفندق</p>

The superlative directly criticises the location. Check the neutral annotation against that phrase.

<details>
<summary>Full Arabic text and reference opinions · sentence 1088:2 · CSV row 15</summary>

<p dir="rtl" lang="ar">. أسوأ شيء هنا هو <strong>موقع</strong> الفندق حيث يقع بعيداً للغاية عن نهاية طريق  كتامية- سخنة  بحوالي 60 كم وهو أقرب للزعفرانة مقارنة بخيارات أخرى</p>

Gold target <bdi>موقع</bdi> at `[18, 22)`. Case ID `B|1088:2|LOCATION#GENERAL|op2180`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| **2180** | موقع | `LOCATION#GENERAL` | neutral |

</details>

### 30 · A factual size description

**Keep other** · Medium confidence

Task B · `FACILITIES#DESIGN_FEATURES` · Gold **neutral** · Model **positive**

<p dir="rtl" lang="ar">هناك صالة ألعاب رياضية صغيرة أيضا</p>

Small describes the gym. The explicit praise earlier applies to the restaurants.

<details>
<summary>Full Arabic text and reference opinions · sentence 1532:1 · CSV row 22</summary>

<p dir="rtl" lang="ar">فندق جراند باغواتي شهير جدا بخدمة تقديم الطعام لجميع أنواع المناسبات - كبيرة أو صغيرة. لديهم 3 مطاعم رائعة ومسبح أيضا. هناك <strong>صالة ألعاب رياضية</strong> صغيرة أيضا. يقع الفندق في موقع مناسب على الطريق السريع</p>

Gold target <bdi>صالة ألعاب رياضية</bdi> at `[124, 141)`. Case ID `B|1532:1|FACILITIES#DESIGN_FEATURES|op2393`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 2392 | فندق | `HOTEL#GENERAL` | positive |
| **2393** | صالة ألعاب رياضية | `FACILITIES#DESIGN_FEATURES` | neutral |
| 2394 | الفندق | `LOCATION#GENERAL` | positive |

</details>

### 31 · Average luxury

**Keep annotation noise** · Medium confidence

Task B · `HOTEL#DESIGN_FEATURES` · Gold **positive** · Model **neutral**

<p dir="rtl" lang="ar">ولكن كفخامة وجودة متوسط</p>

Average luxury and quality is compatible with neutral sentiment. The positive adjective earlier applies to location.

<details>
<summary>Full Arabic text and reference opinions · sentence 728:0 · CSV row 24</summary>

<p dir="rtl" lang="ar">هلتون المدينة المنورة جيد في موقعة ولكن ك<strong>فخامة وجودة</strong> متوسط</p>

Gold target <bdi>فخامة وجودة</bdi> at `[41, 52)`. Case ID `B|728:0|HOTEL#DESIGN_FEATURES|op2062`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 2061 | موقعة | `LOCATION#GENERAL` | positive |
| **2062** | فخامة وجودة | `HOTEL#DESIGN_FEATURES` | positive |

</details>

### 32 · Colloquial qualification

**Keep dialect** · Medium confidence

Task B · `SERVICE#GENERAL` · Gold **positive** · Model **neutral**

<p dir="rtl" lang="ar">الخدمة جيدة لحد ما علي قدر استطاعتهم</p>

The colloquial hedge لحد ما qualifies praise of service. This is the first of the two service opinions.

<details>
<summary>Full Arabic text and reference opinions · sentence 373:0 · CSV row 27</summary>

<p dir="rtl" lang="ar">ممتاز في بساطته موقع الفندق تحفة .. منظر البحر ميتعوضش .. الغرف نضيفة بالنسبة لفندق 3 نجوم .. <strong>الخدمة</strong> جيدة لحد ما علي قدر استطاعتهم .. طقم الريسيبشن محترم .. الفطار كان متواضع بس في المجمل شغال .. مكان الفندق قريب من محطة سيدي جابر وممكن من قدامه ميكروباص يوديك أي مكان من شرق أسكندرية لغربها</p>

Gold target <bdi>الخدمة</bdi> at `[94, 100)`. Case ID `B|373:0|SERVICE#GENERAL|op1324`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 1322 | موقع | `LOCATION#GENERAL` | positive |
| 1323 | الغرف | `ROOMS#CLEANLINESS` | positive |
| **1324** | الخدمة | `SERVICE#GENERAL` | positive |
| 1325 | طقم الريسيبشن | `SERVICE#GENERAL` | positive |
| 1326 | الفطار | `FOOD_DRINKS#QUALITY` | neutral |
| 1327 | الفندق | `LOCATION#GENERAL` | positive |

</details>

### 33 · Praise of a list

**Keep annotation noise** · Medium confidence

Task B · `ROOMS#GENERAL` · Gold **neutral** · Model **positive**

<p dir="rtl" lang="ar">كالغرف والطعام والجو والخدمة والموقع، فكل ذلك لا أصفه إلا بكلمة واحدة  ممتاز</p>

The rooms appear inside a list praised collectively. Check whether the neutral label reflects an annotation rule for lists.

<details>
<summary>Full Arabic text and reference opinions · sentence 1514:0 · CSV row 28</summary>

<p dir="rtl" lang="ar">قرار حكيم  الشيء الوحيد السلبي الذي أشعر به حول هذا الفندق هو أنه يبعد 100 متر عن الطريق الرئيسي والخيار الوحيد لو أردنا أن نصل إلى هناك أن يكون عبر طريق منحدر. أما بقية الأمور الأخرى كال<strong>غرف</strong> والطعام والجو والخدمة والموقع، فكل ذلك لا أصفه إلا بكلمة واحدة  ممتاز . وليس من العجب أن يحل الفندق في المرتبة الثالثة في شيملا. إذا أقمنا هناك في إحدى المرات سوف نعلم أن...........</p>

Gold target <bdi>غرف</bdi> at `[187, 190)`. Case ID `B|1514:0|ROOMS#GENERAL|op1344`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| **1344** | غرف | `ROOMS#GENERAL` | neutral |
| 1345 | الطعام | `FOOD_DRINKS#QUALITY` | neutral |
| 1346 | الخدمة | `SERVICE#GENERAL` | neutral |

</details>

### 34 · An explicit value judgment

**Keep annotation noise** · High confidence

Task B · `HOTEL#PRICES` · Gold **neutral** · Model **positive**

<p dir="rtl" lang="ar">السعر مناسب جدا</p>

The only clause explicitly describes the price as very reasonable. The neutral annotation merits checking.

<details>
<summary>Full Arabic text and reference opinions · sentence 495:4 · CSV row 33</summary>

<p dir="rtl" lang="ar"><strong>السعر</strong> مناسب جدا.</p>

Gold target <bdi>السعر</bdi> at `[0, 5)`. Case ID `B|495:4|HOTEL#PRICES|op2566`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| **2566** | السعر | `HOTEL#PRICES` | neutral |

</details>

### 35 · Poor value for money

**Keep annotation noise** · Medium confidence

Task B · `ROOMS#PRICES` · Gold **neutral** · Model **negative**

<p dir="rtl" lang="ar">الا انها لا تستحق المبلغ المدفوع</p>

The room is described as poor value for the amount paid. Verify the neutral label for the price target.

<details>
<summary>Full Arabic text and reference opinions · sentence 1613:1 · CSV row 35</summary>

<p dir="rtl" lang="ar">الغرف نظافتها غير جيده وملئ بالحشرات كانت غرفتنا مطله على المحيط غرف الشروق وتعتبر في المنتجع من الغرف الفخمة الا انها لا تستحق <strong>المبلغ</strong> المدفوع والاماكن مزدحمة فيه والسوق غير جيد ولا توجد به صناعات ذات جوده عاليه وفريق الاستقبال اقل من العادي غير جييييييييد</p>

Gold target <bdi>المبلغ</bdi> at `[128, 134)`. Case ID `B|1613:1|ROOMS#PRICES|op1948`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 1945 | الغرف | `ROOMS#CLEANLINESS` | negative |
| 1946 | غرفتنا | `LOCATION#GENERAL` | positive |
| 1947 | الغرف | `ROOMS#GENERAL` | positive |
| **1948** | المبلغ | `ROOMS#PRICES` | neutral |
| 1949 | السوق | `FACILITIES#GENERAL` | negative |
| 1950 | فريق الاستقبال | `SERVICE#GENERAL` | negative |

</details>

### 36 · Size versus cleanliness

**Keep annotation noise** · High confidence

Task B · `ROOMS#CLEANLINESS` · Gold **neutral** · Model **positive**

<p dir="rtl" lang="ar">الغرف صغيرة ولكنها نظيفة</p>

The concessive clause praises cleanliness. Small describes size and cannot by itself explain a neutral cleanliness label.

<details>
<summary>Full Arabic text and reference opinions · sentence 1592:1 · CSV row 40</summary>

<p dir="rtl" lang="ar"><strong>الغرف</strong> صغيرة ولكنها نظيفة وكافية - من يأتي إلى نيويورك للنوم؟ طاقم مكتب الاستقبال بمستوى 5 نجوم - وهذا ما جعل الفندق لطيفاً جداً -</p>

Gold target <bdi>الغرف</bdi> at `[0, 5)`. Case ID `B|1592:1|ROOMS#CLEANLINESS|op260`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| **260** | الغرف | `ROOMS#CLEANLINESS` | neutral |
| 261 | مكتب الاستقبال | `SERVICE#GENERAL` | positive |
| 262 | الفندق | `HOTEL#GENERAL` | positive |

</details>

### 37 · A shortage of staff

**Keep annotation noise** · High confidence

Task B · `SERVICE#GENERAL` · Gold **positive** · Model **negative**

<p dir="rtl" lang="ar">ينقصه عدد من موظفي الاستقبال فهم قلة</p>

The passage criticises reception staffing. The earlier praise relates to the stay, so the positive staff label merits checking.

<details>
<summary>Full Arabic text and reference opinions · sentence 700:0 · CSV row 43</summary>

<p dir="rtl" lang="ar">الفندق في الجملة ممتعة الإقامة فيه إلا أنه ينقصه عدد من <strong>موظفي الاستقبال</strong> فهم قلة</p>

Gold target <bdi>موظفي الاستقبال</bdi> at `[56, 71)`. Case ID `B|700:0|SERVICE#GENERAL|op596`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 595 | الفندق | `HOTEL#GENERAL` | positive |
| **596** | موظفي الاستقبال | `SERVICE#GENERAL` | positive |

</details>

### 38 · A colloquial job title

**Keep dialect** · Medium confidence

Task B · `SERVICE#GENERAL` · Gold **positive** · Model **neutral**

<p dir="rtl" lang="ar">طقم الريسيبشن محترم</p>

This second target explicitly praises the reception team with a colloquial loanword. It is distinct from the earlier qualified service judgment.

<details>
<summary>Full Arabic text and reference opinions · sentence 373:0 · CSV row 47</summary>

<p dir="rtl" lang="ar">ممتاز في بساطته موقع الفندق تحفة .. منظر البحر ميتعوضش .. الغرف نضيفة بالنسبة لفندق 3 نجوم .. الخدمة جيدة لحد ما علي قدر استطاعتهم .. <strong>طقم الريسيبشن</strong> محترم .. الفطار كان متواضع بس في المجمل شغال .. مكان الفندق قريب من محطة سيدي جابر وممكن من قدامه ميكروباص يوديك أي مكان من شرق أسكندرية لغربها</p>

Gold target <bdi>طقم الريسيبشن</bdi> at `[134, 147)`. Case ID `B|373:0|SERVICE#GENERAL|op1325`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 1322 | موقع | `LOCATION#GENERAL` | positive |
| 1323 | الغرف | `ROOMS#CLEANLINESS` | positive |
| 1324 | الخدمة | `SERVICE#GENERAL` | positive |
| **1325** | طقم الريسيبشن | `SERVICE#GENERAL` | positive |
| 1326 | الفطار | `FOOD_DRINKS#QUALITY` | neutral |
| 1327 | الفندق | `LOCATION#GENERAL` | positive |

</details>

### 39 · A description of the setting

**Keep other** · Medium confidence

Task B · `HOTEL#GENERAL` · Gold **neutral** · Model **positive**

<p dir="rtl" lang="ar">كانت الإقامة بيئية حيث توجد حديقة ووحل وتكوينات ملحية</p>

The setting is described through features. It is unclear whether the reviewer values them.

<details>
<summary>Full Arabic text and reference opinions · sentence 946:2 · CSV row 57</summary>

<p dir="rtl" lang="ar">كانت <strong>الإقامة</strong> بيئية حيث توجد حديقة ووحل وتكوينات ملحية.</p>

Gold target <bdi>الإقامة</bdi> at `[5, 12)`. Case ID `B|946:2|HOTEL#GENERAL|op792`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| **792** | الإقامة | `HOTEL#GENERAL` | neutral |

</details>

### 40 · A booking complaint

**Keep annotation noise** · Medium confidence

Task B · `HOTEL#MISCELLANEOUS` · Gold **positive** · Model **negative**

<p dir="rtl" lang="ar">مواصفات الحجز مختلفة و السعر يختلف عن ما دفعت</p>

The booking differs from expectations and the price difference was not refunded. Check the positive booking label.

<details>
<summary>Full Arabic text and reference opinions · sentence 867:0 · CSV row 58</summary>

<p dir="rtl" lang="ar">مواصفات <strong>الحجز</strong> مختلفة و السعر يختلف عن ما دفعت و ما حصلت عليه ولكن لم احصل على فرق المبلغ .</p>

Gold target <bdi>الحجز</bdi> at `[8, 13)`. Case ID `B|867:0|HOTEL#MISCELLANEOUS|op1245`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| **1245** | الحجز | `HOTEL#MISCELLANEOUS` | positive |

</details>

### 41 · A small but clean room

**Keep annotation noise** · High confidence

Task B · `ROOMS#CLEANLINESS` · Gold **neutral** · Model **positive**

<p dir="rtl" lang="ar">غرفة صغيرة ولكنها نظيفة</p>

The cleanliness adjective is positive after a complaint about size. Verify the neutral cleanliness label.

<details>
<summary>Full Arabic text and reference opinions · sentence 1609:1 · CSV row 60</summary>

<p dir="rtl" lang="ar">هذا الفندق موقعه ممتاز وتصميمه رائع جدا. <strong>غرفة</strong> صغيرة ولكنها نظيفة. الوجبات جيدة جدا. الخدمة فوق الممتازة بصراحة انصح به وبشدة. سكنت فيه ثلاث ليالي رائعة</p>

Gold target <bdi>غرفة</bdi> at `[41, 45)`. Case ID `B|1609:1|ROOMS#CLEANLINESS|op212`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 210 | الفندق | `HOTEL#GENERAL` | positive |
| 211 | تصميمه | `HOTEL#DESIGN_FEATURES` | positive |
| **212** | غرفة | `ROOMS#CLEANLINESS` | neutral |
| 213 | الوجبات | `FOOD_DRINKS#QUALITY` | positive |
| 214 | الخدمة | `SERVICE#GENERAL` | positive |

</details>

### 42 · The hotel versus its location

**Keep annotation noise** · Medium confidence

Task A · `LOCATION#GENERAL` · Gold **present** · Model **absent**

<p dir="rtl" lang="ar">فهذا هو أكثر فندق متوسط أقمت فيه</p>

The gold span is فندق. The phrase seems to judge the hotel overall and gives no clear positive location description.

<details>
<summary>Full Arabic text and reference opinions · sentence 2197:1 · CSV row 62</summary>

<p dir="rtl" lang="ar">أما بالنسبة ملتقى النهرين  فهذا هو أكثر <strong>فندق</strong> متوسط أقمت فيه.</p>

Gold target <bdi>فندق</bdi> at `[40, 44)`. Case ID `A|2197:1|LOCATION#GENERAL`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| **2263** | فندق | `LOCATION#GENERAL` | positive |

</details>

### 43 · An unlabelled food complaint

**Keep annotation noise** · High confidence

Task A · `FOOD_DRINKS#QUALITY` · Gold **absent** · Model **present**

<p dir="rtl" lang="ar">طعام سيء وكرر لـ 7 أيام</p>

The text explicitly criticises food, yet the sentence only has gold opinions on staff and air conditioning. Check for an omission.

<details>
<summary>Full Arabic text and reference opinions · sentence 1388:0 · CSV row 64</summary>

<p dir="rtl" lang="ar">سيئ جدا جدا، لا تفكر به حتى!  مدير سيء جدا، طعام سيء وكرر لـ 7 أيام (فقط اختلاف واحد أو اثنين)، حتى أنهم لا يقدمون صوص مع السلطة، تكييف سيء للهواء في الغرفة، تكييف الهواء في اللوبي كان مغلقا لمدة 23 ساعة في اليوم،</p>

The predicted category has no matching gold opinion in this sentence. Case ID `A|1388:0|FOOD_DRINKS#QUALITY`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 1525 | مدير | `SERVICE#GENERAL` | negative |
| 1526 | تكييف | `ROOMS_AMENITIES#QUALITY` | negative |

</details>

### 44 · An unlabelled lobby

**Keep annotation noise** · Medium confidence

Task A · `FACILITIES#GENERAL` · Gold **absent** · Model **present**

<p dir="rtl" lang="ar">لديهم ردهة جيدة جدا وغرف أيضا</p>

The lobby receives direct praise but has no matching opinion. Check the intended lobby category.

<details>
<summary>Full Arabic text and reference opinions · sentence 986:0 · CSV row 67</summary>

<p dir="rtl" lang="ar">موقع جيد جدا. الفندق يقع في مكان رائع وموقع متميز للسياح حيث أنه يقع بالقرب من كل مناطق التسوق ومترو الأنفاق أيضا. لديهم ردهة جيدة جدا وغرف أيضا</p>

The predicted category has no matching gold opinion in this sentence. Case ID `A|986:0|FACILITIES#GENERAL`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 661 | موقع | `LOCATION#GENERAL` | positive |
| 662 | موقع | `LOCATION#GENERAL` | positive |
| 663 | غرف | `ROOMS#MISCELLANEOUS` | positive |

</details>

### 45 · General praise versus design

**Keep other** · Medium confidence

Task A · `HOTEL#GENERAL` · Gold **absent** · Model **present**

<p dir="rtl" lang="ar">فندق صغير جميل</p>

Gold assigns the adjectives to hotel design. Beautiful can also sound like general praise.

<details>
<summary>Full Arabic text and reference opinions · sentence 1769:0 · CSV row 75</summary>

<p dir="rtl" lang="ar">فندق صغير جميل في موقع رائع</p>

The predicted category has no matching gold opinion in this sentence. Case ID `A|1769:0|HOTEL#GENERAL`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 2522 | فندق | `HOTEL#DESIGN_FEATURES` | positive |
| 2523 | موقع | `LOCATION#GENERAL` | positive |

</details>

### 46 · A broad complaint

**Keep other** · Medium confidence

Task A · `HOTEL#QUALITY` · Gold **absent** · Model **present**

<p dir="rtl" lang="ar">تجربة مروعة ولا انصح احد بالتعامل مع تلك الفنادق</p>

The broad complaint has a general hotel label, with no separate quality target. The extra quality label is plausible but unsupported by gold.

<details>
<summary>Full Arabic text and reference opinions · sentence 1984:2 · CSV row 86</summary>

<p dir="rtl" lang="ar">تجربة مروعة ولا انصح احد بالتعامل مع تلك الفنادق مهما كانت رخيصة السعر</p>

The predicted category has no matching gold opinion in this sentence. Case ID `A|1984:2|HOTEL#QUALITY`.

| Opinion | Target | Category | Polarity |
|---:|---|---|---|
| 813 | NULL | `HOTEL#GENERAL` | negative |
| 814 | NULL | `HOTEL#PRICES` | positive |

</details>

[Back to revisions](#revisions) · [Back to retained cases](#retained-cases)

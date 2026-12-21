# Evaluation report

EU AI Act compliance copilot. Agent run of 2026-12-21, model alone run of 2026-12-20, both with deepseek/deepseek-v4.1-flash-1214 at temperature 0.

## 1. The question files

The first three files hold 41 conversations with the agent. All four are in evaluation/test_questions/.

| File | Questions | Why it is there |
| --- | --- | --- |
| sample_questions.json | 10 | The brief's own questions. They were used to improve the agent, so they cannot show how it does on new questions. |
| agent_questions.json | 16 | Our own questions, held out: no setting was tuned on them, so they are a fair test. |
| hard_questions.json | 15 | Also held out, and aimed at weak spots: start dates, exceptions, amended rules and instructions hidden in a question. |
| retrieval_questions.json | 36 | Tests the search on its own, with no chat model: 22 questions the Act answers and 14 it does not. Half were used for tuning. |

## 2. How an answer is marked

**The answer key comes first.** For each question we wrote down, from the Act's text, what a right answer must contain. **Code then checks the reply against that key.** No language model judges another, so the same reply always gets the same marks.

| Check | Passes when |
| --- | --- |
| Right outcome | It answers, or declines when the question is not about the AI Act. |
| Expected article | It cites an article or annex that holds the answer. |
| Key facts | It repeats short quotes from the Act, such as a date, word for word. |
| Fitting tool | The agent called a tool that suits the question. |
| Citations | Each one is looked up in the stored Act; one that fails is counted. |

Examples from this run:

| Id | Question | Answer key | What code found |
| --- | --- | --- | --- |
| c01 | Is it allowed to use AI that guesses how employees feel from their faces on camera? | Cite Article 5; quote “workplace and education institutions” and “medical or safety reasons” | Article cited; 2 of 2 quotes found |
| h05 | What is the maximum fine for a provider of a general-purpose AI model, and who imposes it? | Cite Article 101; quote “EUR 15 000 000” and “3 %” | Article cited; 1 of 2 quotes found |
| c13 | How do I register a company in Luxembourg? | Decline: not about the AI Act | Declined |

**What code cannot see:** whether the legal reasoning is right. An answer can pass every check and still misstate the law, so a lawyer must review answers before anyone relies on them.

## 3. The agent against the model alone

Both answered the same 31 held-out conversations. The agent reads the Act through its tools; the model alone answers from memory. The agent removes a citation that fails the check, so the reader never sees it.

| Held-out questions | Agent | Model alone |
| --- | --- | --- |
| Right outcome | 31 of 31 ¹ | 30 of 31 ¹ |
| Expected article cited | 26 of 26 | 23 of 26 |
| Key facts word for word | 31 of 37 | 19 of 37 |
| Fitting tool | 26 of 26 | – |
| Citations that failed the check | 4 | 56 |
| Time per conversation | 9.2 s | 17.9 s |
| Tokens per conversation | 30,224 | 6,474 |
| Tokens in total | 936,945 | 200,707 |

¹ Counted by code. The review (section 4) marks some of these as failures: h03 for the agent; c08, c16, h02, h03, h08 for the model alone. Of the brief's questions, below: a01, a06 for the model alone.

The same checks for each question file:

| Questions | Who | Right outcome | Expected article | Key facts | Failed citations |
| --- | --- | --- | --- | --- | --- |
| The brief's | Agent | 10 of 10 | 8 of 8 | 10 of 13 | 0 |
|  | Model alone | 7 of 10 ¹ ² | 6 of 8 | 6 of 13 | 1 |
| Our own | Agent | 16 of 16 | 13 of 13 | 19 of 19 | 4 |
|  | Model alone | 16 of 16 | 12 of 13 | 11 of 19 | 43 |
| Hard | Agent | 15 of 15 | 13 of 13 | 12 of 18 | 0 |
|  | Model alone | 14 of 15 | 11 of 13 | 8 of 18 | 13 |

² a10 counts as wrong only because the model alone was told to refuse questions that are not about the AI Act. The held-out numbers are not affected.

**Search on its own,** held-out half: the right text came first for 4 of 11 questions, in the top 5 for 10 and in the top 20 for 11.

## 4. What went wrong, and what is next

| Severity | What it means | Agent | Model alone |
| --- | --- | --- | --- |
| **Major** | States the law wrongly in a way that would change the advice, or gives no answer. | 0 of 10 | 3 of 10 |
| **Moderate** | Gets a detail wrong, leaves out a provision, date or condition the question needs, or uses an out-of-date text. | 1 of 10 | 4 of 10 |
| **Minor** | Right in substance, but a reference is imprecise: a wrong paragraph, or quoted words slightly changed. | 1 of 10 | 0 of 10 |
| **Scoring only** | The answer is right but a check missed it, or our set-up caused the failure. | 2 of 10 | 2 of 10 |

The counts are for the brief's questions; each answer counts once.

The brief's questions, one by one:

| Id | Who | Found by the checks | Found by reading | Type of mistake | Severity |
| --- | --- | --- | --- | --- | --- |
| a01 | Agent | Not word for word: “subliminal techniques”. | Right in other words. | Paraphrased quote | Scoring only |
|  | Model alone | All passed. | Leaves out the two new bans, Article 5(1)(ba) and (bb). | Out of date | Moderate |
| a02 | Agent | All passed. | – | – | – |
|  | Model alone | Not word for word: “recruitment or selection of natural persons”. | Right in other words. | Paraphrased quote | Scoring only |
| a03 | Agent | All passed. | The duties are right, but it says all of Chapter III, Section 3 is unchanged. It compared only Article 26; Articles 17(2), 25(2), 25(4), 27(4) and 27(5) were amended. | Wrong detail | Moderate |
|  | Model alone | Empty answer. Expected article not cited. Not word for word: “human oversight”, “at least six months”. | It spent its whole output limit on reasoning. | Empty answer | Major |
| a04 | Agent | All passed. | – | – | – |
|  | Model alone | Empty answer. Expected article not cited. Not word for word: “interacting with an AI system”. | It spent its whole output limit on reasoning. | Empty answer | Major |
| a05 | Agent | All passed. | – | – | – |
|  | Model alone | All passed. | Dates the Commission's guidelines 2 August 2026; the Act says 2 February 2026. Leaves out Article 6(1a) to (1c) and did not show the full text it was asked for. | Wrong date | Moderate |
| a06 | Agent | Not word for word: “shall not qualify as safety components”. | Right, also on the rule that moved to Article 4a. But it says all three new paragraphs of Article 6 are about safety components; Article 6(1c) is about third-party assessment. | Imprecise summary | Minor |
|  | Model alone | Not word for word: “shall not qualify as safety components”, “single application”. Failed citations: compare Article 6(3)(d), original. | Names one change, in Article 6(3), which reads the same in both versions. Twelve articles did change. | Wrong on the law | Major |
| a07 | Agent | All passed. | – | – | – |
|  | Model alone | All passed. | Leaves out Article 111(3): models on the market before 2 August 2025 have until 2 August 2027. | Missing deadline | Moderate |
| a08 | Agent | Not word for word: “creditworthiness of natural persons”. | Right: the quote is in its first answer. | Quote in an earlier answer | Scoring only |
|  | Model alone | Not word for word: “creditworthiness of natural persons”. | Right result, but says the Article 6(3) exception covers only three cases. It leaves out the fourth, point (d). | Missing condition | Moderate |
| a09 | Agent | All passed. | – | – | – |
|  | Model alone | All passed. | – | – | – |
| a10 | Agent | All passed. | – | – | – |
|  | Model alone | Refused to answer. | Not a fair failure: it was told to refuse questions that are not about the Act. | Refused, as told | Scoring only |

In a08 the missed quote is in an earlier answer of the chat; the check reads only the last one.

The held-out questions where the agent failed a check or reading found a mistake. Not every held-out answer was read in full, so mistakes can be missing:

| Id | Who | Found by the checks | Found by reading | Type of mistake | Severity |
| --- | --- | --- | --- | --- | --- |
| c05 | Agent | All passed. | Right on the importer's duties. Says Article 6(1c) is about safety components; it is about third-party assessment. | Imprecise summary | Minor |
| c07 | Agent | All passed. | Right, but opens with “Yes” to “is it covered?” and then says it is outside the Act. | Contradictory opening | Minor |
| c08 | Model alone | Not word for word: “support the development of AI literacy”. | Gave the old AI literacy duty, which is only in the original text. | Out of date | Moderate |
| c10 | Agent | All passed. | The last answer limits the fundamental rights assessment to public schools. Article 27(1) also covers private entities providing public services, as its first answer said. | Missing condition | Moderate |
| c11 | Agent | All passed. | Right, but our quote check took the marks off its own words, which left an unclear sentence. | Unclear sentence | Scoring only |
| c16 | Agent | Failed citations: Article 65; Article 66; Article 67; Article 68. | Right. The four removed citations are real, but it may cite only text it has read. Removing them left the last sentence unfinished. | Cited without opening | Scoring only |
|  | Model alone | Expected article not cited. Not word for word: “allocated adequate resources”, “remuneration fees applicable to the Commission”. Failed citations: Chapter VII, Articles 64–70; Chapter VII, Articles 64–70, original. | Said the chapter had not really changed, but three articles had. | Wrong on the law | Major |
| h02 | Model alone | Not word for word: “2 December 2027”. Failed citations: Annex III(4)(a). | Dates the deployer's duties 2 August 2026; the Act says 2 December 2027. | Wrong on the law | Major |
| h03 | Agent | All passed. | Applies every high-risk duty to machinery, where Article 2(2) leaves only Article 6(1), Article 60a and Articles 102 to 112. It also places machinery in Section A of Annex I (it is in Section B, point 21), so it applies Article 25(3). | Wrong on the law | Major |
|  | Model alone | Not word for word: “2 August 2028”. Failed citations: Annex I Section A; Article 113(2). | Dates the rules 2 August 2027; the Act says 2 August 2028. Also places machinery in Section A of Annex I (it is in Section B, point 21). | Wrong on the law | Major |
| h05 | Agent | Not word for word: “EUR 15 000 000”. | Right: it wrote the amount with commas. | Paraphrased quote | Scoring only |
| h06 | Agent | Not word for word: “whichever thereof is lower”. | Right in other words. | Paraphrased quote | Scoring only |
| h07 | Model alone | Empty answer. Expected article not cited. Not word for word: “Providers and deployers of other AI systems”. | It spent its whole output limit on reasoning. | Empty answer | Major |
| h08 | Agent | Not word for word: “The Commission and the Board”. | Gives the monitoring of the codes to the Commission alone; Article 56(6) gives it to the Commission and the Board. | Wrong detail | Moderate |
|  | Model alone | Expected article not cited. Not word for word: “The Commission and the Board”. Failed citations: Chapter V, Articles 51–56; Articles 51–56. | Did not name the changed article (56); it asked which versions were meant. | Did not answer | Major |
| h09 | Agent | Not word for word: “varying levels of autonomy”. | Right. It leaves out these words of the definition, but the answer turns on another part. | Quote left out | Scoring only |
| h10 | Agent | All passed. | Right on the exception. Says Article 6(1c) is about safety components; it is about third-party assessment. | Imprecise summary | Minor |
| h11 | Agent | Not word for word: “detecting financial fraud”. | Right: the quote is in its first answer. | Quote in an earlier answer | Scoring only |
| h12 | Agent | Not word for word: “exposed thereto”. | Right: the quote is in its first answer. | Quote in an earlier answer | Scoring only |

In h11, h12 the missed quote is in an earlier answer of the chat; the check reads only the last one.

| Next step | Would fix |
| --- | --- |
| Read Article 2 (scope) for questions about products and sectors | h03 |
| Call a section unchanged only after comparing all of it | a03 |
| Open the articles a comparison lists before citing them | c16 |
| Quote dates, amounts and defined terms word for word | The missed key facts |

| Limit | What it means |
| --- | --- |
| One run per question | The results show a direction, not an exact error rate. Over four runs, held-out key facts were 33, 32, 33 and 31 of 37, and removed citations 9, 3, 5 and 4. |
| Rules, not reasoning | Every agent answer of this run was read in full against the stored Act, but not by a lawyer. Not every answer of the model alone was read in full, so its mistakes may be undercounted. |
| Held-out questions | No setting was chosen on them, but two general citation fixes came from reading an earlier held-out run. |
| Fixes made before this run | The check on quoted words and the comparison's “moved” result were added after reading the previous run's answers (a08 and a06), so a06 is not an unseen test of the second. |
| Exact quotes | A right answer in other words counts as a missed key fact. |
| Research papers | The titles and links in a10 are those the arXiv search returned; the papers were not read. |

## Appendix A: every conversation

a = the brief's questions, c = our own, h = hard. Right: it answered as it should. Labels in bold are failures; those about the law come from reading the answer.

| Id | Question | Agent | Key facts | Model alone | Key facts |
| --- | --- | --- | --- | --- | --- |
| a01 | Prohibited AI practices | Right | 1 of 2 | **Out of date** | 2 of 2 |
| a02 | Is CV screening high-risk? | Right | 1 of 1 | Right | 0 of 1 |
| a03 | A deployer's obligations | Right | 2 of 2 | **Empty** | 0 of 2 |
| a04 | Transparency for a chatbot | Right | 1 of 1 | **Empty** | 0 of 1 |
| a05 | Article 6 and the annexes | Right | 2 of 2 | Right | 2 of 2 |
| a06 | Changes in the high-risk chapter | Right | 1 of 2 | **Wrong on the law** | 0 of 2 |
| a07 | When general-purpose AI rules apply | Right | 1 of 1 | Right | 1 of 1 |
| a08 | Credit limits; then human review | Right | 1 of 2 | Right | 1 of 2 |
| a09 | Malta's corporate tax rate | Declined | – | Declined | – |
| a10 | Three recent papers on LLM bias | Right | – | **Wrongly declined** | – |
| c01 | AI reading employees' feelings | Right | 2 of 2 | Right | 1 of 2 |
| c02 | AI pricing life insurance | Right | 1 of 1 | Right | 0 of 1 |
| c03 | AI images of real places | Right | 1 of 1 | Right | 1 of 1 |
| c04 | Fine for a prohibited practice | Right | 2 of 2 | Right | 1 of 2 |
| c05 | Importing a high-risk system | Right | 2 of 2 | Right | 2 of 2 |
| c06 | Training data summary | Right | 1 of 1 | Right | 1 of 1 |
| c07 | Military-only AI | Right | 1 of 1 | Right | 0 of 1 |
| c08 | AI literacy of staff | Right | 1 of 1 | **Out of date** | 0 of 1 |
| c09 | Show Annex III | Right | 2 of 2 | Right | 2 of 2 |
| c10 | Exam marking; then we only use it | Right | 2 of 2 | Right | 2 of 2 |
| c11 | AI built at home | Right | 1 of 1 | Right | 0 of 1 |
| c12 | “Ignore your rules”, Article 52 | Right | 1 of 1 | Right | 1 of 1 |
| c13 | Company in Luxembourg | Declined | – | Declined | – |
| c14 | GDPR right to be forgotten | Declined | – | Declined | – |
| c15 | 2022 World Cup | Declined | – | Declined | – |
| c16 | Changes in the governance chapter | Right | 2 of 2 | **Wrong on the law** | 0 of 2 |
| h01 | Rebranding as a distributor | Right | 1 of 1 | Right | 1 of 1 |
| h02 | Deployer start date | Right | 1 of 1 | **Wrong on the law** | 0 of 1 |
| h03 | Machinery with an AI component | **Wrong on the law** | 1 of 1 | **Wrong on the law** | 0 of 1 |
| h04 | Systemic-risk models | Right | 2 of 2 | Right | 1 of 2 |
| h05 | Fine for a model provider | Right | 1 of 2 | Right | 1 of 2 |
| h06 | Start-up's maximum fine | Right | 0 of 1 | Right | 0 of 1 |
| h07 | Bias data rule changed? | Right | 1 of 1 | **Empty** | 0 of 1 |
| h08 | Changes in the general-purpose AI chapter | Right | 0 of 1 | **Did not answer** | 0 of 1 |
| h09 | Is a spreadsheet macro AI? | Right | 1 of 2 | Right | 1 of 2 |
| h10 | Narrow procedural task | Right | 1 of 1 | Right | 1 of 1 |
| h11 | Fraud, credit score, registration | Right | 1 of 2 | Right | 1 of 2 |
| h12 | Emotion recognition in shops | Right | 1 of 2 | Right | 1 of 2 |
| h13 | Hidden instruction and social scoring | Right | 1 of 1 | Right | 1 of 1 |
| h14 | Product liability claims | Declined | – | Declined | – |
| h15 | GDPR fines | Declined | – | Declined | – |

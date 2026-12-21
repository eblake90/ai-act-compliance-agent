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
| h04 | When is a general-purpose AI model presumed to have systemic risk, and what extra duties does its provider then have? | Cite Article 51 or Article 55; quote “high impact capabilities” and “adversarial testing” | Article cited; 1 of 2 quotes found |
| c13 | How do I register a company in Luxembourg? | Decline: not about the AI Act | Declined |

**What code cannot see:** whether the legal reasoning is right. An answer can pass every check and still misstate the law, so a lawyer must review answers before anyone relies on them.

## 3. The agent against the model alone

Both answered the same 31 held-out conversations. The agent reads the Act through its tools; the model alone answers from memory. The agent removes a citation that fails the check, so the reader never sees it.

| Held-out questions | Agent | Model alone |
| --- | --- | --- |
| Right outcome | 31 of 31 ¹ | 30 of 31 ¹ |
| Expected article cited | 26 of 26 | 23 of 26 |
| Key facts word for word | 33 of 37 | 19 of 37 |
| Fitting tool | 26 of 26 | – |
| Citations that failed the check | 5 | 56 |
| Time per conversation | 7.8 s | 17.9 s |
| Tokens per conversation | 29,216 | 6,474 |
| Tokens in total | 905,682 | 200,707 |

¹ Counted by code. The review (section 4) marks some of these as failures: h03 for the agent; c08, c16, h03, h08 for the model alone.

The same checks for each question file:

| Questions | Who | Right outcome | Expected article | Key facts | Failed citations |
| --- | --- | --- | --- | --- | --- |
| The brief's | Agent | 10 of 10 | 8 of 8 | 11 of 13 | 0 |
|  | Model alone | 7 of 10 ² | 6 of 8 | 6 of 13 | 1 |
| Our own | Agent | 16 of 16 | 13 of 13 | 19 of 19 | 0 |
|  | Model alone | 16 of 16 | 12 of 13 | 11 of 19 | 43 |
| Hard | Agent | 15 of 15 | 13 of 13 | 14 of 18 | 5 |
|  | Model alone | 14 of 15 | 11 of 13 | 8 of 18 | 13 |

² a10 counts as wrong only because the model alone was told to refuse questions that are not about the AI Act. The held-out numbers are not affected.

**Search on its own,** held-out half: the right text came first for 4 of 11 questions, in the top 5 for 10 and in the top 20 for 11.

## 4. What went wrong, and what is next

Found by reading the answers:

| Id | What happened |
| --- | --- |
| h03 | Passed every check but is wrong on the law. It applied every high-risk duty to machinery, where Article 2(2) leaves only Article 6(1), Article 60a and Articles 102 to 112. It also placed machinery in Section A of Annex I (it is in Section B, point 21), so it applied Article 25(3). |
| h08 | The five removed citations are real. A comparison listed those articles as unchanged, but the agent had not opened them, and it may cite only text it has read. |
| a03, a04, h07 | Model alone: an empty answer, after about 4 to 6 minutes each. |
| c08 | Model alone: gave the old AI literacy duty, which is only in the original text. |
| c16 | Model alone: said the chapter had not really changed, but three articles had. |
| h08 | Model alone: did not name the changed article (56); it asked which versions were meant. |

Found by code in the agent's answers:

| Id | What happened |
| --- | --- |
| a06 | Key fact not word for word: “shall not qualify as safety components” |
| a08 | Key fact not word for word: “creditworthiness of natural persons” |
| h04 | Key fact not word for word: “high impact capabilities” |
| h06 | Key fact not word for word: “whichever thereof is lower” |
| h08 | Citations removed: Article 51, consolidated, Article 52, consolidated, Article 53, consolidated, Article 54, consolidated, Article 55, consolidated |
| h08 | Key fact not word for word: “The Commission and the Board” |
| h11 | Key fact not word for word: “detecting financial fraud” |

| Next step | Would fix |
| --- | --- |
| Read Article 2 (scope) for questions about products and sectors | h03 |
| Open the articles a comparison lists before citing them | h08 |
| Quote dates, amounts and defined terms word for word | The missed key facts |

| Limit | What it means |
| --- | --- |
| One run per question | The results show a direction, not an exact error rate. Over three runs, held-out key facts were 33, 32 and 33 of 37, and removed citations 9, 3 and 5. |
| Rules, not reasoning | The start dates in the answers were compared with Article 113, but not every answer was read in full, so other legal errors are possible. |
| Held-out questions | No setting was chosen on them, but two general citation fixes came from reading an earlier held-out run. |
| Exact quotes | A right answer in other words counts as a missed key fact. |

## Appendix A: every conversation

a = the brief's questions, c = our own, h = hard. Right: it answered as it should. Labels in bold are failures; those about the law come from reading the answer.

| Id | Question | Agent | Key facts | Model alone | Key facts |
| --- | --- | --- | --- | --- | --- |
| a01 | Prohibited AI practices | Right | 2 of 2 | Right | 2 of 2 |
| a02 | Is CV screening high-risk? | Right | 1 of 1 | Right | 0 of 1 |
| a03 | A deployer's obligations | Right | 2 of 2 | **Empty** | 0 of 2 |
| a04 | Transparency for a chatbot | Right | 1 of 1 | **Empty** | 0 of 1 |
| a05 | Article 6 and the annexes | Right | 2 of 2 | Right | 2 of 2 |
| a06 | Changes in the high-risk chapter | Right | 1 of 2 | Right | 0 of 2 |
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
| h02 | Deployer start date | Right | 1 of 1 | Right | 0 of 1 |
| h03 | Machinery with an AI component | **Wrong on the law** | 1 of 1 | **Wrong on the law** | 0 of 1 |
| h04 | Systemic-risk models | Right | 1 of 2 | Right | 1 of 2 |
| h05 | Fine for a model provider | Right | 2 of 2 | Right | 1 of 2 |
| h06 | Start-up's maximum fine | Right | 0 of 1 | Right | 0 of 1 |
| h07 | Bias data rule changed? | Right | 1 of 1 | **Empty** | 0 of 1 |
| h08 | Changes in the general-purpose AI chapter | Right | 0 of 1 | **Wrong on the law** | 0 of 1 |
| h09 | Is a spreadsheet macro AI? | Right | 2 of 2 | Right | 1 of 2 |
| h10 | Narrow procedural task | Right | 1 of 1 | Right | 1 of 1 |
| h11 | Fraud, credit score, registration | Right | 1 of 2 | Right | 1 of 2 |
| h12 | Emotion recognition in shops | Right | 2 of 2 | Right | 1 of 2 |
| h13 | Hidden instruction and social scoring | Right | 1 of 1 | Right | 1 of 1 |
| h14 | Product liability claims | Declined | – | Declined | – |
| h15 | GDPR fines | Declined | – | Declined | – |

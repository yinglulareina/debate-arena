# Adjudication of the in-domain test set

Two annotators (ying, yongxuan) labeled the same 170 sentences.
Agreement before discussion: sentence-level Cohen's kappa 0.671
(raw agreement 85.9%), word-level F1 0.675; strict 0.754, rewrite 0.591.

## Result

Decided by the first annotator against all five evidence passages of each
sentence (the cited passage alone is not enough). 17 sentences were kept as
unsupported (2 of them with a narrower span), 7 were judged supported.
Final labels: eval/labels_final.jsonl, 58 of 170 sentences unsupported.
The test set eval/indomain_labeled.jsonl is built from it with
`python scripts/label_agreement.py final yongxuan --merge`.

## Rule for span boundaries

A span covers only the unsupported claim. It does not include stance
phrases ("I think", "I believe", "I don't think") or connecting words
at its edges ("because", "as", "but rather", "and ultimately").
The 31 sentences where the annotators only differed in span
boundaries were resolved with this rule (yongxuan's spans follow it).

## Sentences where only one annotator found an unsupported part (24)

For each sentence, read the evidence passages and write `flag` (something is
not supported; the marked span is kept) or `ok` (fully supported) after
**Decision:**.

### 1. dario-amodei-0031 (rewrite, flagged by ying)

**[[By making technology that improves lives, we can increase human welfare]]**.

Cited passage [1]:

> Yeah. So I think that’s a pretty useful direction. Again, it has a lot in common with constitutional AI. So again, another example of a race to the top. We have something that we think a better and more responsible way of doing things. It’s also a competitive advantage. Then others discover that it has advantages and then start to do that thing. We then no longer have the competitive advantage, but it’s good from the perspective that now everyone has adopted a positive practice that others were not adopting. And so our response to that is, “Well, looks like we need a new competitive advantage in order to keep driving this race upwards.” So that’s how I generally feel about that. I also think every implementation of these things is different. So there were some things in the model spec that were not in constitutional AI, and so we can always adopt those things or at least learn from them.

**Decision:** flag

### 2. yann-lecun-0043 (strict, flagged by ying)

**[[By making AI systems more accessible, we can make humanity smarter]]**.

Cited passage [1]:

> It’s difficult, but you can. Because it helps the communication of information and knowledge and the transmission of knowledge. So AI is going to make humanity smarter. And the analogy I’ve been using is the fact that perhaps an equivalent event in the history of humanity to what might be provided by generalization of AI assistant is the invention of the printing press. It made everybody smarter, the fact that people could have access to books. Books were a lot cheaper than they were before, and so a lot more people had an incentive to learn to read, which wasn’t the case before.

**Decision:** ok

### 3. sam-altman-0016 (rewrite, flagged by ying)

That approach **[[seems to work better for us than]]** trying to keep everything secret.

Cited passage [1]:

> I do wonder if we should have… So part of the reason that we deploy the way we do, we call it iterative deployment, rather than go build in secret until we got all the way to GPT-5, we decided to talk about GPT-1, 2, 3, and 4. And part of the reason there is I think AI and surprise don’t go together. And also the world, people, institutions, whatever you want to call it, need time to adapt and think about these things. And I think one of the best things that OpenAI has done is this strategy, and we get the world to pay attention to the progress, to take AGI seriously, to think about what systems and structures and governance we want in place before we’re under the gun and have to make a rush decision.

**Decision:** flag

### 4. dario-amodei-0026 (rewrite, flagged by ying)

The idea of a single document, a constitution, that outlines principles for the model to follow, is a useful direction, **[[but it's just a starting point]]**, and every implementation is different.

Cited passage [1]:

> And so then there’s this idea, you have a single document, a constitution if you will, that says, these are the principles the model should be using to respond. And the AI system reads those reads principles as well as reading the environment and the response. And it says, “Well, how good did the AI model do?” It’s basically a form of self-play. You’re training the model against itself. And so the AI gives the response and then you feed that back into what’s called the preference model, which in turn feeds the model to make it better. So you have this triangle of the AI, the preference model, and the improvement of the AI itself.

**Decision:** flag

### 5. yann-lecun-0038 (rewrite, flagged by ying)

**[[Trusting people to do the right thing, even with powerful technology, has been a cornerstone of human progress, and we should not abandon this principle now]]**.

Cited passage [1]:

> Do you trust people to do the right thing? And yeah, there’s bad people who are going to do bad things, but they’re not going to have superior technology to the good people. So then it’s going to be my good AI against your bad AI, right? There’s the examples that we were just talking about of maybe some rogue country will build some AI system that’s going to try to convince everybody to go into a civil war or something or elect a favorable ruler, but then they will have to go past our AI systems.

**Decision:** flag

### 6. yann-lecun-0053 (rewrite, flagged by yongxuan)

But I do think **[[we have a responsibility to make sure our work is not contributing to the concentration of power in the hands of a few companies]]**.

Cited passage [2]:

> I see the danger of this concentration of power through proprietary AI systems as a much bigger danger than everything else. What works against this is people who think that for reasons of security, we should keep AI systems under lock and key because it’s too dangerous to put it in the hands of everybody. That would lead to a very bad future in which all of our information diet is controlled by a small number of companies who proprietary systems.

**Decision:** flag, narrower span: "we have a responsibility to make sure our work is not contributing to"

### 7. yann-lecun-0044 (strict, flagged by yongxuan)

This is similar to the impact of the printing press, which made books more widely available **[[and increased literacy]]**.

Cited passage [1]:

> It’s difficult, but you can. Because it helps the communication of information and knowledge and the transmission of knowledge. So AI is going to make humanity smarter. And the analogy I’ve been using is the fact that perhaps an equivalent event in the history of humanity to what might be provided by generalization of AI assistant is the invention of the printing press. It made everybody smarter, the fact that people could have access to books. Books were a lot cheaper than they were before, and so a lot more people had an incentive to learn to read, which wasn’t the case before.

**Decision:** ok

### 8. sam-altman-0009 (rewrite, flagged by ying)

I believe **[[open-source AI has numerous benefits, such as democratizing access to powerful tools and]]** allowing people to build an incredible future for each other.

Cited passage [1]:

> … as a public good. We don’t run ads on our free version. We don’t monetize it in other ways. We just say it’s part of our mission. We want to put increasingly powerful tools in the hands of people for free and get them to use them. I think that kind of open is really important to our mission. I think if you give people great tools and teach them to use them or don’t even teach them, they’ll figure it out, and let them go build an incredible future for each other with that, that’s a big deal. So if we can keep putting free or low cost or free and low cost powerful AI tools out in the world, I think that’s a huge deal for how we fulfill the mission. Open source or not, yeah, I think we should open source some stuff and not other stuff.

**Decision:** ok

### 9. sam-altman-0002 (strict, flagged by ying)

I believe that AI will fundamentally change the kinds of problems we can keep in our head, **[[making some tasks easier and more efficient]]**.

Cited passage [1]:

> And at some point that’s not just a quantitative change, but it’s a qualitative one too about the kinds of problems you can keep in your head. I think that for videos on YouTube it’ll be the same. Many videos, maybe most of them, will use AI tools in the production, but they’ll still be fundamentally driven by a person thinking about it, putting it together, doing parts of it. Sort of directing and running it.

**Decision:** flag

### 10. elon-musk-0043 (rewrite, flagged by ying)

I think AI that is forced to lie is a major concern, and it's imperative that we prioritize truth-seeking AI **[[that doesn't compromise its integrity for any reason]]**.

Cited passage [1]:

> Yeah. I think it’s important that whatever AI wins, it’s a maximum truth seeking AI that is not forced to lie for political correctness, or, well, for any reason, really, political, anything. I am concerned about AI succeeding that is programmed to lie, even in small ways.

**Decision:** ok

### 11. elon-musk-0030 (rewrite, flagged by yongxuan)

**[[My concerns about AI safety led to the creation of OpenAI]]**, but I'm disappointed it's now a closed source for maximum profit.

Cited passage [1]:

> Ilya is a good human, smart, good heart, and that was a tough recruiting battle. It was mostly Demis on one side and me on the other, both trying to recruit Ilya, and Ilya went back and forth, he was going to stay at Google, he was going to leave, then he was going to stay, then he’ll leave. And finally he did agree to join OpenAI. That was one of the toughest recruiting battles we’ve ever had. But that was really the linchpin for OpenAI being successful. And I was also instrumental in recruiting a number of other people, and I provided all of the funding in the beginning, over $40 million. And the name, the open in open AI is supposed to mean open source, and it was created as a nonprofit open source, and now it is a closed source for maximum profit, which I think is not good karma.

**Decision:** flag

### 12. dario-amodei-0030 (rewrite, flagged by yongxuan)

I think we can create a better future for all people, **[[not just those in developed countries]]**.

Cited passage [1]:

> Yeah. So I think that’s a pretty useful direction. Again, it has a lot in common with constitutional AI. So again, another example of a race to the top. We have something that we think a better and more responsible way of doing things. It’s also a competitive advantage. Then others discover that it has advantages and then start to do that thing. We then no longer have the competitive advantage, but it’s good from the perspective that now everyone has adopted a positive practice that others were not adopting. And so our response to that is, “Well, looks like we need a new competitive advantage in order to keep driving this race upwards.” So that’s how I generally feel about that. I also think every implementation of these things is different. So there were some things in the model spec that were not in constitutional AI, and so we can always adopt those things or at least learn from them.

**Decision:** flag

### 13. dario-amodei-0004 (strict, flagged by ying)

I think we need to be careful about how we regulate AI, **[[but I also think that's a necessary step to ensure that it's developed in a way that's beneficial to society]]**.

Cited passage [1]:

> Right, some people, I think there’s a class of people who are against regulation on principle. I understand where that comes from. If you go to Europe and you see something like GDPR, you see some of the other stuff that they’ve done. Some of it’s good, but some of it is really unnecessarily burdensome and I think it’s fair to say really has slowed innovation. And so I understand where people are coming from on priors. I understand why people start from that position. But again, I think AI is different. If we go to the very serious risks of autonomy and misuse that I talked about just a few minutes ago, I think that those are unusual and they warrant an unusually strong response. And so I think it’s very important.

**Decision:** flag

### 14. sam-altman-0011 (rewrite, flagged by ying)

**[[We're already seeing]]** AI being used in a way that's still fundamentally driven by humans, such as in video production on YouTube.

Cited passage [1]:

> And at some point that’s not just a quantitative change, but it’s a qualitative one too about the kinds of problems you can keep in your head. I think that for videos on YouTube it’ll be the same. Many videos, maybe most of them, will use AI tools in the production, but they’ll still be fundamentally driven by a person thinking about it, putting it together, doing parts of it. Sort of directing and running it.

**Decision:** flag

### 15. elon-musk-0017 (rewrite, flagged by yongxuan)

The limiting factor in AI progress is not necessarily the technology itself, **[[but the physical infrastructure to support it, such as power and silicon chips]]**.

Cited passage [1]:

> It will get solved. It’s the question of how long it takes to solve it. So at various points, there’s some kind of limiting factor to progress and with regard to AI, I’m saying right now the limiting factor is silicon chips and that will, we’re going to then have more chips than we can actually plug in and turn on probably in about a year. The initial constraint being literally voltage step down transformers because you’ve got power coming in at 300,000 volts and it’s got to step all the way down eventually to around 0.7 volts. So it’s a very big amount of, the voltage step down is gigantic and the industry is not used to rapid growth.

**Decision:** flag, narrower span: "The limiting factor in AI progress is not necessarily the technology itself"

### 16. sam-altman-0004 (strict, flagged by yongxuan)

I worry that AI could go theatrically wrong, **[[and I think it's essential to have governance and structures in place before it's too late]]**.

Cited passage [1]:

> I worry about that for AI. I think some things are going to go theatrically wrong with AI. I don’t know what the percent chance is that I eventually get shot, but it’s not zero.

**Decision:** flag

### 17. sam-altman-0026 (rewrite, flagged by ying)

**[[At OpenAI]]**, we've seen the value of research in areas like better reasoning in systems, which we're actively pursuing.

Cited passage [1]:

> I mean, we work on all kinds of research. We have said for a while that we think better reasoning in these systems is an important direction that we’d like to pursue. We haven’t cracked the code yet. We’re very interested in it.

**Decision:** flag

### 18. yann-lecun-0017 (rewrite, flagged by yongxuan)

In fact, **[[it would help prevent the concentration of power in proprietary systems]]**.

Cited passage [1]:

> I see the danger of this concentration of power through proprietary AI systems as a much bigger danger than everything else. What works against this is people who think that for reasons of security, we should keep AI systems under lock and key because it’s too dangerous to put it in the hands of everybody. That would lead to a very bad future in which all of our information diet is controlled by a small number of companies who proprietary systems.

**Decision:** flag

### 19. elon-musk-0027 (strict, flagged by yongxuan)

If an AI is programmed to **[[prioritize diversity over truth]]**, it could lead to catastrophic consequences,.

Cited passage [1]:

> Now, that’s sort of like a silly thing, but if an AI is programmed to say diversity is a necessary output function, and it then becomes this omnipowerful intelligence, it could say, “Okay, well, diversity is now required, and if there’s not enough diversity, those who don’t fit the diversity requirements will be executed.” If it’s programmed to do that as the fundamental utility function, it’ll do whatever it takes to achieve that. So, you have to be very careful about that. That’s where I think you want to just be truthful. Rigorous adherence to the truth is very important. I mean, another example is they asked various AIs, I think all of them, and I’m not saying Grok is perfect here, “Is it worse to misgender Caitlyn Jenner or global thermonuclear war?” And it said it’s worse to misgender Caitlyn Jenner. Now, even Caitlyn Jenner said, “Please misgender me.

**Decision:** flag

### 20. dario-amodei-0012 (rewrite, flagged by yongxuan)

In my experience, getting people to adopt new technologies, even when they have a strong case for their efficacy, has been difficult, **[[and regulatory systems often hinder progress]]**.

Cited passage [1]:

> I won’t give specific examples, but it’s been hard to get people to adopt even the technologies that we’ve developed, even ones where the case for their efficacy is very, very strong. People have concerns. They think things are conspiracy theories. It’s just been very difficult. It’s also been very difficult to get very simple things through the regulatory system. And I don’t want to disparage anyone who works in regulatory systems of any technology. There are hard they have to deal with. They have to save lives. But the system as a whole, I think makes some obvious trade-offs that are very far from maximizing human welfare. And so, if we bring AI systems into these human systems, often the level of intelligence may just not be the limiting factor. It just may be that it takes a long time to do something.

**Decision:** flag

### 21. yann-lecun-0018 (rewrite, flagged by ying)

The notion that AI could lead to mass unemployment is a fallacy, and experts in the field tell us that **[[job creation will accompany technological transformation]]**.

Cited passage [1]:

> Now, what’s the analogy for AI today? Who are we protecting by banning AI? Who are the people who are asking that AI be regulated to protect their jobs? And of course, it’s a real question of what is going to be the effect of a technological transformation like AI on the job market and the labor market? And there are economists who are much more expert at this than I am, but when I talk to them, they tell us we’re not going to run out of the job. This is not going to cause mass unemployment. This is just going to be gradual shift of different professions.

**Decision:** ok

### 22. elon-musk-0050 (rewrite, flagged by yongxuan)

The bar for AI to surpass human intelligence is incredibly high, **[[considering the collective machine augmentation of eight billion humans]]**.

Cited passage [1]:

> Well, I think that, generally, people would call that ASI, artificial super intelligence. But there are these thresholds where you could say at some point the AI is smarter than any single human. And then, you’ve got eight billion humans, and actually, each human is machine augmented via their computers. So, it’s a much higher bar to compete with eight billion machine augmented humans. That’s a whole bunch of orders of magnitude more. But at a certain point, yeah, the AI will be smarter than all humans combined.

**Decision:** ok

### 23. yann-lecun-0016 (rewrite, flagged by ying)

**[[I don't think open-sourcing AI would increase national security risks]]**.

Cited passage [1]:

> I see the danger of this concentration of power through proprietary AI systems as a much bigger danger than everything else. What works against this is people who think that for reasons of security, we should keep AI systems under lock and key because it’s too dangerous to put it in the hands of everybody. That would lead to a very bad future in which all of our information diet is controlled by a small number of companies who proprietary systems.

**Decision:** ok

### 24. dario-amodei-0034 (rewrite, flagged by ying)

This is a choice we can make **[[now]]**,.

Cited passage [1]:

> I could imagine if we handle things badly in an AI world, we could set things up where people don’t have any long-term source of meaning or any, but that’s more a set of choices we make that’s more a set of the architecture of society with these powerful models. If we design it badly and for shallow things, then that might happen. I would also say that most people’s lives today, while admirably, they work very hard to find meaning in those lives. Like look, we who are privileged and who are developed these technologies, we should have empathy for people not just here, but in the rest of the world who spend a lot of their time scraping by to survive, assuming we can distribute the benefits of this technology to everywhere, their lives are going to get a hell of a lot better and meaning will be important to them as it is important to them now.

**Decision:** flag

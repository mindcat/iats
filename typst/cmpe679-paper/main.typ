#import "@preview/charged-ieee:0.1.4": ieee
#import "@preview/wrap-it:0.1.1": wrap-content
#import "@preview/lovelace:0.3.0": *
#import "@preview/penpo:0.1.0"

#let tok(string) = [_ #string _ (#penpo.pona.sitelen[#string]) ]
#penpo.nimi-ijo((Inli: "ilo nasin lawa ike"))

#show: ieee.with(
  title: [#tok("toki pona")$<->$ English:\ Small Corpus #strike[NLP] CLP],
  abstract: [
    The vast majority of languages are minimally documented; million word corpora (especially digitized) are a privilege of a relatively tiny list of languages. @fan_beyond_2020, @zhang_neural_2024 This means the reliability, accuracy, and thus accessibility of text (literature, media, and the broader internet) is inversely proportional to existing digital representation. Underrepresented languages are further marginalized, and any speakers of those languages are even less connected to the highly digitized, well-represented, and now mutually intelligible language communities. The technical challenge of limited text corpora and unusual linguistic characteristics is significant, and well represented by a novel constructed language, #tok("toki pona"). @pu, @fabbri_basic_2018, @huang_computational_2025 The goal is to train a model to translate #tok("toki pona") and English with higher accuracy than the current best performing models. @tp-gpt2, @tp-m2m100
  ],
  authors: (
    (
      name: "M. Elijah Wangeman" + sym.dagger,
      // department: [ECE PhD Student],
      // organization: [Rochester Institute of Technology],
      // location: [Rochester, NY],
      email: "maw4678@rit.edu"
    ),
    (
      name: "",
      department: [#super[#sym.dagger]ECE PhD Students],
      organization: [Rochester Institute of Technology],
      location: [Rochester, NY],
      // email: "yk4658@rit.edu"
    ),
    (
      name: "Yashar Khan" + sym.dagger,
      // department: [ECE PhD Student],
      // organization: [Rochester Institute of Technology],
      // location: [Rochester, NY],
      email: "yk4658@rit.edu"
    ),
  ),
  index-terms: ("", "transformer finetuning", "constructed languages", [#tok("toki pona")], "Dictionary-Hint Infused Encoder", "Corpus Aware Training (CAT)", "M2M100", "GPT2", "Optical Character Recognition (OCR)", "image segmentation"),
  bibliography: bibliography("refs.bib", full: true),
  figure-supplement: [Fig.],
)

#let colred(x) = text(fill: red, $#x$)


= Background

== #tok("toki pona")

Toki Pona (meaning "good talk" or "good language" ) is a constructed language created by Sonja Lang in 2001 as a philosophical and linguistic experiment in minimalism and contextual communication. The language features a highly regular, analytical grammar structure with no articles, noun cases, or conjugations. Instead, it relies on a heavily restricted vocabulary—originally 123 words and currently around 137—constructed from just 14 phonemes. Because of this limitation, complex ideas must be expressed through the composition of frequently used root words. For example, a city is described as a "house territory," a musical instrument is an "entertaining sound tool", and an argument is a "talk fight" #tok("toki utala"). Furthermore, word classes in Toki Pona are entirely fluid; a single root word can function as a noun, verb, adjective, or adverb depending entirely on its sequential position and the use of grammatical particles like #tok("li") (predicate marker), #tok("e") (direct object marker), and #tok("pi") (modifier grouping).

For natural language processing and machine translation, this extreme minimalism presents unique challenges for tokenization and vector space mapping . Because the vocabulary is so compact, sentences written in Toki Pona utilize a much larger percentage of the total dictionary compared to English, where a vast majority of words appear very infrequently in training corpora. However, because the language lacks inflection and word morphology to govern relationships between words, a single token's semantic embedding is highly volatile and dictated almost entirely by its surrounding context. This reliance on fluid word classes and heavy conceptual composition makes traditional syntactic translation techniques less feasible. Ultimately, a language model translating Toki Pona must possess a robust mechanism for tracking long-term context, as it has to comprehend all previously stated information to accurately infer the vague, contextual meaning of the next sentence.

=== #tok("ilo ante toki sitelen")

#table(
  columns: (1fr, 2fr),
  align: left,
  stroke: 0.5pt,
  [*toki pona*], [*english*],
  [#tok("ilo")], [tool, implement, machine, device],
  [#tok("ante")], [different, altered; modify; other],
  [#tok("sitelen")], [image, representation, symbol, mark, writing],
  [#tok("toki")], [communicate, say, think; conversation, story; language]
)

From the individual definitions, we may describe this concept as `written language altering machine`, or machine translator. The lossy translation of such a limited vocabulary makes the following interpretations equally valid:
+ `the translator is a sign language`
+ `the translator is printed`
+ `a sign language translator (interpreter)`
+ `a pencil is a sign language`
+ `the translator is a pen`

=== Challenging features

#table(
  columns: (1.5fr, 1fr, 1fr, 1fr),
  align: left,
  stroke: 0.5pt,
  [], [*toki pona*], [*english*], [*汉语*],
  [*Morphology*], [analytical], [synthetic], [analytical],
  [*\# Words*], [137], [15-30k], [10-20k],
  [*Corpora size*], [\<100k], [1-10B+], [35B+],
  [*Speakers*], [\<25k], [1.53B], [1.18B]
)

To demonstrate this, "machine translator" might be translated a number of ways, dependent on desired detail, complexity, and existing context:

- #tok("ilo pi ante toki") machine of changing language
- #tok("ilo pi toki ante") machine of language modifying
- #tok("lawa ilo li toki ante") machine mind is changing language $->$ `computer translator`
- #tok("ilo toki ante pi ilo nasin sona") machine language changer of machine knowledge growth $->$ `machine learning language translator`
- #tok("ilo toki ante pi toki pona e toki Inli") machine language changer of good language and 'English' language $->$ `translator of toki pona and english`
- #tok("ilo pi nasin sona ilo toki ante pi toki pona en toki Inli") machine \<of machine knowledge growth\> language changer \<of good language and 'English' language\> $->$ `machine learning translator of toki pona and english`

It's important to acknowledge that all of the above is simply a demonstration of expressing singular concepts in toki pona- there are no verbs or direct objects in the examples (no #tok("li") or #tok("e")), because the above are the analytical equivalent to precise vocabulary in an agglutinative language with a large vocabulary like English. The question of how to tokenize such sequences of morphemes that make up concepts is a core challenge of deep learning methodologies with analytical languages, and regardless of the solution guarantees input/output token sequences will not be 1:1.


== JayyyDayy
Fan et al. @fan_beyond_2020 demonstrated M2M-100, a multilingual many-to-many translation system covering 100 languages with up to 15.4 billion parameters. Their work showed that direct non-English translation outperforms pivoting through English. However, M2M-100 was designed for languages with millions of sentence pairs, whereas Toki Pona is a low-resource language with only around 100k tokens. 
JayyyDayyy @tp-m2m100 finetuned Meta's M2M-100 model on English/Toki Pona parallel bitexts sourced from Tetoeba.org. The approach leverages the model's massively multilingual pre-trained weights to jumpstart translation capabilities for a low-resource language like Toki Pona. An important feature of the approach is pseudo-grammar regularization. Since M2M-100 is a many-to-many translation model, pseudo-grammar correction can be achieved by setting both source and target languages to Toki Pona. For example, inputting the ungrammatical phrase _mi li toki e toki pona_ causes the model to automatically drop the illegal predicate marker, outputting the grammatically correct _mi toki e toki pona_.@tp-m2m100

== GPT-2 Finetuning (Adam McDaniel)
McDaniel @tp-gpt2 took a broader approach, creating a general Toki Pona language model, rather than just a translator. It was trained on a collated corpus of Toki Pona text extracted from magazines (_lipu tenpo_), encyclopedias (_Wikipesija_), blogs, and Tatoeba translations. Two base models were evaluated: DistilGPT2 (82M parameters) and standard GPT2 (117M parameters), chosen primarily for hardware constraints. The initial DistilGPT2 models quickly learned to generate grammatically correct Toki Pona, but failed to grasp semantic relevance, often generating random chains of on-topic text rather than following prompts or translating. The breakthrough came from transitioning to a GPT2 model pre-trained on the Alpaca instruction dataset, which drastically improved performance. The model learned to interpret the semantic meaning of instructions, allowing it to directly answer questions and accurately translate. @tp-gpt2

== Limitations of Existing Approaches
Both systems mentioned above have significant limitations. M2M-100 finetuning relies on a tokenizer trained across 100 natural languages, wasting vocabulary capacity on subwords that are irrelevant to Toki Pona. GPT-2 is a decoder-only architecture that is not suited for sequence-to-sequence translation. Most importantly, neither system explicitly uses Toki Pona's small, documented dictionary, which is a valuable asset of the language that makes NLP significantly easier. Additionally, if we replicated the methodology of the aforementioned projects @tp-gpt2, @tp-m2m100, we would almost certainly outperform them- Tatoeba has 25,000 more #tok("toki pona") sentence pairs, Wikipesija is now tok.wikipedia, officially part of the Wikipedia project, and continuing to grow fast, and many more long-form _accurate_ monolingual & bilingual sources exist, like #tok("su").



= Candidate Solution Architectures
== Standard Transformer 
An end-to-end encoder-decoder model relying entirely on self-attention mechanisms, removing the need for recurrence. @vaswani_attention_2023
The architecture is exceptionally effective at capturing long-range dependencies and contextual semantic relationships without explicit segmentation. This is ideal for Toki Pona, where meaning is highly dependent on surrounding context and fluid word classes. We can also make our own tokenization rules. However, standard Transformers are notoriously data-hungry and computationally expensive. Without a pre-trained base to jump off of, training from scratch on Toki Pona's limited corpus (\<100k tokens) poses a severe risk of overfitting.

== Unsupervised NMT (UNMT)
A translation architecture trained using only monolingual corpora by mapping source and target sentences into a shared latent space. @lample_unsupervised_2018
This completely eliminates the bottleneck of parallel (translated) datasets. We can scrape massive amounts of monolingual Toki Pona text from Discord, blogs, and magazines, and train the model using de-noising auto-encoding and iterative back-translation. However, UNMT relies on an adversarial discriminator to align language distributions, which can be highly unstable to train. It also requires a reliable word-by-word bilingual dictionary to jumpstart the first iteration, which can be messy due to Toki Pona's compound phrases.

== Corpus-Aware Training (CAT)
A custom architecture where each training example is explicitly appended with a corpus-specific tag (e.g., `<lipu-tenpo>`, `<tatoeba>`, `<discord>`) to inject metadata directly into the training pipeline. @liao_optimal_2025
This allows the model to inherently learn the quality, domain, and nuances between different data sources. During inference, we can dynamically force the model to generate high-quality text by decoding with a specific "high quality" tag (like <#tok("lipu tenpo")> or <#tok("su")>). However, from-scratch training with CAT might segment an already tiny dataset too much across various tags. Usually requires a secondary "Optimal CAT" (OCAT) fine-tuning step on a small golden dataset to prevent domain fragmentation.

== Dictionary-Hint Infused Encoder
Taking inspiration from the necessity of dictionary hints in low-resource prompting, we can design a custom encoder that natively concatenates phrase-level dictionary definitions of rare words directly into the input stream alongside the text. @khoboko_optimizing_2025 
This model directly addresses Toki Pona's compounding nature. By explicitly feeding contextual semantic definitions into the encoder (e.g., defining how a rare English word maps to a multi-word Toki Pona concept), we drastically reduce the model's burden of learning rare mappings from scratch. There are, as always, some trade offs. For example, it modifies the standard input pipeline and increases sequence length, raising computational overhead. It also requires maintaining an external, highly accurate bilingual dictionary rule-set (luckily, a standardized english$->$toki pona dictionary #tok("ku") exists) to generate the hints during both training and live inference.

= Solution Architecture
== Dictionary Knowledge Injection
Chen et all. @chen_dictbert_2022 proposed DictBERT, enhancing pre-trained language models with dictionary knowledge through contrastive learning. During the pre-training stage of the model, they inject dictionary descriptions through two different processes: first, dictionary entry prediction, which involves recovering masked entry words from their definitions. Second, entry description discrimination, which involves using synonyms and antonyms as contrastive pairs to improve entry representations. During fine-tuning, DictBERT is used as a plugin knowledge base to retrieve knowledge for identified entries in an input sequence and infuse them into the input to enhance its representation via an extra-hop attention mechanism. When evaluated on BERT-large, DictBERT achieved improvements of 0.5% on NER, 2.9% on relation extraction, 9% on CommonsenseQA, 7.1% on OpenBookQA, and 3.3% average on GLUE. This demonstrated that dictionary knowledge is more effective and easier to acquire than knowledge-graph based approaches. 

Khoboko et al. @khoboko_optimizing_2025 showed that custom prompt engineering with dictionary hints for low-resource African languages yielded improved translation quality when fine-tuning large language models. This line of research can be extended to instead integrate dictionary hints directly into the encoder of a from-scratch translation model, rather than using them as prompts or retrieval mechanisms. 

== Our Architecture
As of right now, we propose a Dictionary-Hint Infused Encoder (*DHIE*) as the best architecture for this problem. Since mapping Toki Pona to English is a fundamentally one-to-many problem, due to the compounding nature of the language, dictionary hints tackle this problem by providing the encoder with an explicit understanding of how English words map to Toki Pona constructions. Since Toki Pona is a small language with 137 core words, the model does not need to learn from the 100k tokens of data, and can rather learn from a curated dictionary, reducing computational overhead. Additionally, since the language is so small, maintaining an accurate hint dictionary should not pose a significant problem.





== Beyond Minimum Viable Product

A previous project @shavian used 
- Comic bubble image segmentation model (YOLOv8 finetune) $->$  moondream for OCR on each speech bubble $->$ English to Shavian transliteration (not ML) $->$ iffy reconstruction with PIL.#footnote[See Appendix B for details.]
- If we are productive with getting our translator working, it would be very fun to set up a vision pipeline to segment images into the #tok("sitelen pona") glyphs, which are distinctive and easy to train even an MNIST style simple CNN classifier on.
- Custom dataset could be obtained by using the many #tok("sitelen pona") fonts, rendering them in various randomized alterations and angles as 28x28 bitmaps or grayscale, then the segmentation model just has to treat each glyph similarly, before feeding it to our translator! 

= Appendix

== Wikipesija #tok("sitelen pona") excerpt @wikipesija

#penpo.nimi-ijo((Inli: "insa n li ijo"), lili: none)
#penpo.nimi-ijo((Masi: "mun alasa sinpin ijo"), lili: 1)
#penpo.nimi-ijo((Wikipesija: "wile ilo kon ilo pona esun sona ilo jan ale"), lili: 1)
#penpo.nimi-ijo(
  lili: none, (
    Sola: "suno o lukin ala",
    Mekuliju: "majuna e kule uta li insa jasima uta",
    Tela: "toki e lon ala",
    Olinpu: "o lukin insa nena pona unpa",
    Mon: "ma open nena",
    Mewika: "moku esun weka ilo kalama awen",
    Elopa: "esun lawa olin pona awen",
    Losi: "lanpan oko sewi insa",
    Nijon: "nasin ijo jan olin n",
    Loma: "lawa olin mi awen",
    Imalasi: "insa ma ala lon akesi suno ilo",
    Sonko: "soko open ni kiwen o",
    Insanjuwisi: "ilo nasin sona awen nena jo uta wile ilo sona ilo",
    Popo: "pi o pi o",
    Temo: "tawa e mi o",
  ))

#penpo.pona.sitelen()[#set par(justify: true)
  suno mi la, mun Masi (toki Inli: "#penpo.esc[Mars]") /sp/
  li mun nanpa tu tu lon weka suno Sola. /sp/
  ona li lili nanpa tu. mun Masi la mun Mekuliju taso li lili. /sp/
  ma Tela la, ona li lili. ma pi mun Masi li jo e kiwen mute. /sp/
  ona li lete li jo e kon lili. /sp/
  ona li loje lukin la, nimi ante ona li "mun loje". /sp/
  telo li lon ala ma Masi. taso, kiwen telo lete li lon. /sp/
  ona li jo e nena ma suli. /sp/
  nena ma Olinpu Mon li nena ma nanpa wan lon /sp/
  ma Masi lon kulupu mun suno. /sp/]


== Shavian (𐑖𐑱𐑝𐑾𐑯) Calvin & Hobbes transliteration pipeline @shavian

#figure(
  image("img/c&h.webp"),
)

#figure(
  image("img/c&h_seg.webp"),
)

#figure(
  grid(
    columns: 3, // Specifies two columns
    gutter: 5mm, // Adds spacing between columns
    image("img/c&h_bubble_1.png", width: 100%),
    image("img/c&h_bubble_2.png", width: 100%),
    image("img/c&h_bubble_3.png", width: 100%)
  ),
)

#figure(
  image("img/c&h_shavian.png"),
)
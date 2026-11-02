#import "@preview/diatypst:0.7.1": *
#import "@preview/penpo:0.1.0"

#penpo.nimi-ijo((Inli: "ilo nasin lawa ike"))

#let tok(string) = [_ #string _ (#penpo.pona.sitelen[#string]) ]

#show: slides.with(
  title: [English $<->$ #tok("toki pona"): Small Corpus #strike[NLP] CLP], // Required
  subtitle: [CMPE 679 Project: Limited Corpus Translation],
  date: datetime(day: 24, month: 2, year: 2026).display("[month repr:long] [day], [year]"),
  authors: ("M. Elijah Wangeman & Yashar Khan"),

  // Optional Styling (for more / explanation see in the typst universe)
  ratio: 16/9,
  layout: "medium",
  title-color: rgb("#F76902"),
  toc: true,
)

#set heading(numbering: "1.1")

== Problem Statement

/ *Context & Purpose*:The vast majority of languages are minimally documented- million word corpora (especially digitized) are a privilege of a relatively tiny list of languages. @fan_beyond_2020, @zhang_neural_2024
/ *Technical Challenge*: Limited text corpora and several challenging linguistic characteristics. @pu, @fabbri_basic_2018, @huang_computational_2025
/ *Objective*:Train a model to translate a novel constructed language, #tok("toki pona"), with higher accuracy than the current best performing models. @tp-gpt2, @tp-m2m100

= Background

== #tok("toki pona") background
- *toki pona* is a constructed (artificial) language, originally conceived in 2001 by Sonja Lang, as a philosophical and linguistic experiment in minimalism and contextual communication. @pu
- *Only \~137 words*, analytic, and necessarily vague/highly contextual, using only 14 sounds. 
- *Fluid Word Classes*: A single word can function as a noun, verb, adjective, or adverb. Its role is dictated by its position and grammatical particles like `li` (predicate marker), `e` (direct object marker), and `pi`. @pu
- Concepts are expressed through the composition of these frequently used root words. e.g., an argument is a "talk fight", or #tok("toki utala").

== #tok("ilo ante toki sitelen")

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

=== written language altering machine $->$ machine translator
#tok("ilo ante sitelen toki") may also be translated as...

#quote(block: true)[the translator is a sign language]
#quote(block: true)[the translator is printed]
#quote(block: true)[a sign language translator (interpreter)]
#quote(block: true)[a pencil is a sign language]
#quote(block: true)[the translator is a pen]

== Challenging characteristics

We already see many of the challenges we will face, though.

#table(
  columns: (1.5fr, 1fr, 1fr, 1fr),
  align: left,
  stroke: 0.5pt,
  [], [*toki pona*], [*english*], [*汉语*],
  [*morphological typology*], [analytical], [synthetic], [analytical],
  [*educated L1 passive word recognition (\# words)*], [N/A (137)], [15-30k], [10-20k],
  [*corpora available (\# tokens)*], [\<100k morphemes], [1-10+ billion words], [35+ billion morphemes],
  [*speakers*], [\<25 thousand], [1.53 billion], [1.18 billion]
)

While "machine translator" might be translated a number of ways, depending on detail, complexity, and existing context...

- #tok("ilo pi ante toki") machine of changing language
- #tok("ilo pi toki ante") machine of language modifying

If we need more detail...

- #tok("lawa ilo li toki ante") machine mind is changing language $->$ *computer translator*
- #tok("ilo toki ante pi ilo nasin sona") machine language changer of machine knowledge growth $->$ *machine learning language translator*
- #tok("ilo toki ante pi toki pona e toki Inli") machine language changer of good language and 'English' language $->$ *translator of toki pona and english*
- #tok("ilo pi nasin sona ilo toki ante pi toki pona en toki Inli") machine \<of machine knowledge growth\> language changer \<of good language and 'English' language\> $->$ *machine learning translator of toki pona and english*

*Remember, there are no verbs or direct objects here (no #tok("li") or #tok("e")), so ALL of the above are single words. What does that mean for token lengths of equivalent phrases?*



= Existing Approaches: Transformer Finetuning

== M2M100 (JayyyDayyy) @tp-m2m100
- *Model Architecture*: Utilizes a fine-tuned version of Meta AI's massively multilingual M2M100 (418M parameters) model.
- *Transfer Learning*: Leverages the model's massively multilingual pre-trained weights to jumpstart translation capabilities for a low-resource language like Toki Pona.
- *Training Data*: The model was fine-tuned specifically on English/Toki Pona parallel bitexts sourced from Tatoeba.org.
- *Grammar Regularization*: Because it is a many-to-many translation model, pseudo-grammar correction can be achieved by setting both the source and target languages to Toki Pona. 
  - *Example Correction*: Inputting the ungrammatical phrase #tok("mi li toki e toki pona") will automatically drop the illegal predicate marker, outputting #tok("mi toki e toki pona").

#figure(
  image("img/hface.png"),
)

== GPT2 (Adam McDaniel) @tp-gpt2
#quote(block: true)[NOT JUST A TRANSLATOR]
- *Datasets*: Trained on a collated corpus of Toki Pona text extracted from magazines (*lipu tenpo*), encyclopedias (*Wikipesija*), blogs, and Tatoeba translations.
- *Base Models Evaluated*: Experimented with DistilGPT2 (82M parameters) and standard GPT2 (117M parameters) to fit within hardware constraints.
- *Initial Roadblocks*: The initial DistilGPT2 models quickly learned to generate grammatically correct Toki Pona, but failed to grasp semantic relevance, often generating random chains of on-topic text rather than following prompts or translating.
- *Instruction Tuning Breakthrough*: Transitioning to a GPT2 model pre-trained on the Alpaca instruction dataset drastically improved performance. The model learned to interpret the semantic meaning of instructions, allowing it to directly answer questions and accurately translate. 

#figure(
  image("img/gpt2.png", width: 55%),
  caption: [GPT2 Architecture. @gpt2-arch-img]
)

= Solution Architecture

== Scratch or finetuning?

- If we replicated the methodology of the aforementioned projects @tp-gpt2, @tp-m2m100, we would almost certainly outperform them- Tatoeba has 25,000 more #tok("toki pona") sentence pairs, Wikipesija is now tok.wikipedia, officially part of the Wikipedia project, and continuing to grow fast, and many more long-form _accurate_ monolingual & bilingual sources exist, like #tok("su"). 
  - Not innovative or solving a problem, and doesn't fix any of the flaws- you're not making a #tok("toki pona") fluent model, you're just teaching a multilingual or English model how to tokenize (probably not idiomatically) #tok("toki pona").
// === Our own architecture
// - Alternatively, 

// @vaswani_attention_2023, @khoboko_optimizing_2025, @liao_optimal_2025, @lample_unsupervised_2018


=== Our own architecture
- Alternatively, we can train custom architectures entirely from scratch to better address #tok("toki pona")'s unique minimalism, avoiding the linguistic biases and tokenization inefficiencies of pre-trained English-centric models.

== 1: Standard Transformer 
- *Concept*: An end-to-end encoder-decoder model relying entirely on self-attention mechanisms, removing the need for recurrence. @vaswani_attention_2023
- *Pros*: Exceptionally effective at capturing long-range dependencies and contextual semantic relationships without explicit segmentation. This is ideal for Toki Pona, where meaning is highly dependent on surrounding context and fluid word classes. We can also make our own tokenization rules.
- *Cons*: Standard Transformers are notoriously data-hungry and computationally expensive. Without a pre-trained base to jump off of, training from scratch on Toki Pona's limited corpus (\<100k tokens) poses a severe risk of overfitting.

== 2: Unsupervised NMT (UNMT)
- *Concept*: A translation architecture trained using *only monolingual corpora* by mapping source and target sentences into a shared latent space. @lample_unsupervised_2018
- *Pros*: Completely eliminates the bottleneck of parallel (translated) datasets. We can scrape massive amounts of monolingual Toki Pona text from Discord, blogs, and magazines, and train the model using denoising auto-encoding and iterative back-translation.
- *Cons*: The architecture relies on an adversarial discriminator to align language distributions, which can be highly unstable to train. It also requires a reliable word-by-word bilingual dictionary to jumpstart the first iteration, which can be messy due to Toki Pona's compound phrases.

== 3: Corpus-Aware Training (CAT)
- *Concept*: A custom architecture where each training example is explicitly appended with a corpus-specific tag (e.g., `<lipu-tenpo>`, `<tatoeba>`, `<discord>`) to inject metadata directly into the training pipeline. @liao_optimal_2025
- *Pros*: Allows the model to inherently learn the quality, domain, and nuances between different data sources. During inference, we can dynamically force the model to generate high-quality text by decoding with a specific "high quality" tag (like <#tok("lipu tenpo")> or <#tok("su")>).
- *Cons*: From-scratch training with CAT might segment an already tiny dataset too much across various tags. Usually requires a secondary "Optimal CAT" (OCAT) fine-tuning step on a small golden dataset to prevent domain fragmentation.

== 4: Dictionary-Hint Infused Encoder
- *Concept*: Taking inspiration from the necessity of dictionary hints in low-resource prompting, we can design a custom encoder that natively concatenates phrase-level dictionary definitions of rare words directly into the input stream alongside the text. @khoboko_optimizing_2025
- *Pros*: Directly addresses Toki Pona's compounding nature. By explicitly feeding contextual semantic definitions into the encoder (e.g., defining how a rare English word maps to a multi-word Toki Pona concept), we drastically reduce the model's burden of learning rare mappings from scratch.
- *Cons*: Modifies the standard input pipeline and increases sequence length, raising computational overhead. It also requires maintaining an external, highly accurate bilingual dictionary rule-set (luckily, a standardized english$->$toki pona dictionary #tok("ku") exists) to generate the hints during both training and live inference.

== Our Proposed Architecture
- We are heavily leaning towards implementing a *Dictionary-Hint Infused Encoder* 
- *Why?*
  - Mapping English vocabulary to Toki Pona is a one-to-many problem, due to the compounding nature of the language. Dictionary hints tackle this problem by providing the encoder explicit understanding of how English words map to Toki Pona constructions.
  - The model then doesn't need to learn from thousands of tokens of data and can rather learn from a curated dictionary, reducing computational overhead.
  - Since Toki Pona's a very small language that is well documented, maintaining an accurate hint dictionary isn't very hard.
  

== Beyond MVP

=== Calvin & Hobbes in Shavian

- A few years ago, for fun and to practice with PyTorch, I cobbled together a pipeline that used mostly existing tools.
  - Comic bubble image segmentation model (YOLOv8 finetune) $->$  moondream for OCR on each speech bubble $->$ English to Shavian transliteration (not ML) $->$ iffy reconstruction with PIL

#figure(
  image("img/c&h.webp"),
)

#figure(
  image("img/c&h_seg.webp"),
)

#figure(
  grid(
    columns: 2, // Specifies two columns
    gutter: 5mm, // Adds spacing between columns
    image("img/c&h_bubble_1.png", width: 70%),
    image("img/c&h_bubble_2.png"),
    image("img/c&h_bubble_3.png")
  ),
)

#figure(
  image("img/c&h_shavian.png"),
)

=== Google Translate camera for #tok("sitelen pona")?

#table(columns: (60%, 40%), stroke: none)[
  #set text(weight: "regular")
  - If we are productive with getting our translator working, it would be very fun to set up a vision pipeline to segment images into the #tok("sitelen pona") glyphs, which are distinctive and easy to train even an MNIST style simple CNN classifier on.
  - Custom dataset could be obtained by using the many #tok("sitelen pona") fonts, rendering them in various randomized alterations and angles as 28x28 bitmaps or grayscale, then the segmentation model just has to treat each glyph similarly, before feeding it to our translator! 
][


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
]

// == Overcoming Data Scarcity
// - Standard Natural Machine Translation (NMT) models require millions of parallel sentences, but Toki Pona has less than 100k available morphemes in standard corpora.
// - / *Back-Translation*: To augment the dataset, we can use monolingual Toki Pona text scraped from online forums, blogs, and the *lipu tenpo* magazine.
// - An initial target-to-source model translates this monolingual data into English, generating synthetic English-Toki Pona pairs to continuously train the main model.
// - Unsupervised Neural Machine Translation (UNMT) can also be leveraged to learn from a shared latent space without relying solely on parallel data.

// == Existing Approaches

// = Syntactic Pre-Processing
// == Resolving Ambiguity with Parsing
// - Because Toki Pona lacks morphological inflection (words don't change form based on tense or number), syntactic ambiguity is incredibly high.
// - / *Earley Parser*: Before feeding text into a neural network, we process Toki Pona sentences using an Earley context-free parsing algorithm to generate hierarchical structures [11, 12].
// - / *Heuristic Scoring*: We apply algorithms to assign specific Part-of-Speech (POS) tags (`NOUN`, `TVERB`, `PREP`) to each word.
// - Explicitly tagging fluid words (e.g., marking if `tawa` is being used as a preposition "to" or a transitive verb "to move") drastically reduces the neural network's translation errors.

// = Model Selection & Fine-Tuning
// == Parameter-Efficient Fine-Tuning (PEFT)
// - Training an entire translation model from scratch on small datasets leads to severe overfitting.
// - / *The Solution*: Start with a powerful pre-trained Large Language Model (LLM) like Mistral 7B, which outperforms larger models like LLaMA 2 13B on reasoning and contextual tasks.
// - / *QLoRA*: We utilize Quantized Low-Rank Adaptation (QLoRA) to fine-tune the model. 
// - This Parameter-Efficient Fine-Tuning (PEFT) method freezes the vast majority of the model's weights and only updates a small subset of parameters, drastically reducing memory usage while maintaining high accuracy.

// = Prompt Engineering
// == In-Context Learning (ICL) Strategy
// - The formatting of the prompt used to query the LLM is the most critical factor for translation success in low-resource settings.
// - / *Equal Sign Formatting*: Research shows that providing examples formatted with an equal sign (e.g., `[Source Sentence] = [Target Sentence]`) yields the highest average BLEU scores.
// - / *Long-Shot Prompting*: Instead of zero-shot (no examples), we use "long-shot" In-Context Learning by placing 5 to 10 translation examples directly inside the prompt before asking the model to translate the target sentence.

// == Dictionary Hints for Rare Concepts
// - Because Toki Pona uses compound root words to describe complex English vocabulary, LLMs often struggle without explicit definitions.
// - / *Custom Prompting*: We use an "Equal Sign ICL Dictionary Hint" approach.
// - Alongside translation examples, the prompt explicitly defines complex combinations or rare words contextually before requesting the final output.
// - *Example structure*: `Input: [Sentence]. Hint: In this context, the word understanding means "sona". Output: [Translation]`.

// = Conclusion
// == Evaluation & Next Steps
// - Evaluating translation for analytical constructed languages requires multiple metrics:
//   - *BLEU*: Measures exact n-gram overlaps. Helpful, but overly penalizes valid structural variations.
//   - *chrF++ / F1-Score*: Evaluates chunk and frame-level translations, better matching human evaluation for morphologically unique languages.
//   - *G-Eval*: Uses mean cosine similarity between embeddings to prove that even if exact words differ, the semantic meaning was successfully preserved by the LLM.
// - *Conclusion*: A hybrid approach combining Earley parsing, Mistral 7B PEFT, and long-shot dictionary prompts provides the state-of-the-art methodology for Toki Pona machine translation.


// = Background

// == 



// = Solution



// == Constructed Language Processing (CLP)

// / *Block title*: Block description.

// - Bullet point

// - #penpo.pona.sitelen[toki pona]

// - #tok("toki pona")


= Bibliography

== References

#bibliography("refs.bib", full: true)
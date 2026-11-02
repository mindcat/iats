#import "@preview/diatypst:0.7.1": *
#import "@preview/penpo:0.1.0"
#import "@preview/neural-netz:0.3.0": *
#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge

#import fletcher.shapes: house, hexagon

#penpo.nimi-ijo((Inli: "ilo nasin lawa ike"))

#let tok(string) = [_ #string _ (#penpo.pona.sitelen[#string]) ]

#show: slides.with(
  title: [English $<->$ #tok("toki pona"): Progress Update], // Required
  subtitle: [CMPE 679 Project: Limited Corpus Translation],
  date: datetime(day: 16, month: 4, year: 2026).display("[month repr:long] [day], [year]"),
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
/ *Objective*: Build a deep learning pipeline from vision (sitelen pona) to English, including transformer based translation, convolutional glyph recognition, and image segmentation.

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
// #tok("ilo ante sitelen toki") may also be translated as...

// #quote(block: true)[the translator is a sign language]
// #quote(block: true)[the translator is printed]
// #quote(block: true)[a sign language translator (interpreter)]
// #quote(block: true)[a pencil is a sign language]
// #quote(block: true)[the translator is a pen]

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



= Methodology

== #tok("ilo sitelen") app

#figure(
  grid(
    columns: 5, // Specifies two columns
    // gutter: 5mm, // Adds spacing between columns
    image("img/translate-og.PNG", height: 90%),
    image("img/translate-og-ma.PNG", height: 90%),
    image("img/dict.PNG", height: 90%),
    image("img/dict-kala.PNG", height: 90%),
    image("img/dict-kasi.PNG", height: 90%),
  ),
)

== Pipeline

#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge
#import fletcher.shapes: house, hexagon, pill
// #set page(width: auto, height: auto, margin: 5mm, fill: white)
// #set text(font: "New Computer Modern")

#let blob(pos, label, tint: white, ..args) = node(
	pos, align(center, label),
	width: 32mm, // Reduced slightly to fit 8 nodes across a slide
	fill: tint.lighten(60%),
	stroke: 1pt + tint.darken(20%),
	corner-radius: 5pt,
	..args,
)

// The scale function lets you uniformly shrink the diagram for presentation slides
#align(center)[
  #scale(x: 60%, y: 60%)[
    #diagram(
    	spacing: 10pt,
    	cell-size: (28mm, 15mm), // X-spacing is 28mm, Y-spacing is 15mm
    	edge-stroke: 1pt,
    	edge-corner-radius: 5pt,
    	mark-scale: 70%,

    	// Input (Far Left)
    	blob((1,-1), [*Input Image*\ Camera Feed], tint: red, shape: house.with(angle: 10deg), width: auto),
    	edge((1,-1), (1,0), "-|>"),

    	// Model 1: Object Detection
    	blob((1,0), [*1. Object Detector*\ YOLO Glyph &\ Cartouche Finder], tint: blue),
    	edge((1,0), (2,0), "-|>"),

    	// Intermediate Data Map
    	blob((2,0), [*Glyph Point Map*\ `[x, y, size, cart]` \ + crops], tint: gray, shape: pill, width: 50mm),

    	// Split Paths (Up to Heuristic, Down to CNN)
    	edge((2,0), (3,-1), "-|>"),
    	edge((2,0), (3,1), "-|>", label: $forall$),

    	// Path A: Grouping (Heuristic - Top)
    	blob((3,-1), [*Heuristic Grouping*\ Find lines, paragraphs,\ & reading order], tint: orange),

    	// Path B: Classification (CNN - Bottom)
    	blob((3,1), [*2. CNN Classifier*\ 140-class Model\ (28x28 Patches)], tint: blue),

    	// Merge Edges
    	edge((3,-1), (4,0), "-|>"),
    	edge((3,1), (4,0), "-|>"),

    	// Reassembly
    	blob((4,0), [*Sequence Reassembly*\ Map classified glyphs\ to logical order], tint: yellow, shape: hexagon),
    	edge((4,0), (5,0), "-|>"),

    	// Cartouche Processing
    	blob((5.5,0), [*Post-Processing*\ Proper adjectives], tint: orange),
    	edge((5.5,0), (7,0), "-|>"),

    	// Model 3: Edge Translation
    	blob((7,0), [*3. Edge MT Model*\ TranslateGemma,\ QWEN-MT, etc.], tint: blue, width: auto),
    	edge((7,0), (7,1.5), "-|>"),

    	// Final Output (Far Right)
    	blob((7,1.5), [*Final Output*\ Translated String], tint: green, shape: house.with(angle: 30deg), width: auto),
    )
  ]
]

= Solution



// == Image Segmentation

// === Use a YOLOv8 model to select 

== Glyph Recognition

#let layers = (
  (
    type: "input",
    name: "I",
    // Make sure to swap this with one of your generated dataset images!
    image: image("img/sample.png", scaling: "pixelated"), 
    height: 4.8,
    depth: 4.8,
    label: "input",
    channels: (1, 28), // 1 channel, 28x28 spatial
    show-connection: true,
  ),
  (
    type: "conv",
    name: "C1",
    widths: (1.0,), // Visually wider to represent 32 channels
    height: 4.8,
    depth: 4.8,
    label: "k = 3", // kernel_size=3
    channels: (32, 28), // padding=1 keeps spatial size at 28x28
    offset: 2.0,
    legend: "Convolution+ReLU",
  ),
  (
    type: "pool",
    height: 2.4, // MaxPool halves the dimensions to 14x14
    depth: 2.4,
    offset: 0.5,
  ),
  (
    type: "conv",
    name: "C2",
    widths: (2.0,), // 64 channels, visually twice as thick as C1
    height: 2.4,
    depth: 2.4,
    label: "k = 3", 
    channels: (64, 14), // padding=1 keeps spatial size at 14x14
    offset: 1.5,
  ),
  (
    type: "pool",
    height: 1.2, // MaxPool halves the dimensions to 7x7
    depth: 1.2,
    offset: 0.5,
  ),
  (
    type: "fc",
    label: "Flatten",
    channels: (256,), // 64 * 7 * 7 flat features into 256 nodes
    height: 6.0,      // Visually tall to represent the dense 256 vector
    depth: 0.3,
    offset: 1.5,
    legend: "Fully Connected+ReLU+Dropout",
  ),
  (
    type: "fc",
    label: "",
    channels: (140,), // Outputting to your 140 classes
    height: 4.0,      // Scaled down relative to the 256 layer
    depth: 0.3,
    offset: 0.8,
  ),
  (
    // Added the Softmax layer here to reflect the CoreML pipeline fix!
    type: "softmax",
    label: "softmax",
    height: 4.0,
    depth: 0.3,
    offset: 1.0,
  ),
)

#draw-network(
  layers,
  show-legend: true,
  show-relu: true,
)

=== Generate then train on artificial (not AI) data

#figure(
  image("img/iats_glyph_out.png"),
)

```
Compressing and saving 670000 images to data/5.0k-28px-03-10-04:13.npz...

Training on device: mps
Epoch 01/10 | Train Loss: 1.1193 | Val Loss: 0.2629 | Val Accuracy: 92.53%
Epoch 02/10 | Train Loss: 0.4966 | Val Loss: 0.1610 | Val Accuracy: 95.31%
Epoch 03/10 | Train Loss: 0.3779 | Val Loss: 0.1246 | Val Accuracy: 96.17%
Epoch 04/10 | Train Loss: 0.3192 | Val Loss: 0.0914 | Val Accuracy: 97.29%
Epoch 05/10 | Train Loss: 0.2818 | Val Loss: 0.0846 | Val Accuracy: 97.48%
Epoch 06/10 | Train Loss: 0.2557 | Val Loss: 0.0733 | Val Accuracy: 97.77%
Epoch 07/10 | Train Loss: 0.2362 | Val Loss: 0.0715 | Val Accuracy: 97.78%
Epoch 08/10 | Train Loss: 0.2227 | Val Loss: 0.0589 | Val Accuracy: 98.21%
Epoch 09/10 | Train Loss: 0.2101 | Val Loss: 0.0594 | Val Accuracy: 98.11%
Epoch 10/10 | Train Loss: 0.2026 | Val Loss: 0.0546 | Val Accuracy: 98.30%
Model saved to models/98.30%-5k-03-10-04:55.pth
```

=== Convert to MLPackage with CoreML

#figure(
  image("img/mlpackage.png"),
)

- Only 1.7 MB and real-time on iOS with the iPhone 17. 

=== In the app

#figure(
  grid(
    columns: 5, // Specifies two columns
    // gutter: 5mm, // Adds spacing between columns
    image("img/draw-esun.PNG", height: 90%),
    image("img/draw-kasi.PNG", height: 90%),
    image("img/draw-tawa.PNG", height: 90%),
    image("img/draw-pini.jpg", height: 90%),
    image("img/draw-ilo.PNG", height: 90%),
  ),
)


== Machine Translation

=== TranslateGemma (3) $->$ Gemma 4  (finetuning)

- *TranslateGemma* is a suite of translation models built on top of Gemma 3
- It was trained through Supervised Fine-Tuning of Gemma 3 on a mix of human translated texts and synthetic data produced by Gemini, and then through an RL phase using metrics like AutoMQM
- Capable of efficiently translating 55 languages, with error rates dropping by over 30% in some cases over Gemma 3
- *Gemma 4* is the newest (\<2 weeks old, very inconvenient for us) suite of models released by Google, and its highest performing model to date
- Supports context up to 256k tokens, excels at audio and visual processing, and is capable of efficiently translating over 140 languages
- Gemma 4 has outperformed other strong models like GPT and DeepSeek v4.

#figure(
  image("img/gemma4.png"),
)

=== Attention Maps

#figure(
  grid(
    columns: 2, // Specifies two columns
    gutter: 5mm, // Adds spacing between columns
    image("img/IMG_0432.PNG", height: 80%),
    image("img/attn-workers.png", height: 80%),
  ),
)

#figure(
  grid(
    columns: 2, // Specifies two columns
    gutter: 5mm, // Adds spacing between columns
    image("img/IMG_0433.PNG", height: 90%),
    image("img/IMG_0434.PNG", height: 90%),
  ),
)

= Future Work

== Final Steps

- Transfer the point extraction model (modified YOLOv8) to an MLPackage and have it running on edge.

- Finish our migration towards Gemma 4 and quantify the capabilities of our finetunings of Gemma 4, TranslateGemma, M2M100 (previous approach), and Qwen-MT, especially on-device.

- Refactor the app as necessary and release it on TestFlight.

#image("img/icon.png", width: 30%)

// == Scratch or finetuning?

// - If we replicated the methodology of the aforementioned projects @tp-gpt2, @tp-m2m100, we would almost certainly outperform them- Tatoeba has 25,000 more #tok("toki pona") sentence pairs, Wikipesija is now tok.wikipedia, officially part of the Wikipedia project, and continuing to grow fast, and many more long-form _accurate_ monolingual & bilingual sources exist, like #tok("su"). 
//   - Not innovative or solving a problem, and doesn't fix any of the flaws- you're not making a #tok("toki pona") fluent model, you're just teaching a multilingual or English model how to tokenize (probably not idiomatically) #tok("toki pona").
// // === Our own architecture
// // - Alternatively, 

// // @vaswani_attention_2023, @khoboko_optimizing_2025, @liao_optimal_2025, @lample_unsupervised_2018


// === Our own architecture
// - Alternatively, we can train custom architectures entirely from scratch to better address #tok("toki pona")'s unique minimalism, avoiding the linguistic biases and tokenization inefficiencies of pre-trained English-centric models.

// == 1: Standard Transformer 
// - *Concept*: An end-to-end encoder-decoder model relying entirely on self-attention mechanisms, removing the need for recurrence. @vaswani_attention_2023
// - *Pros*: Exceptionally effective at capturing long-range dependencies and contextual semantic relationships without explicit segmentation. This is ideal for Toki Pona, where meaning is highly dependent on surrounding context and fluid word classes. We can also make our own tokenization rules.
// - *Cons*: Standard Transformers are notoriously data-hungry and computationally expensive. Without a pre-trained base to jump off of, training from scratch on Toki Pona's limited corpus (\<100k tokens) poses a severe risk of overfitting.

// == 2: Unsupervised NMT (UNMT)
// - *Concept*: A translation architecture trained using *only monolingual corpora* by mapping source and target sentences into a shared latent space. @lample_unsupervised_2018
// - *Pros*: Completely eliminates the bottleneck of parallel (translated) datasets. We can scrape massive amounts of monolingual Toki Pona text from Discord, blogs, and magazines, and train the model using denoising auto-encoding and iterative back-translation.
// - *Cons*: The architecture relies on an adversarial discriminator to align language distributions, which can be highly unstable to train. It also requires a reliable word-by-word bilingual dictionary to jumpstart the first iteration, which can be messy due to Toki Pona's compound phrases.

// == 3: Corpus-Aware Training (CAT)
// - *Concept*: A custom architecture where each training example is explicitly appended with a corpus-specific tag (e.g., `<lipu-tenpo>`, `<tatoeba>`, `<discord>`) to inject metadata directly into the training pipeline. @liao_optimal_2025
// - *Pros*: Allows the model to inherently learn the quality, domain, and nuances between different data sources. During inference, we can dynamically force the model to generate high-quality text by decoding with a specific "high quality" tag (like <#tok("lipu tenpo")> or <#tok("su")>).
// - *Cons*: From-scratch training with CAT might segment an already tiny dataset too much across various tags. Usually requires a secondary "Optimal CAT" (OCAT) fine-tuning step on a small golden dataset to prevent domain fragmentation.

// == 4: Dictionary-Hint Infused Encoder
// - *Concept*: Taking inspiration from the necessity of dictionary hints in low-resource prompting, we can design a custom encoder that natively concatenates phrase-level dictionary definitions of rare words directly into the input stream alongside the text. @khoboko_optimizing_2025
// - *Pros*: Directly addresses Toki Pona's compounding nature. By explicitly feeding contextual semantic definitions into the encoder (e.g., defining how a rare English word maps to a multi-word Toki Pona concept), we drastically reduce the model's burden of learning rare mappings from scratch.
// - *Cons*: Modifies the standard input pipeline and increases sequence length, raising computational overhead. It also requires maintaining an external, highly accurate bilingual dictionary rule-set (luckily, a standardized english$->$toki pona dictionary #tok("ku") exists) to generate the hints during both training and live inference.

// == Our Proposed Architecture
// - We are heavily leaning towards implementing a *Dictionary-Hint Infused Encoder* 
// - *Why?*
//   - Mapping English vocabulary to Toki Pona is a one-to-many problem, due to the compounding nature of the language. Dictionary hints tackle this problem by providing the encoder explicit understanding of how English words map to Toki Pona constructions.
//   - The model then doesn't need to learn from thousands of tokens of data and can rather learn from a curated dictionary, reducing computational overhead.
//   - Since Toki Pona's a very small language that is well documented, maintaining an accurate hint dictionary isn't very hard.
  

// == Beyond MVP

// === Calvin & Hobbes in Shavian

// - A few years ago, for fun and to practice with PyTorch, I cobbled together a pipeline that used mostly existing tools.
//   - Comic bubble image segmentation model (YOLOv8 finetune) $->$  moondream for OCR on each speech bubble $->$ English to Shavian transliteration (not ML) $->$ iffy reconstruction with PIL

// #figure(
//   image("img/c&h.webp"),
// )

// #figure(
//   image("img/c&h_seg.webp"),
// )

// #figure(
//   grid(
//     columns: 2, // Specifies two columns
//     gutter: 5mm, // Adds spacing between columns
//     image("img/c&h_bubble_1.png", width: 70%),
//     image("img/c&h_bubble_2.png"),
//     image("img/c&h_bubble_3.png")
//   ),
// )

// #figure(
//   image("img/c&h_shavian.png"),
// )

// === Google Translate camera for #tok("sitelen pona")?

// #table(columns: (60%, 40%), stroke: none)[
//   #set text(weight: "regular")
//   - If we are productive with getting our translator working, it would be very fun to set up a vision pipeline to segment images into the #tok("sitelen pona") glyphs, which are distinctive and easy to train even an MNIST style simple CNN classifier on.
//   - Custom dataset could be obtained by using the many #tok("sitelen pona") fonts, rendering them in various randomized alterations and angles as 28x28 bitmaps or grayscale, then the segmentation model just has to treat each glyph similarly, before feeding it to our translator! 
// ][


// #penpo.nimi-ijo((Inli: "insa n li ijo"), lili: none)
// #penpo.nimi-ijo((Masi: "mun alasa sinpin ijo"), lili: 1)
// #penpo.nimi-ijo((Wikipesija: "wile ilo kon ilo pona esun sona ilo jan ale"), lili: 1)
// #penpo.nimi-ijo(
//   lili: none, (
//     Sola: "suno o lukin ala",
//     Mekuliju: "majuna e kule uta li insa jasima uta",
//     Tela: "toki e lon ala",
//     Olinpu: "o lukin insa nena pona unpa",
//     Mon: "ma open nena",
//     Mewika: "moku esun weka ilo kalama awen",
//     Elopa: "esun lawa olin pona awen",
//     Losi: "lanpan oko sewi insa",
//     Nijon: "nasin ijo jan olin n",
//     Loma: "lawa olin mi awen",
//     Imalasi: "insa ma ala lon akesi suno ilo",
//     Sonko: "soko open ni kiwen o",
//     Insanjuwisi: "ilo nasin sona awen nena jo uta wile ilo sona ilo",
//     Popo: "pi o pi o",
//     Temo: "tawa e mi o",
//   ))

// #penpo.pona.sitelen()[#set par(justify: true)
//   suno mi la, mun Masi (toki Inli: "#penpo.esc[Mars]") /sp/
//   li mun nanpa tu tu lon weka suno Sola. /sp/
//   ona li lili nanpa tu. mun Masi la mun Mekuliju taso li lili. /sp/
//   ma Tela la, ona li lili. ma pi mun Masi li jo e kiwen mute. /sp/
//   ona li lete li jo e kon lili. /sp/
//   ona li loje lukin la, nimi ante ona li "mun loje". /sp/
//   telo li lon ala ma Masi. taso, kiwen telo lete li lon. /sp/
//   ona li jo e nena ma suli. /sp/
//   nena ma Olinpu Mon li nena ma nanpa wan lon /sp/
//   ma Masi lon kulupu mun suno. /sp/]
// ]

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
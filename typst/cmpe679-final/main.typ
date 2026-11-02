#import "@preview/charged-ieee:0.1.4": ieee
#import "@preview/wrap-it:0.1.1": wrap-content
#import "@preview/lovelace:0.3.0": *
#import "@preview/penpo:0.1.0"
#import "@preview/neural-netz:0.3.0": *
#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge

#let tok(string) = [_ #string _ (#penpo.pona.sitelen[#string]) ]
#penpo.nimi-ijo((Inli: "ilo nasin lawa ike"))

#show: ieee.with(
  title: [#tok("toki pona")$<->$ English:\ Small Corpus #strike[NLP] CLP],
  abstract: [
    // The vast majority of languages are minimally documented; million word corpora (especially digitized) are a privilege of a relatively tiny list of languages. @fan_beyond_2020, @zhang_neural_2024 This means the reliability, accuracy, and thus accessibility of text (literature, media, and the broader internet) is inversely proportional to existing digital representation. Underrepresented languages are further marginalized, and any speakers of those languages are even less connected to the highly digitized, well-represented, and now mutually intelligible language communities. The technical challenge of limited text corpora and unusual linguistic characteristics is significant, and well represented by a novel constructed language, #tok("toki pona"). @pu, @fabbri_basic_2018, @huang_computational_2025 The goal is to train a model to translate #tok("toki pona") and English with higher accuracy than the current best performing models. @tp-gpt2, @tp-m2m100
    The vast majority of languages are minimally documented; million-word corpora (especially digitized ones) are a privilege of a relatively tiny list of languages @fan_beyond_2020, @zhang_neural_2024. This lack of resources presents a significant technical challenge for natural language processing, compounded by limited text corpora and unique, challenging linguistic characteristics @pu, @fabbri_basic_2018, @huang_computational_2025. The objective of this work is to build a comprehensive deep learning pipeline to bridge this gap for the constructed language Toki Pona. This pipeline is designed to translate directly from vision (the sitelen pona writing system) to English, encompassing image segmentation, convolutional glyph recognition, and transformer-based machine translation.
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
  index-terms: ("", "transformer finetuning", "constructed languages", [#tok("toki pona")], "M2M100", "GPT2", "TranslateGemma", "Gemma 4", "Qwen-MT", "Optical Character Recognition (OCR)", "image segmentation"),
  bibliography: bibliography("refs.bib", full: true),
  figure-supplement: [Fig.],
)

#let colred(x) = text(fill: red, $#x$)







// = Candidate Solution Architectures
// == Standard Transformer 
// An end-to-end encoder-decoder model relying entirely on self-attention mechanisms, removing the need for recurrence. @vaswani_attention_2023
// The architecture is exceptionally effective at capturing long-range dependencies and contextual semantic relationships without explicit segmentation. This is ideal for Toki Pona, where meaning is highly dependent on surrounding context and fluid word classes. We can also make our own tokenization rules. However, standard Transformers are notoriously data-hungry and computationally expensive. Without a pre-trained base to jump off of, training from scratch on Toki Pona's limited corpus (\<100k tokens) poses a severe risk of overfitting.

// == Unsupervised NMT (UNMT)
// A translation architecture trained using only monolingual corpora by mapping source and target sentences into a shared latent space. @lample_unsupervised_2018
// This completely eliminates the bottleneck of parallel (translated) datasets. We can scrape massive amounts of monolingual Toki Pona text from Discord, blogs, and magazines, and train the model using de-noising auto-encoding and iterative back-translation. However, UNMT relies on an adversarial discriminator to align language distributions, which can be highly unstable to train. It also requires a reliable word-by-word bilingual dictionary to jumpstart the first iteration, which can be messy due to Toki Pona's compound phrases.

// == Corpus-Aware Training (CAT)
// A custom architecture where each training example is explicitly appended with a corpus-specific tag (e.g., `<lipu-tenpo>`, `<tatoeba>`, `<discord>`) to inject metadata directly into the training pipeline. @liao_optimal_2025
// This allows the model to inherently learn the quality, domain, and nuances between different data sources. During inference, we can dynamically force the model to generate high-quality text by decoding with a specific "high quality" tag (like <#tok("lipu tenpo")> or <#tok("su")>). However, from-scratch training with CAT might segment an already tiny dataset too much across various tags. Usually requires a secondary "Optimal CAT" (OCAT) fine-tuning step on a small golden dataset to prevent domain fragmentation.

// == Dictionary-Hint Infused Encoder
// Taking inspiration from the necessity of dictionary hints in low-resource prompting, we can design a custom encoder that natively concatenates phrase-level dictionary definitions of rare words directly into the input stream alongside the text. @khoboko_optimizing_2025 
// This model directly addresses Toki Pona's compounding nature. By explicitly feeding contextual semantic definitions into the encoder (e.g., defining how a rare English word maps to a multi-word Toki Pona concept), we drastically reduce the model's burden of learning rare mappings from scratch. There are, as always, some trade offs. For example, it modifies the standard input pipeline and increases sequence length, raising computational overhead. It also requires maintaining an external, highly accurate bilingual dictionary rule-set (luckily, a standardized english$->$toki pona dictionary #tok("ku") exists) to generate the hints during both training and live inference.

// = Solution Architecture
// == Dictionary Knowledge Injection
// Chen et all. @chen_dictbert_2022 proposed DictBERT, enhancing pre-trained language models with dictionary knowledge through contrastive learning. During the pre-training stage of the model, they inject dictionary descriptions through two different processes: first, dictionary entry prediction, which involves recovering masked entry words from their definitions. Second, entry description discrimination, which involves using synonyms and antonyms as contrastive pairs to improve entry representations. During fine-tuning, DictBERT is used as a plugin knowledge base to retrieve knowledge for identified entries in an input sequence and infuse them into the input to enhance its representation via an extra-hop attention mechanism. When evaluated on BERT-large, DictBERT achieved improvements of 0.5% on NER, 2.9% on relation extraction, 9% on CommonsenseQA, 7.1% on OpenBookQA, and 3.3% average on GLUE. This demonstrated that dictionary knowledge is more effective and easier to acquire than knowledge-graph based approaches. 

// Khoboko et al. @khoboko_optimizing_2025 showed that custom prompt engineering with dictionary hints for low-resource African languages yielded improved translation quality when fine-tuning large language models. This line of research can be extended to instead integrate dictionary hints directly into the encoder of a from-scratch translation model, rather than using them as prompts or retrieval mechanisms. 

// == Our Architecture
// As of right now, we propose a Dictionary-Hint Infused Encoder (*DHIE*) as the best architecture for this problem. Since mapping Toki Pona to English is a fundamentally one-to-many problem, due to the compounding nature of the language, dictionary hints tackle this problem by providing the encoder with an explicit understanding of how English words map to Toki Pona constructions. Since Toki Pona is a small language with 137 core words, the model does not need to learn from the 100k tokens of data, and can rather learn from a curated dictionary, reducing computational overhead. Additionally, since the language is so small, maintaining an accurate hint dictionary should not pose a significant problem.





// == Beyond Minimum Viable Product

// A previous project @shavian used 
// - Comic bubble image segmentation model (YOLOv8 finetune) $->$  moondream for OCR on each speech bubble $->$ English to Shavian transliteration (not ML) $->$ iffy reconstruction with PIL.#footnote[See Appendix B for details.]
// - If we are productive with getting our translator working, it would be very fun to set up a vision pipeline to segment images into the #tok("sitelen pona") glyphs, which are distinctive and easy to train even an MNIST style simple CNN classifier on.
// - Custom dataset could be obtained by using the many #tok("sitelen pona") fonts, rendering them in various randomized alterations and angles as 28x28 bitmaps or grayscale, then the segmentation model just has to treat each glyph similarly, before feeding it to our translator! 



// = Intro 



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


= Methodology


== Pipeline

The proposed system utilizes a multi-stage, end-to-end processing pipeline, as can be seen in @pl, to transform raw visual inputs into translated English text. Individual models within this pipeline, particularly models 2 (@m2) and 3 (@m3) can be used elsewhere for independent features (draw-to-search, English to #tok("toki pona") translation) within the app.

#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge
#import fletcher.shapes: house, hexagon, pill
#let blob(pos, label, tint: white, ..args) = node(
	pos, align(center, label),
	width: 32mm, // Reduced slightly to fit 8 nodes across a slide
	fill: tint.lighten(60%),
	stroke: 1pt + tint.darken(20%),
	corner-radius: 5pt,
	..args,
)


#figure(
// The scale function lets you uniformly shrink the diagram for presentation slides
align(center)[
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
],
scope: "parent",
placement: auto,
caption: []
) <pl>




= Results

== Model 1: YOLOv8 Glyph Pointer <m1>

The first phase of the pipeline relies on a modified YOLOv8 model for image segmentation and object detection. By processing a live camera feed (at 3 frames per second on edge; there is a lot of room for optimization) or static input image, the model is tasked with accurately drawing bounding boxes around individual sitelen pona glyphs and cartouches. This generates an intermediate mapping of crops and point coordinates (`[x, y, size, cartouche status]`) which allows the system to determine logical reading order via heuristic grouping#footnote[Originally there was a page-size figure that rendered each of these stages (points, crop, fitting glyph-lines and blocks of glyphs to the input image), but it was removed to take the paper under 5 pages.] while concurrently passing the isolated symbols to the classifier.

// === Heuristic Grouping



== Model 2: CNN Glyph Classifier <m2>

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


#figure(
  draw-network(
  layers,
  show-legend: true,
  show-relu: true,
  scale: 54%
),
caption: [Convolutional Neural Network architecture for 140-class sitelen pona recognition.]) <cnn>

To identify the extracted glyphs, a custom CNN (whose layers are rendered in @cnn) was architected to classify 28x28 pixel patches into 140 distinct sitelen pona classes. To circumvent a lack of training data, the model was trained entirely on a large, artificially generated dataset consisting of 670,000 images compressed into a `.npz` file. 

During training on an MPS device over 10 epochs, the network demonstrated consistent improvements, ending with a validation loss of 0.0546 and a validation accuracy of 98.30%. To ensure real-time performance on-device, the pipeline was converted to an MLPackage using CoreML. The resulting model footprint is incredibly lightweight at only 1.7 MB, easily supporting real-time edge execution on mobile devices.

== Model 3: Finetuned Multilingual Transformer <m3>

The final step addresses the challenging sequence-to-sequence machine translation mapping. Initial implementation relied on TranslateGemma, a suite of translation models fine-tuned from Gemma 3 using both human-translated texts and Gemini-generated synthetic data, followed by reinforcement learning using AutoMQM. TranslateGemma efficiently processes 55 languages while performing well across standardized metrics, but also maintains some translation ability demonstrated across a further 40 languages due to it's broad training corpus. The model's competence across unsupervised domains meant the finetuning could use both sentence-pairs and monolingual data to maximize TranslateGemma's fluency in Toki Pona. To improve accuracy, the finetuning was replicated with Qwen-MT and Gemma 4 upon it's release.

In evaluating the translation efficacy across these models, the full 29-billion parameter Gemma 4 outperforms both Qwen-MT and TranslateGemma, with Qwen-MT generally demonstrating superior contextual retention over the Gemma 3-based TranslateGemma. However, it is crucial to note that this performance hierarchy is heavily skewed by the unquantized, GPU optimized G4 model. When scaling down to the heavily quantized versions of Gemma 4 required for on-device edge execution, the parameter counts become much more comparable to the baseline Qwen-MT and TranslateGemma models. Consequently, the performance gap narrows significantly, necessitating further benchmarking to determine the true optimal balance of speed, memory footprint, and translation accuracy#footnote[Very difficult to measure in a language we do not speak.] in a mobile environment.

= Conclusion

This research demonstrates a pipeline for translating sitelen pona into English. The system processes camera input through three stages. An object detection model isolates glyphs. A convolutional neural network classifies the crops into a text sequence. A transformer model translates the sequence into English. All have been achieved independently on an iPhone 17 running iOS 26.3. This architecture resolves the tokenization and context mapping problems of the language. Converting the models for edge execution allows the application to process translations locally on hardware. The project establishes a framework for applying machine learning to low-resource languages.

== Future Work

The future work is expected to occupy the upcoming Summer because author M. Elijah is eager to release the application onto Testflight so the experienced, fluent, and technical users of Toki Pona who maintain #link("https://tokipona.net/")[tokipona.net] and several related tools that have been vital to this project can provide feedback on the capability of the pipeline and it's components. Primarily the focus is on a comprehensive refactoring of the ilo sitelen iOS application architecture to robustly support multiple machine translation backends. Specifically, the application will be updated to seamlessly integrate and execute quantized versions of TranslateGemma, Gemma 4, and Qwen-MT directly on-device. A core feature of this refactor will be the implementation of a dynamic model-switching interface, allowing users to toggle between these three transformer models at runtime. This will not only empower users to select the optimal model for their specific hardware constraints but will also facilitate large-scale, qualitative feedback and A/B testing of edge-model translation accuracy once the application is deployed to fluent beta testers via TestFlight.

= Appendix

== App Screenshots

See @app1 and @app2.

#figure(
  grid(
    columns: 5,
    image("img/translate-og.PNG", width: 90%),
    image("img/translate-og-ma.PNG", width: 90%),
    image("img/dict.PNG", width: 90%),
    image("img/dict-kala.PNG", width: 90%),
    image("img/dict-kasi.PNG", width: 90%),
  ),
  caption: [ilo sitelen iOS application: Interface views for the translator pipeline and dictionary definitions.],
  scope: "parent",
  placement: auto
) <app1>

#figure(
  grid(
    columns: 5, 
    image("img/draw-esun.PNG", width: 90%),
    image("img/draw-kasi.PNG",  width: 90%),
    image("img/draw-tawa.PNG",  width: 90%),
    image("img/draw-pini.jpg", width: 90%),
    image("img/draw-ilo.PNG", width: 90%),
  ),
  caption: [On-device PencilKit interface utilizing the localized CoreML model for real-time sitelen pona drawing recognition.],
  scope: "parent",
  placement: auto
) <app2>

== Links

The repository for working on the models is #link("https://github.com/mindcat/iats")[mindcat/iats] on Github: #link("https://github.com/mindcat/iats").

The repository for the iOS application (buildable via Xcode on any computer running MacOS) is #link("https://github.com/mindcat/ilo-sitelen")[mindcat/ilo-sitelen] on GitHub: #link("https://github.com/mindcat/ilo-sitelen"). 
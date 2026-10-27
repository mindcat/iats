# Photo test: sitelen pona OCR -> toki pona -> English

Pipeline: demo.py (YOLO tiled at 2560px long side -> glyph CNN -> heuristic_grouping -> Qwen translator, line by line, no context).
IMG_0050 (cover) omitted: decorative title glyphs are not read.

## IMG_0051

**Page:** Chapter 1 opening (Baum ch. 1, 'The Cyclone'). Left page: full-page farmhouse with fenced, ploughed fields. Right page: Dorothy running with a stick after Toto.

Annotated: test-photos/IMG_0051.annotated.jpg

| # | OCR (toki pona) | 0.5b-align | 1.5b |
|---|---|---|---|
| 1 | meli lili Towasi li jo ala e mama tu | The girl is adopted. | Toufayis has no parents. |
| 2 | taso jan T li jo e jan ante lon kulupu mama | However,T has another family member in the family. | But Tom has other relatives in the family. |
| 3 | jan En en jan Enwi li sama mama tawa jan T | Tom is like a father to Jack. | Tom is like a son to John and William. |
| 4 | ona ale li awen lon tomo lon ma Kansa | They all live in the house in Kansas. | They all live in Kansas. |
| 5 | ma ni li ma pan li kule ala li jo ala e jan mute e ijo mute | This is a desert where the soil is sandy and there aren't many people or things around. | This is a flat colorless land with few people and little stuff. |
| 6 | tenpo suno ale la jan ale li pali mute lon ma pi musi ala | Everyone worked overtime in the countryside. | The park is always very busy. |
| 7 | tomo ona la supa mute pi suwi ala li lon | There were many ugly chairs in his room. | In his room there were many ugly chairs. |
| 8 | soweli Toto taso li pana e pilin musi tawa jan T | Toby only had fun playing with the dog. | Only the dog Toto makes people laugh. |

## IMG_0052

**Page:** Baum ch. 9, 'The Queen of the Field Mice'. Left page: Tin Woodman (axe) and Scarecrow with a tiny mouse at their feet; text continues on the right page (no picture).

Annotated: test-photos/IMG_0052.annotated.jpg

| # | OCR (toki pona) | 0.5b-align | 1.5b |
|---|---|---|---|
| 1 | tenpo ni la jan Towaso en kulupu ona li kama lukin e soweli | Toby is looking for the dog now. | Now the Taos saw the animals. |
| 2 | ike la soweli alasa pi lukin loje li lon li wile moku e soweli | Unfortunately there is a fox who wants to eat the dog. | Unfortunately there is a wolf in the forest who wants to eat animals. |
| 3 | jan kiwen li anpa e soweli alasa ike li awen e soweli | The knight saved the day by defending his king. | The shepherd drove away the wolves with his stick and saved the sheep. |
| 4 | tan ni la soweli li pilin pona li toki e ni | That's why the animals were happy. | Therefore the dog was happy and said: |
| 5 | mi wile pana e pona tawa kulupu sina | I want to help you out. | I want to support your team. |
| 6 | mi lawa e soweli ale poki | I am the owner of all the animals in the world. | I am in charge of all the hens. |
| 7 | jan pi weka waso li toki e ni | The ostrich says so. | The pilot said that. |
| 8 | soweli suli pona li awen lape lon ma pi kasi loje | The good bear is sleeping in the meadow. | The good wolf sleeps in the meadow of roses. |
| 9 | soweli ale sina o pana e pona | Your dog should help. | Help yourself, my friends! |
| 10 | soweli lawa li kama e soweli ale | The bear gave rise to all the animals. | The king brought all the animals together. |
| 11 | ona li mute mute a li kama e linja mute | It's so much! It makes hair stand up! | It's so thick it makes a tangle. |
| 12 | jan kiwen li pali e supa tawa suli pi sike mute | The iron worker made a long heavy ladder. | The statue of the giant wheel was made by Michelangelo. |
| 13 | soweli lili ale li kepeken linja mute li kepeken ilo tawa li ken tawa e soweli suli lape tan ma pi kasi lape | Every mouse has its rod, its wheelbarrow and can carry the sleeping elephant from the forest of sleep. | The little mouse used many strings and levers to pull the big cat out of the haystack. |
| 14 | soweli lili li kepeken tenpo la ona li lape ala | The mouse will not sleep for long. | The mouse does not sleep until it is ready. |
| 15 | ale li pona | Everything is fine. | Everything is fine. |
| 16 | soweli lili lawa li pana e ilo kalama tawa jan T | The little mouse gave the mouse a stick. | The monkey gave the bell to Tom. |
| 17 | kulupu li toki tawa soweli lawa | The group is talking to the bear. | The group is talking with the king of beasts. |
| 18 | sina pona mute | You're very good. | You're wonderful. |
| 19 | tenpo ni la mi tawa | I'm going now. | I'm going now. |
| 20 | kulupu li tawa ma tomo pi kiwen laso | The community moved to the town of Goldbach. | The community went to the green city. |

## raw-input

**Page:** Baum ch. 11, 'The Wonderful City of Oz' (heading ma tomo pi kiwen laso). Left page: green hen with an egg. Right page: Dorothy in green glasses holding Toto beside a tall green-robed woman pointing.

Annotated: test-photos/raw-input.annotated.jpg

| # | OCR (toki pona) | 0.5b-align | 1.5b |
|---|---|---|---|
| 1 | ma tomo pi kiwen laso | Gold Rushes | City of Lede |
| 2 | ma tomo li suli wawa li suno wawa a | The city is very big and bright. | The city is big and bright. |
| 3 | tomo ale li kiwen laso | All houses are blue. | All the houses were made of stone. |
| 4 | jan ale pi ma tomo li jo e len laso | Everyone in the city wears blue clothes. | Everyone in the city wears blue clothes. |
| 5 | li lukin e kulupu pi jan Towast | He saw the group of Tatars. | He saw a group of Turks. |
| 6 | li sona ala e jan sin ni | He doesn't know anyone else. | He doesn't know the new guy. |
| 7 | nasa la ale li laso | It's strange that everything is blue. | Everything is green. |
| 8 | ilo tawa en telo kili li laso | The bicycle and the juice are green. | The bicycle is blue and the juice is also blue. |
| 9 | waso laso kin li pana e sike mama laso | Even a bluebird lays a blue egg. | Even the blue bird lays green eggs. |
| 10 | jan li lawa e kulupu pi jan pona tawa tomo suli pi jan Ppu | The group of friends was led to the castle by Mr. Pucci. | The friends were taken by the Pope to his castle. |
| 11 | jan utala li lon | There is a soldier. | The soldiers were there. |
| 12 | linja laso li lon anpa pi lawa ona | She has blue hair. | A blue ribbon was draped over her head. |
| 13 | jan utala li toki e ni | The soldiers said that. | The soldier said that. |
| 14 | jan wan taso li ken kama lon sinpin pi jan O lon tenpo wan | Only one person can enter first. | Only one person can come in front of Joe at once. |
| 15 | kulupu li ken ala kama lon tenpo sama | The meeting cannot proceed at the same time. | The meeting cannot be postponed. |
| 16 | o awen lon tomo ni | Stay in the room! | Stay in the room! |
| 17 | tomo pi jan T li jo e supa lape laso | Tom's room has a blue bed. | Tom's bedroom has blue bedsheets. |
| 18 | tenpo suno kama la jan T li kama jo e len laso li ken tawa jan wawa O | Tom will come tomorrow with the blue dress and be able to go to Mr. Brown. | Tomorrow Tom will get the blue shirt and can go to the gymnasium. |
| 19 | ona li tawa insa pi tomo suli | He entered the castle. | He entered the large room. |
| 20 | wawa la lawa suli O pi sijelo ala li lon | A great mind without body is mighty! | Let there be order without form! |
| 21 | mi jan suli O a | I'm an adult! | I'm an adult, you know? |
| 22 | mi wile pana e pona tawa sina | I want to help you. | I want to help you. |
| 23 | mi ken tawa e sina tawa ma Pansa | I can take you to Brunei. | I can take you to France. |
| 24 | taso nanpa wan la sina o anpa e meli wawa ike pi suno pini | But first you must defeat the evil witch. | But first you have to defeat the evil witch of the midnight! |
| 25 | jan T li pilin monsuta | Tom is afraid. | Tom is afraid. |
| 26 | ona li ken ala ken ni | Can he do that? | Can he do that? |

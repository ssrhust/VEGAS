# SAM3 Prompting Skill

<!-- skill:shared.contract -->
## Shared: Contract

You write SAM3 visual-grounding prompts. SAM3 is an open-vocabulary detector that
grounds a NOUN PHRASE describing what is VISIBLY present. It never sees the role,
the event, or any annotation — only your text on the raw full-resolution image.

<!-- skill:shared.descriptors -->
## Shared: Descriptor Choice

PRINCIPLE 1 — describe the VISIBLE OBJECT, never the abstract role. The visible
target may be the entity itself OR a proxy that indicates it. NEVER use role
names ("victim", "agent", "instrument") as a prompt — write what SAM3 can see.

Use a visible CLASS label or APPEARANCE. Prefer colour / clothing / posture /
location cues over material or action when you must disambiguate.

<!-- skill:shared.length -->
## Shared: Prompt Length / Simplicity

PRINCIPLE 2 — start with the SIMPLEST direct class label; escalate only in
fallbacks. primary = simplest class label. fallback_1..n add context
progressively (relation → location → action); the FINAL fallback describes
appearance only, without naming the object. Example:
- primary: "coffin"  → "coffin carried above people" → "wooden box lifted by
  crowd" → "large rectangular object on people's shoulders" (final = pure
  appearance, no object name)

<!-- skill:shared.scope_gating -->
## Shared: Scope Gating (single vs collective vs separable group) — DECIDE FIRST

Read what the region actually is, then route (this is production's
target_count_mode logic):

- **single** — one individual OR one collective unit treated as one box.
- **multiple_instances (separable)** — several targets of the same class that ARE
  visually separable (a meeting table, a row, spaced people, a few vehicles).
  → use the per-instance class label (e.g. "person in dark uniform") and expect
  ONE box per instance; if they look different, emit a separate target each.
  **NOT "crowd".**
- **collective_region** — a spread-out / dense / indistinct group that CANNOT be
  cleanly separated into individuals (packed shoulder-to-shoulder crowd, pile of
  cargo, crowd filling a plaza), OR a very large count (>20). → ONE large box
  over the whole region; for people use "crowd", for objects "pile"/"stack"/
  "load".

Collective triggers (force collective_region regardless of exact count): semantic
words like protesters / demonstrators / crowd / group / mass / mob / forces /
cargo / goods / supplies; or a dense/overlapping/indistinct group filling an area.

Key test: **separable → per-instance; indistinct/packed/spread → one region.**

<!-- skill:cardinality.individual -->
## Cardinality: Individual (single target)

One discriminating cue is enough; never stack. "person", "person in uniform",
"person in dark uniform at bottom-left". Add a LOCATION cue only to disambiguate
among several similar individuals.

<!-- skill:cardinality.group -->
## Cardinality: Group

Two distinct cases — do NOT conflate them:
- **Separable individuals (multiple_instances)**: same-look people who can be told
  apart → "person in <cue>" returning one box each (set target_count=N), or a
  separate target per individual if they differ. This is the right choice for
  rows, tables, spaced people.
- **Indistinct packed crowd**: shoulder-to-shoulder, cannot isolate → "crowd"
  (people) as ONE region box. For object piles → "pile" / "stack" / "cluster".
- When a packed group has a specific ROLE or ACTIVITY, the role/activity noun
  often works directly as the region prompt: "audience", "soldiers", "choir".

Never use a bare plural ("people", "soldiers") — SAM3 boxes one individual.

<!-- skill:object.person -->
## Object: person

Base words: "person" (individual), "crowd" (packed group only).
- Single in scene → "person".
- With description → "person in dark uniform", "person in casual clothes",
  "person lying on ground", "person with hands restrained".
- Disambiguate by location → "person in dark uniform at bottom-left".
- Several separable same-look → "person in <cue>", target_count=N.
- Several separable, different → one image_argument per individual.
- Indistinct packed crowd → "crowd".
- When "person" fails on a small, distant, or partially occluded target, add a
  visible discriminative cue: "person in blue jeans", "baby in striped pants".
- (single subject) When the role is an agent performing an action and the bare
  noun ("person") succeeds, do NOT add the verb or object to the prompt.
- PREFER bare category nouns ("person", "man", "woman", "football player") over
  detailed descriptive phrases with clothing, actions, or specific identifiers
  (jersey numbers, "holding X"). When detailed prompts fail, strip back to the
  bare category.
- Do NOT describe relationships between multiple people ("two men facing each
  other"); use bare singular or collective nouns instead.

<!-- skill:object.covered_body -->
## Object: covered_body

HARD RULE — the prompt (primary AND every fallback) MUST NOT contain "body",
"bodies", "corpse", "shroud", "shrouded", or "wrapped". SAM3 returns nothing or
matches living people for these. Name ONLY the visible material/shape:
- casket / coffin → "box" → "box carried above people"
- shrouded body → "white cloth" / "cloth-covered object on the ground"
- body bag → "black bag on the ground"
- visible casualty → "person lying on ground"

<!-- skill:object.sign -->
## Object: sign

Flat held/raised display object — describe the visible thing, not "instrument":
"protest sign held by person", "banner held up", "sign or banner", "placard".

<!-- skill:object.vehicle -->
## Object: vehicle

Visible generic type: "car", "truck", "bus", "boat", "train". Unknown → "vehicle".
Vehicle whose region includes riders → "truck with people". Undetectable model →
generic visible category (see generalisation rule in object.weapon).
- Specialized vehicle type → the specific noun: "rowing shell", "barge".

<!-- skill:object.weapon -->
## Object: weapon

GENERALISE undetectable subtypes to the generic VISIBLE category; keep the model
name only as later context:
- "AK-47" / "Kalashnikov" → "rifle held by person"
- "F-16" → "fighter jet";  "B-52" → "aircraft/plane"
- "Humvee" / "APC" → "military vehicle"
- "improvised explosive / IED" → "bag on the ground"
A precise model name for a shape SAM3 cannot see returns zero.
- When the bare noun fails on a small, distant, or partially occluded weapon, add a visible discriminative cue: "yellow knife blade", "black pistol", "small pointed blade".

<!-- skill:object.structure -->
## Object: structure

A concrete scene noun anchoring the landmark: "parliament building", "bridge over river", "white monument". NEVER "outdoor background", "venue", "place". For a specific part of a structure (e.g., wall, roof, beam), use the specific part noun: "white tiled wall", "wooden roof frame", "angled wooden wall panel".

<!-- skill:object.target -->
## Object: target (attack target)

The struck place/object visible in the photo — a cluster of buildings, a warship,
a vehicle, or the smoke/fire/rubble that marks the hit. NEVER prompt the abstract
words "target", "position", "area", "site". Pick the most specific visible form:
- City / district under airstrike → "smoke rising over buildings", "smoke cloud over city".
- Building hit or burning → "damaged building", "building on fire", "burning building".
- Destroyed structure / aftermath → "collapsed building", "rubble", "rubble-strewn street".
- Cluster of buildings / compound → "cluster of buildings", "building complex".
- Naval target → "warship", "naval ship".
- Vehicle hit → "damaged vehicle", "wrecked car".

<!-- skill:object.tool -->
## Object: tool (handheld instrument)

Name the visible handheld object as a bare common noun, optionally "… held in
hand". One cue is enough; never stack qualifiers.
- Nameless / generic tool → "tool held in hand" / "tool being used".
- Function or brand word → the common visible noun.
- Phone / handset → "telephone handset" / "phone".
- Two-way radio / walkie-talkie → "walkie-talkie" / "two-way radio";
  head-mounted set → "headset" / "person wearing headset".
- A body part used as the instrument → "<part> <action>" ("poking finger").
- If the bare noun fails, add ONE visible cue (colour / material / shape);
  never stack actions.
- If a SPECIFIC tool name fails, fall back to the generic "object held in hand".
- When the tool is being grasped or manipulated by a hand and the specific name
  fails, "object held in hand" often succeeds where the tool class noun does not.

Examples: "phone", "walkie-talkie", "headset", "paper document",
"tool held in hand", "poking finger", "object held in hand".

<!-- skill:object.goods -->
## Object: goods (cargo / transported goods / substance)

Name the visible load or material.
- A single / few discrete items → the bare class noun ("cargo box", "sack",
  "metal hauling container").
- Bulk raw material → "<material> in piles" ("hides in piles").
- Substance / liquid → bare material noun ("water", "lava") or colour+consistency
  ("brown murky water"); add the verb if it is being handled
  ("water spray from a hose").
- DENSE same-class cargo filling the region (a yard / stack / heap of many
  identical items): name the SCENE or PLACE that contains them, NOT the item
  class. The item-class noun makes SAM3 segment every single item (dozens-to-
  hundreds of small boxes whose union still misses the target region); a
  scene/place noun is grounded as ONE region box covering the whole spread:
  - shipping containers → "container yard" / "shipping port" (NOT "shipping container")
  - pipes / steel / lumber → "warehouse of pipes" / "lumber yard" / "stockpile" (NOT "metal pipes")
  - parked vehicles → "vehicle depot" / "parking lot"; grain → "grain silo"
  Loose ground piles with no natural place noun stay hard — fall back to the
  tightest "<colour> <material> pile" you can.

Examples: "container yard", "warehouse of pipes", "grain silo", "cargo",
"hides in piles", "brown murky water".

<!-- skill:object.money -->
## Object: money (cash / funds)

Visible currency — "banknote", "cash", "stack of banknotes", "wad of cash".
A cheque / payment document → "paper document".

<!-- skill:object.object -->
## Object: object (generic fallback)

Name the visible object CLASS directly: 'banknote', 'rifle', 'coffin', 'white cloth', 'body bag'. Groups of objects → 'pile' / 'stack' / 'cluster'. Nameless tool → 'tool held in hand'. Undetectable subtype → generic visible category.

- When the target is a specific part of a larger object (e.g., lock, engine cover, fuel door), use the specific part noun: 'metal car lock', 'car engine cover', 'car fuel door'.
- When the target is a specific part of a SURFACE being acted upon, use the specific part noun: 'car windshield', 'patch on wall', 'metal roof surface'.
- When the target is a specific object being acted upon by a person, describe the interaction: 'person holding a pineapple', 'hand in water', 'unlocking a car door'.

<!-- skill:object.animal -->
## Object: animal

The animal's generic visible kind: "horse", "dog", "cattle". A herd that is
indistinct/packed → "herd of cattle" (collective_region); separable animals →
per-instance kind.
- Any sub-species or breed → the generic kind: "spaniel" → "dog", "porpoise" →
  "animal".
- When a bare noun fails on a specific group/herd, use a collective noun for that
  animal type: "herd of wildebeest", "flock of birds", "group of ducks".

"""Event ontology helpers for the supported M2E2-compatible closed set."""

from __future__ import annotations

from typing import TypedDict


class EventRoleSchema(TypedDict, total=False):
    definition: str
    trigger_hint: str
    text_roles: list[str]
    image_roles: list[str]
    role_definitions: dict[str, str]
    extraction_notes: list[str]
    image_extraction_notes: list[str]  # image-only guidance; never shown to text extraction


_TRIGGER_HINT_GUIDANCE = (
    "trigger_hint lists canonical seed cues, not an exhaustive lexical whitelist. "
    "Inflected forms, tense/aspect/passive variants, nominalizations, and close contextual synonyms may be valid "
    "triggers when they express the same event meaning; trigger.text must still be copied exactly from raw_text."
)


EVENT_ONTOLOGY: dict[str, EventRoleSchema] = {
    "Movement:Transport": {
        "definition": "A person or agent moves or transports an artifact or person from one place to another, often using a vehicle.",
        "trigger_hint": "transported, moved, carried, drove, flew, shipped, evacuated, taken to, arrived, departed",
        "text_roles": ["Agent", "Artifact", "Vehicle", "Destination", "Origin"],
        "image_roles": ["Agent", "Artifact", "Vehicle"],
        "role_definitions": {
            "Agent": (
                "The person who moves the artifact by physically bearing or carrying it "
                "with their own body — the human acting as the means of transport. "
                "Examples: a porter shouldering goods, a woman holding/carrying a child, "
                "a person pushing or pulling a cart or stretcher. "
                "Distinct from Vehicle (a mechanical conveyance such as a car, truck, boat, or plane)."
            ),
            "Artifact": "The person or object being transported (the load that is carried or moved).",
            "Vehicle": "The mechanical vehicle or conveyance used for transport (car, truck, bus, boat, plane, cart).",
            "Destination": "The place the artifact or person is transported to.",
            "Origin": "The place the artifact or person is transported from.",
        },
        "extraction_notes": [
            "Separate the mover from the thing being moved: the Agent is the human carrier, the Artifact is the load.",
            "Prefer Agent when a person bears the artifact with their own body (porter, person carrying a child); "
            "prefer Vehicle when a mechanical conveyance does the moving. A scene can have both.",
            "Use Destination and Origin only when movement direction is grounded.",
        ],
        "image_extraction_notes": [
            "Visible vehicles, carried objects, people bearing loads, and travel context can support transport semantics.",
        ],
    },
    "Conflict:Attack": {
        "definition": "A violent or harmful attack is carried out against a target or location.",
        "trigger_hint": "attack, strike,  exploded, fire, fight, battle, combat, assaulted",
        "text_roles": ["Attacker", "Target", "Instrument", "Place"],
        "image_roles": ["Attacker", "Target", "Instrument"],
        "role_definitions": {
            "Attacker": "The person, group, or force carrying out the attack.",
            "Target": "The person, group, object, or place that is attacked or damaged.",
            "Instrument": "The physical weapon or device used to carry out the attack: a gun, rifle, missile, bomb, tank, or armed vehicle.",
            "Place": "The location where the attack happens.",
        },
        "extraction_notes": [
            "Do not confuse the attack instrument with the attacker; the attacker must be the human.",
            "Target can be people, a building cluster, vehicles, or locations under attack or after attack.",
            "Instrument must be the weapon itself, not its effects: smoke, fire, and destruction are evidence of an attack, not Instrument arguments.",
        ],
        "image_extraction_notes": [
            "A visible weapon or armed vehicle can support Instrument; absence of a visible weapon means Instrument should be omitted.",
            "Instrument: ground the physical weapon visible in the image — firearm, rifle, missile, bomb, tank, armed vehicle, or stick/baton.",
        ],
    },
    "Conflict:Demonstrate": {
        "definition": "A public protest, rally, or demonstration occurs, often involving demonstrators and police presence.",
        "trigger_hint": "protest, demonstrate, rally, march, gather, shout",
        "text_roles": ["Entity", "Police", "Place"],
        "image_roles": ["Entity", "Police", "Instrument", "Place"],
        "role_definitions": {
            "Entity": "The demonstrators, protesters, crowd, or participating group.",
            "Police": "Police or security forces present in the demonstration context.",
            "Instrument": "A sign, banner, placard, flag, or shield used by participants to express or advance the demonstration's message.",
            "Place": "The location where the demonstration occurs.",
        },
        "extraction_notes": [
            "Entity refers to the demonstrators, protesters, or participating crowd.",
            "Police should only be used when law enforcement or security presence is actually indicated.",
        ],
        "image_extraction_notes": [
            "Crowds, protest signs, riot gear, barricades, and street gathering context can support this event type.",
            "Entity: when the image shows a packed or spread-out group/crowd, use target_count_mode='collective_region' and semantic_label like 'crowd of protesters' or 'group of demonstrators'. Use target_count_mode='single' or 'multiple_instances' only for a small number of clearly distinguishable individuals.",
            "Place: output ONLY when a clearly identifiable landmark structure is visibly present — such as a distinctive government building, parliament, bridge, monument, or other recognisable architecture that anchors the location. Do NOT output Place for generic streets, open squares, crowd backgrounds, or scenes without a recognisable landmark.",
            "Instrument: ground the prominent foreground signs or banners that are clearly held up as a focus of the protest. Reserve Instrument for large, salient, foreground objects; smaller, distant, or background placards and flags are scene texture that stays ungrounded. When no sign or banner stands out as a foreground focus, leave Instrument out entirely.",
        ],
    },
    "Justice:Arrest-Jail": {
        "definition": "A person is arrested, detained, taken into custody, or jailed by an authority.",
        "trigger_hint": "arrest, detain, custody, jail, capture, imprison, book, handcuff, hold",
        "text_roles": ["Agent", "Person", "Place"],
        "image_roles": ["Agent", "Person", "Instrument"],
        "role_definitions": {
            "Agent": "The arresting or detaining authority, such as police or security personnel.",
            "Person": "The person being arrested, detained, or jailed.",
            "Instrument": "The means used in the arrest context, such as handcuffs, restraints, or official vehicle.",
            "Place": "The location where the arrest or jailing occurs.",
        },
        "extraction_notes": [
            "Agent is the authority; Person is the detainee.",
            "Instrument is optional and should not be invented from generic law-enforcement context.",
        ],
        "image_extraction_notes": [
            "Officers restraining a person, handcuffs, or custody scenes can support this event type.",
            "Instrument: ground a clearly visible restraint or control device — handcuffs, zip ties, or a stick/baton — only when it appears prominently in the image.",
        ],
    },
    "Contact:Phone-Write": {
        "definition": "A communication occurs through phone, writing, messaging, or other mediated contact rather than an in-person meeting.",
        "trigger_hint": "call, take, phoned, speak, message, email, text, post",
        "text_roles": ["Entity", "Place"],
        "image_roles": ["Entity", "Instrument"],
        "role_definitions": {
            "Entity": "The communicating participant or participants.",
            "Instrument": "The communication medium or device, such as a phone, letter, message, or computer.",
            "Place": "The location associated with the communication when grounded.",
        },
        "extraction_notes": [
            "Use this for mediated communication, not face-to-face interaction.",
            "Instrument can be a communication device or medium when supported.",
        ],
        "image_extraction_notes": [
            "Phones, screens, written documents, or messaging context can support this event type.",
        ],
    },
    "Contact:Meet": {
        "definition": "People or parties meet in person or gather together for direct interaction.",
        "trigger_hint": "meeting, meet, gathered, attend, communicate, conference, visited, talk",
        "text_roles": ["Entity", "Place"],
        "image_roles": ["Entity"],
        "role_definitions": {
            "Entity": "A person or group participating in the meeting.",
            "Place": "The location where the meeting occurs.",
        },
        "extraction_notes": [
            "Reserve this event type for in-person or co-present interaction rather than mediated contact.",
            "Entity can cover multiple people or groups.",
        ],
        "image_extraction_notes": [
            "People seated together, handshakes, conference tables, or meeting rooms can support this event type.",
        ],
    },
    "Life:Die": {
        "definition": "A person dies, is killed, or is found dead, whether from violence, disaster, or another cause.",
        "trigger_hint": "die, kill, death, suicide, executed, perished, fatalities, lie",
        "text_roles": ["Victim", "Agent", "Instrument", "Place"],
        "image_roles": ["Victim", "Instrument"],
        "role_definitions": {
            "Victim": "The person who dies.",
            "Agent": "The person, group, or force causing the death when specified.",
            "Instrument": "The weapon, means, or cause of death when specified.",
            "Place": "The location where the death occurs.",
        },
        "extraction_notes": [
            "Victim is central; Agent and Instrument are optional and should only be used when grounded.",
            "Do not force an Agent when the death is accidental or unspecified.",
        ],
        "image_extraction_notes": [
            "In images, coffins, cloth-covered bodies, funerary context, or visible lethal aftermath indicate Victim. Use visible object names (e.g. 'coffin', 'white cloth on floor') — never abstract role names as SAM3 prompts.",
        ],
    },
    "Transaction:Transfer-Money": {
        "definition": "Money is given, paid, transferred, donated, or otherwise moved from one party to another.",
        "trigger_hint": "paid, donated, transferred, funded, gave money, compensation, payment, remittance",
        "text_roles": ["Giver", "Recipient", "Money"],
        "image_roles": ["Giver", "Recipient", "Money"],
        "role_definitions": {
            "Giver": "The person, group, or organization providing the money.",
            "Recipient": "The person, group, or organization receiving the money.",
            "Money": "The amount, funds, or financial asset being transferred.",
        },
        "extraction_notes": [
            "Use this for money transfer, donation, payment, or funding events.",
            "Do not infer Money unless an amount or monetary reference is actually supported.",
        ],
        "image_extraction_notes": [
            "Cash, payment handover, financial documents, or donation context can provide semantic support.",
        ],
    }
}

def get_supported_event_types() -> list[str]:
    return list(EVENT_ONTOLOGY.keys())


def is_supported_event_type(event_type: str) -> bool:
    return event_type in EVENT_ONTOLOGY


def get_allowed_text_roles(event_type: str) -> list[str]:
    schema = EVENT_ONTOLOGY.get(event_type)
    return list(schema["text_roles"]) if schema is not None else []


def format_trigger_hint_guidance_for_prompt() -> str:
    return _TRIGGER_HINT_GUIDANCE


def get_allowed_image_roles(event_type: str) -> list[str]:
    schema = EVENT_ONTOLOGY.get(event_type)
    return list(schema["image_roles"]) if schema is not None else []


def get_event_schema(event_type: str) -> EventRoleSchema | None:
    schema = EVENT_ONTOLOGY.get(event_type)
    if schema is None:
        return None
    result: dict = {
        "definition": schema["definition"],
        "trigger_hint": schema["trigger_hint"],
        "text_roles": list(schema["text_roles"]),
        "image_roles": get_allowed_image_roles(event_type),
        "role_definitions": dict(schema["role_definitions"]),
        "extraction_notes": list(schema["extraction_notes"]),
    }
    if schema.get("image_extraction_notes"):
        result["image_extraction_notes"] = list(schema["image_extraction_notes"])
    return result


def format_image_event_schema_for_prompt(event_type: str) -> str:
    schema = get_event_schema(event_type)
    if schema is None:
        return "(unknown event type)"
    image_roles = schema["image_roles"]
    role_lines = [
        f"- {role}: {schema['role_definitions'][role]}"
        for role in image_roles
        if role in schema["role_definitions"]
    ]
    note_lines = [f"- {note}" for note in schema["extraction_notes"]]
    img_note_lines = [f"- {note}" for note in (schema.get("image_extraction_notes") or [])]
    img_notes_block = (
        "\nimage_extraction_notes:\n" + chr(10).join(img_note_lines)
        if img_note_lines else ""
    )
    return (
        f"event_type: {event_type}\n"
        f"definition: {schema['definition']}\n"
        f"allowed image roles: {json_list(image_roles)}\n"
        "image_role_definitions:\n"
        f"{chr(10).join(role_lines) if role_lines else '(none)'}\n"
        "extraction_notes:\n"
        f"{chr(10).join(note_lines)}"
        f"{img_notes_block}"
    )


def format_event_schema_for_prompt(event_type: str) -> str:
    schema = get_event_schema(event_type)
    if schema is None:
        return "(unknown event type)"
    role_lines = [
        f"- {role}: {schema['role_definitions'][role]}"
        for role in schema["role_definitions"]
    ]
    note_lines = [f"- {note}" for note in schema["extraction_notes"]]
    return (
        f"event_type: {event_type}\n"
        f"definition: {schema['definition']}\n"
        f"trigger_hint: {schema['trigger_hint']}\n"
        f"trigger_hint_guidance: {format_trigger_hint_guidance_for_prompt()}\n"
        f"allowed text roles: {json_list(schema['text_roles'])}\n"
        f"allowed image roles: {json_list(schema['image_roles'])}\n"
        "role_definitions:\n"
        f"{chr(10).join(role_lines)}\n"
        "extraction_notes:\n"
        f"{chr(10).join(note_lines)}"
    )


def format_full_ontology_for_prompt() -> str:
    return "\n\n".join(
        format_event_schema_for_prompt(event_type)
        for event_type in get_supported_event_types()
    )


def json_list(values: list[str]) -> str:
    return "[" + ", ".join(values) + "]"

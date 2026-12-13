"""Make products.jsonl from the Best Buy open data set (CC0).

Only needed to change the selection. Download products.json.gz from
https://github.com/BestBuyAPIs/open-data-set, then run:

    python -m data.catalog.import_best_buy products.json.gz
"""

from __future__ import annotations

import gzip
import html
import json
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

OUTPUT = Path(__file__).with_name("products.jsonl")
MAX_DESCRIPTION = 300

COMPUTERS = "Computers & Tablets > "
PERIPHERALS = COMPUTERS + "Computer Accessories & Peripherals > "
PHONES = "Cell Phones > "
POWER = PHONES + "Cell Phone Accessories > Adapters, Cables & Chargers > "
KITCHEN = "Appliances > Small Kitchen Appliances > "
CONNECTED = "Connected Home & Housewares > "
SMART_HOME = CONNECTED + "Connected Home > "
OFFICE = CONNECTED + "Office Electronics > Printers, Ink & Toner > "
CARE = "Health, Fitness & Beauty > Personal Care & Beauty > "
GAMES = "Video Games > "
INSTRUMENTS = "Musical Instruments > "

# Our department: (our category, the source categories that go into it).
# The category decides the refund window, as in support_agent/guardrails/policy.py.
DEPARTMENTS: dict[str, tuple[str, tuple[str, ...]]] = {
    "Laptops": ("electronics", (COMPUTERS + "Laptops",)),
    "Desktop computers": ("electronics", (COMPUTERS + "Desktop & All-in-One Computers",)),
    "Tablets": ("electronics", (COMPUTERS + "Tablets",)),
    "E-readers": ("electronics", (COMPUTERS + "E-Readers & Accessories > E-Readers",)),
    "Monitors": ("electronics", (COMPUTERS + "Monitors",)),
    "Printers": ("electronics", (OFFICE + "All Printers",)),
    "Keyboards and mice": (
        "electronics",
        (
            PERIPHERALS + "Mice & Keyboards > Mice",
            PERIPHERALS + "Mice & Keyboards > Computer Keyboards",
        ),
    ),
    "Hard drives and storage": (
        "electronics",
        (
            PERIPHERALS + "Hard Drives & Storage > External Hard Drives",
            PERIPHERALS + "Hard Drives & Storage > Internal Hard Drives",
            PERIPHERALS + "Hard Drives & Storage > Solid State Drives",
            "Cameras & Camcorders > Memory Cards > All Memory Cards",
        ),
    ),
    "Wi-Fi and networking": ("electronics", (COMPUTERS + "Networking & Wireless",)),
    "Cell phones": ("electronics", (PHONES + "Unlocked Cell Phones", PHONES + "No-Contract")),
    "Phone chargers": (
        "electronics",
        (POWER + "Wall Chargers", POWER + "Car Chargers", POWER + "Wireless Chargers"),
    ),
    "Headphones": ("electronics", ("Audio > Headphones",)),
    "Portable speakers": ("electronics", ("Audio > Bluetooth & Wireless Speakers",)),
    "Sound bars and home audio": (
        "electronics",
        (
            "Audio > Home Audio > Home Theater Systems",
            "Audio > Home Audio > Receivers & Amplifiers",
            "Audio > Home Audio > CD Players & Turntables",
            "Audio > Home Audio > Stereo Shelf Systems",
        ),
    ),
    "TVs": ("electronics", ("TV & Home Theater > TVs",)),
    "Streaming and Blu-ray players": (
        "electronics",
        ("TV & Home Theater > Streaming Media Players", "TV & Home Theater > Blu-ray & DVD"),
    ),
    "Projectors": ("electronics", ("TV & Home Theater > Projectors & Screens > Projectors",)),
    "Cameras": (
        "electronics",
        ("Cameras & Camcorders > Digital Cameras", "Cameras & Camcorders > Camcorders"),
    ),
    "Smartwatches and fitness trackers": (
        "electronics",
        (
            "Wearable Technology > Apple Watch > Apple Watch",
            "Health, Fitness & Beauty > Activity Trackers & Pedometers",
            "Health, Fitness & Beauty > Fitness & GPS Watches",
        ),
    ),
    "Smart home and security": (
        "electronics",
        (
            SMART_HOME + "Security Cameras & Surveillance",
            SMART_HOME + "Smart Door Locks",
            SMART_HOME + "Smart Lighting",
            SMART_HOME + "Baby Monitors",
        ),
    ),
    "Game consoles": (
        "electronics",
        (
            GAMES + "PlayStation 4 > PS4 Consoles",
            GAMES + "Xbox One > Xbox One Consoles",
            GAMES + "Wii U > Wii U Consoles",
            GAMES + "Nintendo 3DS > Nintendo 3DS Consoles",
        ),
    ),
    "Video games": (
        "games",
        (
            GAMES + "PlayStation 4 > PS4 Games",
            GAMES + "Xbox One > Xbox One Games",
            GAMES + "Wii U > Wii U Games",
            GAMES + "Nintendo 3DS > Nintendo 3DS Games",
            GAMES + "PC Gaming > PC Games",
        ),
    ),
    "Musical instruments": (
        "music",
        (
            INSTRUMENTS + "Guitars",
            INSTRUMENTS + "Keyboards > Portable Keyboards",
            INSTRUMENTS + "Drums & Percussion > Acoustic Drums",
            INSTRUMENTS + "Karaoke > Karaoke Machines",
        ),
    ),
    "Refrigerators and freezers": (
        "home",
        ("Appliances > Refrigerators", "Appliances > Freezers & Ice Makers"),
    ),
    "Washers and dryers": (
        "home",
        ("Appliances > Washers & Dryers > Dryers", "Appliances > Washers & Dryers > Washing"),
    ),
    "Dishwashers": ("home", ("Appliances > Dishwashers",)),
    "Microwaves": ("home", ("Appliances > Microwaves",)),
    "Coffee and espresso": (
        "home",
        (
            KITCHEN + "Coffee, Tea & Espresso > Coffee Makers",
            KITCHEN + "Coffee, Tea & Espresso > Espresso Machines",
            KITCHEN + "Coffee, Tea & Espresso > Tea Kettles",
            KITCHEN + "Coffee, Tea & Espresso > Coffee Grinders",
        ),
    ),
    "Blenders and juicers": ("home", (KITCHEN + "Blenders & Juicers",)),
    "Kitchen appliances": (
        "home",
        (
            KITCHEN + "Toaster",
            KITCHEN + "Deep Fryers",
            KITCHEN + "Waffle Makers",
            KITCHEN + "Slow Cookers",
            KITCHEN + "Steamers, Rice Cookers",
            KITCHEN + "Food Processors",
        ),
    ),
    "Cookware": ("home", (KITCHEN + "Cookware, Bakeware & Cutlery",)),
    "Vacuum cleaners": ("home", ("Appliances > Vacuum Cleaners & Floor Care",)),
    "Heating, cooling and air": (
        "home",
        tuple(
            f"Appliances > Heating, Cooling & Air Quality > {kind}"
            for kind in ("Air Conditioners", "Air Purifiers", "Fans", "Heaters", "Humidifiers")
        ),
    ),
    "Irons and sewing machines": ("home", ("Appliances > Irons, Steamers & Sewing Machines",)),
    "Furniture": (
        "home",
        (
            CONNECTED + "Office Furniture & Storage > Desks",
            CONNECTED + "Office Furniture & Storage > Office Chairs",
            CONNECTED + "Furniture & Decor > Living Room Furniture",
        ),
    ),
    "Grills": ("home", (CONNECTED + "Housewares > Outdoor Living > Grills",)),
    "Luggage": ("travel", (CONNECTED + "Household Essentials > Luggage, Bags & Travel > Luggage",)),
    "Hair care": ("beauty", (CARE + "Hair Care",)),
    "Shavers and oral care": ("beauty", (CARE + "Shavers & Trimmers", CARE + "Oral Care")),
    "Drones and remote control": (
        "toys",
        ("Toys, Games & Drones > Drones & Accessories > All", "Toys, Games & Drones > Remote"),
    ),
    "Toys and learning": ("toys", ("Toys, Games & Drones > Learning & Education",)),
}

# Accessories that the source files under the main product.
_NOT_THE_PRODUCT = re.compile(
    r"\b(?:cover|case|carrying|sleeve|stand for|mount|kit for|replacement|filter|filters|lens cap"
    r"|screen protector|trim kit|service fee|warranty|gift card|bands?|straps?|dish rack|adapter"
    r"|belts?|bags? for|parts?|prank|brush heads?|toothbrush heads?|pre-?owned|cleaner solution"
    r"|accessory|accessories|liners?|blades?|stylus|pegs|brackets?|combs|buckle|loop|fourside jar"
    r"|rub|seasoning|cleaning kit|care system|treatment|cushion|replica|cables?|cases|remote for"
    r"|lcd remote|stand|pouch|charging dock|cradle|battery|batteries|lens|tripod|tray|rack|lid"
    r"|selfie|clip|tote|sachets?|tablets \()\b",
    re.IGNORECASE,
)

# Below this price the source only has accessories, which would win "the cheapest camera".
_LOWEST_PRICE = {
    "Laptops": 80, "Desktop computers": 80, "Tablets": 39, "Monitors": 49, "Printers": 29,
    "Cell phones": 15, "TVs": 79, "Projectors": 60, "Cameras": 40, "Game consoles": 90,
    "Streaming and Blu-ray players": 25, "Sound bars and home audio": 40,
    "Smartwatches and fitness trackers": 20, "Smart home and security": 15,
    "Refrigerators and freezers": 80, "Dishwashers": 150, "Grills": 25, "Furniture": 35,
    "Coffee and espresso": 15, "Blenders and juicers": 15, "Kitchen appliances": 12,
    "Vacuum cleaners": 20, "Heating, cooling and air": 12, "Irons and sewing machines": 12,
    "Luggage": 30, "Musical instruments": 45, "Drones and remote control": 15,
}  # fmt: skip
_OTHER_SHOP = re.compile(r"best ?buy|geek squad|magnolia", re.IGNORECASE)
_COLOUR = re.compile(
    r"\b(?:black|white|silver|gr[ae]y|gold|red|blue|green|pink|purple|yellow|orange|brown|beige"
    r"|bisque|stainless|chrome|copper|bronze|nickel|titanium|slate|multi|clear|navy|teal|violet"
    r"|charcoal|graphite|espresso|cherry|walnut|platinum|ivory|cream|turquoise|lime|burgundy"
    r"|magenta|aqua|tan|rose|natural|metallic|onyx|pearl|champagne|plum|berry|wood)\b",
    re.IGNORECASE,
)


def convert(products: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Our catalog entries, in the order of the source."""
    found: dict[tuple[str, str], dict[str, Any]] = {}
    colours: dict[tuple[str, str], set[str]] = {}
    for product in products:
        department = _department(product["category"])
        name = _clean(product["name"])
        description = _clean(product.get("description"))
        if department is None or not name or not product["price"] or product["price"] <= 0:
            continue
        if _OTHER_SHOP.search(name + description) or _NOT_THE_PRODUCT.search(name):
            continue
        if product["price"] < _LOWEST_PRICE.get(department, 0):
            continue
        name, colour = _split_colour(name)
        # One phone in four colours is one product. Another price means another product.
        key = (name.casefold(), str(product["price"]))
        if colour:
            colours.setdefault(key, set()).add(colour)
        if key not in found:
            found[key] = {
                "id": product["sku"],
                "name": name,
                "brand": _clean(product.get("manufacturer")) or None,
                "department": department,
                "category": DEPARTMENTS[department][0],
                "price": f"{product['price']:.2f}",
                "description": _shorten(description),
            }
    for key, names in colours.items():
        if len(names) > 1:
            item = found[key]
            text = f"{item['description']}. " if item["description"] else ""
            item["description"] = f"{text}Colors: {', '.join(sorted(names))}"
    return _unique_names(found.values())


def _department(categories: list[dict[str, str]]) -> str | None:
    path = " > ".join(category["name"] for category in categories)
    for department, (_, sources) in DEPARTMENTS.items():
        if path.startswith(sources):
            return department
    return None


def _clean(text: str | None) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", " ", text or ""))
    text = re.sub(r"[®™\ufffd]|\(Latest Model\)", "", text)
    return " ".join(text.split()).replace(" ,", ",")


def _split_colour(name: str) -> tuple[str, str | None]:
    """ "Acme - Phone 64GB - Gold" -> ("Acme - Phone 64GB", "Gold")."""
    parts = name.split(" - ")
    if len(parts) >= 3 and _COLOUR.search(parts[-1]) and len(parts[-1]) <= 40:
        return " - ".join(parts[:-1]), parts[-1]
    return name, None


def _shorten(text: str) -> str:
    """Cut at the last feature that fits. The source separates features with semicolons."""
    if len(text) <= MAX_DESCRIPTION:
        return text
    return text[:MAX_DESCRIPTION].rsplit(";", 1)[0].strip()


def _unique_names(items: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The cheapest entry of each name: two prices for one name would look like a mistake."""
    best: dict[str, dict[str, Any]] = {}
    for item in items:
        known = best.get(item["name"].casefold())
        if known is None or float(item["price"]) < float(known["price"]):
            best[item["name"].casefold()] = item
    return list(best.values())


def main() -> None:
    with gzip.open(sys.argv[1], "rt", encoding="utf-8") as file:
        items = convert(json.load(file))
    items.sort(key=lambda item: (item["department"], item["id"]))
    lines = [json.dumps(item, ensure_ascii=False) for item in items]
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    sys.stdout.write(f"{len(items)} products in {OUTPUT}\n")


if __name__ == "__main__":
    main()

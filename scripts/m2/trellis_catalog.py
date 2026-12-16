"""Object catalog for generated assets (trellis_assets.py): everyday graspable objects in look-alike groups.

Each group is one object category with several variants (colour, label, material) that share shape and size, so a
scene can place look-alikes side by side: the DexYCB failure where the head merges a neighbouring bowl, can or box
into the held object. Rows: name, group, prompt (the object phrase SDXL gets), size_m (longest side in metres).

    python trellis_catalog.py --out catalog.csv          # ~300 rows
"""
import argparse

# group: (longest side m, noun phrase with {v} for the variant, variants)
GROUPS = {
    "mug": (0.11, "{v} coffee mug with a handle", [
        "white ceramic", "blue glazed ceramic", "red enamel camping", "matte black ceramic", "pastel striped ceramic",
        "clear glass", "green speckled stoneware"]),
    "paper_cup": (0.12, "{v} disposable coffee cup with a plastic lid", ["white paper", "brown kraft paper",
                                                                         "patterned printed paper", "black paper"]),
    "can_food": (0.11, "closed tin can of {v} with a paper label", [
        "tomato soup", "green beans", "peaches in syrup", "black beans", "coconut milk", "chicken noodle soup",
        "sweet corn"]),
    "can_tuna": (0.09, "short flat closed tin can of {v} with a printed label", ["tuna", "sardines", "cat food",
                                                                                 "pineapple slices"]),
    "can_soda": (0.12, "closed aluminium {v} soda can", [
        "red cola", "green lemon-lime", "silver diet", "orange", "blue energy drink", "purple grape",
        "white sparkling water"]),
    "box_cereal": (0.30, "closed cardboard cereal box of {v} with printed packaging", [
        "colourful kids cereal", "oat bran", "chocolate puffs", "granola clusters", "corn flakes", "frosted rings"]),
    "box_food": (0.20, "closed cardboard box of {v} with printed packaging", [
        "crackers", "cookies", "spaghetti", "rice", "tea bags", "cake mix", "macaroni and cheese"]),
    "box_small": (0.12, "small closed cardboard box of {v}", ["toothpaste", "medicine tablets", "matches",
                                                              "chewing gum", "batteries"]),
    "tissue_box": (0.24, "{v} tissue box", ["floral printed", "blue striped", "white plain", "cube shaped green"]),
    "milk_carton": (0.20, "closed {v} carton with a screw cap", ["milk", "orange juice", "oat milk", "chicken broth"]),
    "juice_box": (0.11, "small {v} juice box with a straw", ["apple", "orange", "fruit punch"]),
    "bottle_soap": (0.22, "plastic {v} bottle with a cap and a label", [
        "green dish soap", "blue dish soap", "yellow lemon dish soap", "pink hand soap pump", "amber liquid soap",
        "white lotion pump"]),
    "bottle_spray": (0.27, "plastic {v} spray bottle with a trigger nozzle and a label", [
        "blue glass cleaner", "white multi-surface cleaner", "green kitchen cleaner", "clear plant mister",
        "orange degreaser"]),
    "bottle_sauce": (0.20, "plastic {v} squeeze bottle with a cap and a label", [
        "red ketchup", "yellow mustard", "white mayonnaise", "brown barbecue sauce", "red hot sauce"]),
    "bottle_drink": (0.24, "closed {v} with a cap and a label", [
        "clear plastic water bottle", "plastic sports drink bottle", "green glass sparkling water bottle",
        "stainless steel reusable water bottle", "plastic iced tea bottle"]),
    "bottle_tall": (0.30, "closed glass bottle of {v} with a label", ["red wine", "white wine", "olive oil",
                                                                      "balsamic vinegar"]),
    "bottle_shampoo": (0.20, "plastic {v} bottle with a flip cap and a label", ["shampoo", "conditioner",
                                                                               "body wash", "sunscreen"]),
    "jar": (0.11, "closed glass jar of {v} with a metal lid and a label", [
        "strawberry jam", "peanut butter", "honey", "pickles", "pasta sauce", "olives", "instant coffee"]),
    "tin": (0.15, "closed round metal {v} tin with a lid", ["coffee", "tea", "cookie", "cocoa powder"]),
    "fruit_round": (0.08, "a single {v}", ["red apple", "green apple", "orange", "lemon", "peach", "pear",
                                           "tomato"]),
    "fruit_long": (0.19, "a single {v}", ["ripe yellow banana", "green banana", "cucumber", "carrot",
                                          "zucchini"]),
    "bowl": (0.17, "single empty {v} bowl", ["green plastic", "white ceramic", "wooden", "blue enamel", "glass",
                                             "red melamine"]),
    "pitcher": (0.24, "{v} pitcher with a handle", ["clear plastic water", "white ceramic", "glass"]),
    "teapot": (0.22, "{v} teapot with a lid", ["white porcelain", "cast iron black", "red enamel"]),
    "remote": (0.18, "{v} remote control with buttons", ["black tv", "white streaming", "grey air conditioner"]),
    "phone": (0.15, "smartphone in a {v} case, screen off", ["black", "clear", "red", "patterned"]),
    "game_controller": (0.15, "{v} video game controller", ["black", "white", "blue"]),
    "computer_mouse": (0.11, "{v} computer mouse", ["black wireless", "white wireless", "grey wired"]),
    "drill": (0.25, "single {v} cordless power drill with one attached battery", ["orange and black",
                                                                                   "yellow and black",
                                                                                   "green and black",
                                                                                   "blue and grey"]),
    "hammer": (0.30, "{v} claw hammer", ["wooden handled", "red rubber handled", "black fibreglass handled"]),
    "screwdriver": (0.20, "{v} screwdriver", ["yellow handled", "red handled", "blue handled"]),
    "pliers": (0.18, "pair of {v} pliers", ["red handled", "blue handled"]),
    "tape_measure": (0.08, "{v} tape measure", ["yellow", "black and silver"]),
    "flashlight": (0.18, "{v} flashlight", ["black aluminium", "yellow plastic", "red rubber"]),
    "kitchen_utensil": (0.30, "single {v}", ["wooden spoon", "black plastic spatula", "metal whisk", "soup ladle",
                                            "silicone tongs"]),
    "toothpaste": (0.19, "closed tube of {v} toothpaste", ["white and blue", "red and white", "green mint"]),
    "deodorant": (0.14, "{v} deodorant stick", ["blue", "white", "black"]),
    "sponge": (0.10, "single {v} kitchen sponge", ["yellow with a green scrubbing side", "blue", "pink"]),
    "marker": (0.14, "single capped {v}", ["black permanent marker", "yellow highlighter", "red whiteboard marker",
                                          "blue ballpoint pen"]),
    "scissors": (0.18, "pair of {v} scissors", ["orange handled", "black handled", "blue handled"]),
    "tape_roll": (0.10, "roll of {v}", ["clear tape in a dispenser", "silver duct tape", "blue painter's tape"]),
    "stapler": (0.16, "{v} stapler", ["black", "red"]),
    "toy": (0.10, "{v}", ["yellow rubber duck", "small red toy car", "colourful puzzle cube", "wooden toy block",
                          "plush teddy bear"]),
    "ball": (0.07, "single {v}", ["tennis ball", "baseball", "orange ping pong ball", "red rubber ball"]),
    "padlock": (0.07, "{v} padlock", ["brass", "steel", "red combination"]),
    "yogurt_cup": (0.08, "sealed {v} yogurt cup", ["strawberry", "vanilla", "blueberry"]),
    "chocolate_bar": (0.15, "wrapped {v} chocolate bar", ["dark", "milk", "white"]),
    "candle": (0.10, "{v} candle in a glass jar", ["white", "red", "blue"]),
    "plant_pot": (0.14, "small {v} pot with a succulent", ["terracotta", "white ceramic", "black plastic"]),
}
STYLE = ("product photo of exactly one {p}, a single object alone, the whole object in view, centred, three-quarter "
         "view from slightly above, isolated on a plain white background, soft studio lighting, sharp focus, "
         "photorealistic")
NEG = ("multiple objects, two, pair, set, group, stack, pile, duplicates, scattered pieces, accessories, open, opened, "
       "cropped, cut off, hands, people, text overlay, watermark, cartoon, illustration, blurry")

PILOT = [  # the first pilot's objects (kept for reference / reruns)
    ("mug_white", "mug", "a white ceramic coffee mug with a handle", 0.12),
    ("mug_blue", "mug", "a blue glazed ceramic coffee mug with a handle", 0.12),
    ("can_soup", "can_food", "a tin can of tomato soup with a red and white paper label", 0.10),
    ("can_soda", "can_soda", "an aluminium soda can with a colourful printed design", 0.12),
    ("box_cereal", "box_cereal", "a cardboard cereal box with colourful printed packaging", 0.30),
    ("box_cracker", "box_food", "a cardboard box of crackers with printed packaging", 0.21),
    ("bottle_soap", "bottle_soap", "a plastic dish soap bottle with a flip cap and a label", 0.22),
    ("bottle_spray", "bottle_spray", "a plastic spray cleaner bottle with a trigger nozzle and a label", 0.27),
    ("bottle_ketchup", "bottle_sauce", "a red plastic ketchup squeeze bottle with a label", 0.20),
    ("banana", "fruit_long", "a ripe yellow banana", 0.19),
    ("apple", "fruit_round", "a red apple", 0.08),
    ("bowl_plastic", "bowl", "a green plastic mixing bowl", 0.20),
    ("jar_jam", "jar", "a glass jar of strawberry jam with a metal lid and a paper label", 0.10),
    ("remote", "remote", "a black tv remote control with buttons", 0.18),
    ("drill", "drill", "a cordless power drill with a battery pack", 0.25),
    ("toothpaste", "toothpaste", "a tube of toothpaste", 0.19),
    ("water_bottle", "bottle_drink", "a clear plastic water bottle with a blue cap and a label", 0.22),
    ("coffee_tin", "tin", "a metal coffee tin with a printed label and a plastic lid", 0.15),
    ("sponge", "sponge", "a kitchen sponge, yellow with a green scrubbing side", 0.10),
    ("pitcher", "pitcher", "a plastic water pitcher with a handle", 0.24),
]


def slug(s):
    return "".join(c if c.isalnum() else "_" for c in s.lower()).strip("_").replace("__", "_")


def catalog():
    rows = []
    for g, (size, phrase, variants) in GROUPS.items():
        for v in variants:
            rows.append({"name": f"{g}__{slug(v)}", "group": g, "prompt": phrase.format(v=v), "size_m": size})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import pandas as pd
    df = pd.DataFrame(catalog())
    assert df.name.is_unique
    df.to_csv(a.out, index=False)
    print(f"{len(df)} objects in {df.group.nunique()} look-alike groups -> {a.out}")


if __name__ == "__main__":
    main()

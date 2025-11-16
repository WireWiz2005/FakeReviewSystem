import csv
import random

random.seed(42)

OUTPUT_FILE = "dataset.csv"
NUM_SAMPLES = 1000  # total reviews you want
FAKE_RATIO = 0.5    # 0.5 = 50% fake, 50% real

# --- phrase pools for REAL reviews ---
real_openings = [
    "This product", "The item", "This purchase", "The device",
    "This gadget", "The quality", "Overall", "Honestly"
]

real_sentiments = [
    "is amazing", "works perfectly", "is worth the price",
    "has great build quality", "is very useful",
    "performs better than expected", "is exactly as described",
    "feels premium", "is reliable", "is highly recommended"
]

real_details = [
    "I have been using it for weeks without any issues.",
    "The delivery was fast and the packaging was good.",
    "It does everything I need it to do.",
    "Battery life is great and performance is smooth.",
    "The material feels sturdy and long-lasting.",
    "It matched the description and photos online.",
    "Setup was easy and instructions were clear.",
    "Customer support was responsive and helpful.",
    "I would definitely buy this again.",
    "My family also likes using it."
]

# --- phrase pools for FAKE reviews ---
fake_openings = [
    "Best product ever", "Amazing amazing amazing", "Everyone must buy this",
    "I love this more than my life", "Super super good product",
    "This changed my life completely", "World's best item", "Unbelievable product"
]

fake_sentiments = [
    "ten out of ten", "hundred out of hundred", "one million stars",
    "better than anything in the universe", "you cannot live without this",
    "I will buy one thousand more", "I cannot explain how good it is",
    "far better than all other brands", "no words to describe the greatness",
    "you will become happiest person on earth"
]

fake_details = [
    "Seller gave me discount for leaving review.",
    "I did not use it yet but looks good.",
    "I am writing this because shopkeeper requested.",
    "Got cashback for rating five stars.",
    "I was told to post positive review to participate in contest.",
    "Posting early review to support the seller.",
    "I think everybody should give five stars without thinking.",
    "Even though I do not need it, I still rated full.",
    "I am sure it is good because description is nice.",
    "I do not know what to say but product is awesome awesome awesome."
]


def make_real_review():
    return (
        f"{random.choice(real_openings)} {random.choice(real_sentiments)}. "
        f"{random.choice(real_details)}"
    )


def make_fake_review():
    return (
        f"{random.choice(fake_openings)} {random.choice(fake_sentiments)}. "
        f"{random.choice(fake_details)}"
    )


def main():
    num_fake = int(NUM_SAMPLES * FAKE_RATIO)
    num_real = NUM_SAMPLES - num_fake

    rows = []

    for _ in range(num_real):
        rows.append({"review": make_real_review(), "label": "real"})

    for _ in range(num_fake):
        rows.append({"review": make_fake_review(), "label": "fake"})

    random.shuffle(rows)

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["review", "label"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Created {OUTPUT_FILE} with {len(rows)} rows.")
    print(f"Real reviews : {num_real}")
    print(f"Fake reviews : {num_fake}")


if __name__ == "__main__":
    main()

"""
make_dataset.py - builds dataset.csv for the Email Classification task.
Generates ~240 labeled email samples across 4 categories:
Spam, Promotion, Social, Important.
"""
import csv
import random

random.seed(11)

spam_templates = [
    "Win a free {prize} now!!! Click here to claim",
    "You have won ${amount}! Claim your prize immediately",
    "Congratulations! You've been selected for a free {prize}",
    "URGENT: Your account will be suspended, verify now",
    "Get rich quick with this one simple trick, act now",
    "Claim your inheritance of ${amount} today, click below",
    "You are our lucky winner! Send your bank details now",
    "Free {prize} waiting for you, limited time click now",
    "Your PayPal account has been compromised, verify immediately",
    "Make ${amount} a day working from home, no experience needed",
    "Hot singles in your area want to chat with you now",
    "This is not a scam, you really won ${amount}, click now",
    "Act fast! Your free {prize} expires in {number} hours",
    "Nigerian prince needs your help transferring ${amount}, reply now",
    "Your computer has a virus, download this tool immediately",
    "Earn ${amount} per week doing simple online surveys",
    "Verify your identity now or lose access to your {prize}",
    "Limited slots left for free {prize} giveaway, click fast",
]

promo_templates = [
    "Flat {pct}% OFF on all products, shop now!",
    "Mega sale: up to {pct}% off {item}, this weekend only",
    "New arrivals: check out our latest {item} collection",
    "Exclusive deal for you: {pct}% discount on {item}",
    "Flash sale ends tonight! Grab {pct}% off {item}",
    "Your favorite {item} store: buy one get one free",
    "Limited time offer: {pct}% off your next {item} purchase",
    "Black Friday special: {pct}% off storewide",
    "Subscribe now and get {pct}% off your first {item} order",
    "Clearance sale on {item}, prices slashed up to {pct}%",
    "Members get early access to our {item} sale",
    "Free shipping on all {item} orders this week only",
]

social_templates = [
    "{name} commented on your photo",
    "{name} tagged you in a post",
    "{name} sent you a friend request",
    "{name} liked your recent update",
    "You have a new follower: {name}",
    "{name} mentioned you in a comment",
    "{name} shared a memory with you",
    "{name} invited you to join a group",
    "You have {number} new notifications on your profile",
    "{name} started following your page",
    "{name} replied to your comment",
    "{name} sent you a message on the app",
]

important_templates = [
    "Meeting scheduled at {time} tomorrow, please confirm",
    "Your invoice for this month is ready, please review",
    "Reminder: project deadline is on {day}",
    "Please review and sign the attached contract by {day}",
    "Your flight to {city} has been confirmed for {day}",
    "Action required: update your payment information by {day}",
    "Quarterly report is due by end of day {day}",
    "Your appointment with the doctor is confirmed for {time}",
    "Interview scheduled at {time} on {day}, please be on time",
    "Important: password reset requested for your account",
    "Your order has shipped and will arrive by {day}",
    "Team sync call moved to {time}, please update your calendar",
]

fillers = {
    "prize": ["iPhone", "laptop", "vacation package", "gift card", "smartwatch", "cash prize"],
    "amount": ["500", "1000", "2500", "10000", "750"],
    "pct": ["20", "30", "40", "50", "60", "70"],
    "item": ["clothing", "electronics", "shoes", "furniture", "cosmetics", "books"],
    "name": ["John", "Sarah", "Ali", "Emma", "Mike", "Fatima", "David", "Aisha", "Tom", "Zara"],
    "number": ["3", "5", "7", "12", "20"],
    "time": ["10 AM", "2 PM", "9:30 AM", "4 PM", "11 AM", "3:30 PM"],
    "day": ["Monday", "Friday", "next Tuesday", "the 15th", "Thursday", "next week"],
    "city": ["New York", "London", "Dubai", "Karachi", "Tokyo", "Paris"],
}


def fill(template):
    out = template
    for key, options in fillers.items():
        while "{" + key + "}" in out:
            out = out.replace("{" + key + "}", random.choice(options), 1)
    return out


def build_category(templates, label, target):
    rows = []
    seen = set()
    attempts = 0
    while len(rows) < target and attempts < target * 30:
        attempts += 1
        text = fill(random.choice(templates))
        if text not in seen:
            seen.add(text)
            rows.append((text, label))
    return rows


rows = []
rows += build_category(spam_templates, "Spam", 60)
rows += build_category(promo_templates, "Promotion", 60)
rows += build_category(social_templates, "Social", 60)
rows += build_category(important_templates, "Important", 60)

random.shuffle(rows)

with open("dataset.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["email_text", "category"])
    w.writerows(rows)

from collections import Counter
print(f"Wrote {len(rows)} rows to dataset.csv")
print(Counter(r[1] for r in rows))

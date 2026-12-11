
import pandas as pd

# Données de domaines pour notre projet
domains = [
    ("google.com", 0),
    ("youtube.com", 0),
    ("wikipedia.org", 0),
    ("microsoft.com", 0),
    ("amazon.com", 0),
    ("facebook.com", 0),
    ("openai.com", 0),
    ("github.com", 0),
    ("university.edu", 0),
    ("example.org", 0),
    ("xkqzvbrtw.net", 1),
    ("a8k2m9xq.com", 1),
    ("qz7wp3nk.info", 1),
    ("m4x9p2vz.net", 1),
    ("k8w2z5qr.org", 1),
    ("login-verify-security.com", 1),
    ("account-update-confirm.net", 1),
    ("secure-login-check.info", 1),
    ("x9q7m2p5.net", 1),
    ("z4k8w1n6.org", 1)
]

def calculate_entropy(domain):
    from collections import Counter
    import math

    total = len(domain)
    frequencies = Counter(domain)

    return -sum(
        (count / total) * math.log2(count / total)
        for count in frequencies.values()
    )

data = []

for domain, label in domains:
    name = domain.split(".")[0]

    data.append({
        "domain": domain,
        "length": len(name),
        "entropy": calculate_entropy(name),
        "digits": sum(c.isdigit() for c in name),
        "hyphens": name.count("-"),
        "label": label
    })

df = pd.DataFrame(data)

df.to_csv("data/raw/domains.csv", index=False)

print("Dataset generated successfully!")
print(df.head())
print("Number of rows:", len(df))

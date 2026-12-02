from plate_normalizer import normalize_plate_text

raw_text = "HP20z Yo846"

result = normalize_plate_text(raw_text)

print("Raw OCR:", result["raw"])
print("Cleaned:", result["cleaned"])
print("Corrected:", result["corrected"])
print("Corrections:", result["corrections"])
print("Status:", result["status"])

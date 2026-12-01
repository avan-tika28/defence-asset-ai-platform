
import requests

BASE_URL = "http://127.0.0.1:8000"

tests = [
    ("Health", "GET", "/health", None),
    ("Dashboard Stats", "GET", "/stats", None),
    ("Maintenance", "GET", "/maintenance", None),
    ("Inventory", "GET", "/inventory", None),
    ("Incidents", "GET", "/incidents", None),
    ("Models Info", "GET", "/models-info", None),
    ("AI Assistant", "POST", "/ask", {
        "question": "What should be done when an engine overheats?"
    }),
    ("Incident Classification", "POST", "/classify-incident", {
        "incident_text": "The engine temperature is rising rapidly and the equipment is overheating."
    }),
    ("Readiness Prediction", "POST", "/predict-readiness", {
        "age_years": 5,
        "operating_hours": 1200,
        "temperature_c": 65,
        "maintenance_count": 3,
        "days_since_maintenance": 30,
        "failure_count": 0,
        "inspection_score": 90,
        "equipment_type": "Radar"
    })
]

print("\nDEFENCE ASSET AI - API TEST REPORT")
print("=" * 50)

passed = 0
failed = 0

for name, method, endpoint, payload in tests:
    try:
        if method == "GET":
            response = requests.get(BASE_URL + endpoint, timeout=60)
        else:
            response = requests.post(
                BASE_URL + endpoint,
                json=payload,
                timeout=180
            )

        if response.ok:
            print(f"[PASS] {name} - {response.status_code}")
            passed += 1
        else:
            print(f"[FAIL] {name} - {response.status_code}")
            print(response.text[:300])
            failed += 1

    except Exception as error:
        print(f"[ERROR] {name} - {error}")
        failed += 1

print("=" * 50)
print(f"PASSED: {passed}")
print(f"FAILED: {failed}")
print("=" * 50)

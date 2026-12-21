
# ===== 1. Import the libraries =====
import requests

URL = "http://localhost:8000"

# ===== 2. Check whether the API is alive =====
try:
    r = requests.get(URL + "/health", timeout=5)
    print("GET /health ->", r.status_code, r.json())

    # ===== 3. Test customer 1: low usage and low seniority =====
    customer = {
        "age": 35,
        "salaire": 2500,
        "abonnement": "Standard",
        "anciennete": 1,
        "consommation": 10
    }

    r = requests.post(
        URL + "/predict",
        json=customer,
        timeout=10
    )
    print("POST /predict (customer 1) ->", r.status_code, r.json())

    # ===== 4. Test customer 2: high usage and high seniority =====
    customer2 = {
        "age": 50,
        "salaire": 4000,
        "abonnement": "Premium",
        "anciennete": 10,
        "consommation": 80
    }

    r = requests.post(
        URL + "/predict",
        json=customer2,
        timeout=10
    )
    print("POST /predict (customer 2) ->", r.status_code, r.json())

    # ===== 5. Deliberately test invalid data =====
    # The age must be an integer, not the text "abc".
    bad = dict(customer, age="abc")

    r = requests.post(
        URL + "/predict",
        json=bad,
        timeout=10
    )

    print("POST /predict (age='abc') ->", r.status_code)

    # Display the validation error returned by FastAPI.
    error = r.json()

    if "detail" in error:
        if isinstance(error["detail"], list):
            print("Message:", error["detail"][0]["msg"])
        else:
            print("Message:", error["detail"])
    else:
        print("Response:", error)

except requests.exceptions.ConnectionError:
    print("Error: Cannot connect to the API. Start the FastAPI server first.")

except requests.exceptions.Timeout:
    print("Error: The API request timed out.")

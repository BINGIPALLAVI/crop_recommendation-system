import pandas as pd
import requests

# 🌦️ OpenWeather API key (keep private)
API_KEY = "bf31a3329df5637d5b04d3d1dd70a0e4"

# ==============================
# 1️⃣ Load the Dataset
# ==============================
def load_dataset(path="data/crop_data.csv"):
    """
    Load the dataset from the given path.
    """
    try:
        df = pd.read_csv(path)
        print(f"✅ Dataset loaded successfully with {len(df)} rows and {len(df.columns)} columns.")
        return df
    except FileNotFoundError:
        print("❌ Error: crop_data.csv not found! Please check the 'data' folder.")
        return pd.DataFrame()
    except Exception as e:
        print(f"❌ Failed to load dataset: {e}")
        return pd.DataFrame()

# ==============================
# 2️⃣ Prepare Features for Model
# ==============================
def prepare_features(df):
    """
    Prepare the feature (X) and target (y) data from the dataset.
    """
    try:
        # Drop rows with missing values in key columns
        df = df.dropna(subset=["N","P","K","temperature","humidity","ph","rainfall","crop"])
        X = df[["N","P","K","temperature","humidity","ph","rainfall"]]
        y = df["crop"]
        print("✅ Features prepared successfully.")
        return X, y
    except KeyError as e:
        print(f"❌ Missing columns in dataset: {e}")
        return None, None
    except Exception as e:
        print(f"❌ Error while preparing features: {e}")
        return None, None

# ==============================
# 3️⃣ Fetch Live Weather Data
# ==============================
def fetch_weather(city):
    """
    Fetch live weather data (temperature, humidity, rainfall) from OpenWeather API.
    If API call fails, use default fallback values.
    """
    try:
        # Construct the API URL
        url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"
        response = requests.get(url)
        response.raise_for_status()  # Raises HTTPError if API call fails
        data = response.json()

        # Extract relevant weather data
        temperature = data["main"]["temp"]
        humidity = data["main"]["humidity"]
        rainfall = data["clouds"]["all"] if "clouds" in data else 0

        print(f"🌤️ Weather fetched successfully for {city}: "
              f"Temp={temperature}°C, Humidity={humidity}%, Rainfall={rainfall}mm")

        return {
            "temperature": temperature,
            "humidity": humidity,
            "rainfall": rainfall
        }

    except requests.exceptions.HTTPError as http_err:
        print(f"❌ HTTP error occurred: {http_err}")
    except requests.exceptions.RequestException as req_err:
        print(f"❌ Request error occurred: {req_err}")
    except Exception as e:
        print(f"❌ Weather fetch failed: {e}")

    # Default fallback values if API fails
    print("⚠️ Using default/manual inputs for weather.")
    return {
        "temperature": 25,
        "humidity": 70,
        "rainfall": 100
    }
